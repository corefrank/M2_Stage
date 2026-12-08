
import torch
import torch.nn.functional as F
from tqdm import tqdm
from typing import Optional, List, Dict
import random

@torch.no_grad()
def rel_l2(pred, tgt, eps=1e-8):
    B = pred.shape[0]
    diff = (pred - tgt).reshape(B, -1)
    tgtv = tgt.reshape(B, -1)
    return (torch.linalg.norm(diff, dim=1) / (torch.linalg.norm(tgtv, dim=1)+eps)).mean()

class OneShotDeltaEvaluator:
    """
    兼容两类模型：
      1) Δt-conditioned: forward(hist_xy:[B,k,3,H,W], dt:[B,1]) -> [B,1,H,W]
      2) 纯 FNO/one-shot: forward(x:[B,3,H,W]) 或 forward(x:[B,4,H,W]) -> [B,1,H,W]

    dataset 需提供：ds.u [N,T,H,W], ds.X [1,H,W], ds.Y [1,H,W]
    """
    def __init__(self, model, dataset, device, traj_indices: Optional[List[int]]=None,
                 seed: int = 42, window_size: int = 1, use_dt_norm: bool = False):
        self.model  = model.to(device).eval()
        self.ds     = dataset
        self.device = device
        self.k      = int(max(1, window_size))         
        self.use_dt_norm = bool(use_dt_norm)            # if normalization dt，here True

        random.seed(seed)
        self.N, self.T, self.H, self.W = self.ds.u.shape
        self.X = self.ds.X.to(device)   # [1,H,W]
        self.Y = self.ds.Y.to(device)   # [1,H,W]

        if traj_indices is None:
            M = min(256, self.N)
            self.traj_indices = random.sample(range(self.N), M)
        else:
            self.traj_indices = list(traj_indices)

        # 物理时间（可选）
        self.t_phys = getattr(self.ds, 't_phys', None)
        self.t_span = getattr(self.ds, 't_span', None)


    def _dt_norm(self, t0, dt):
        if self.t_phys is not None and self.t_span is not None:
            dphys = float(self.t_phys[t0 + dt] - self.t_phys[t0])
            return dphys / max(self.t_span, 1e-8)
        return dt / (self.T - 1)

    def _make_hist_window(self, u_seq: torch.Tensor, t: int):
        """
        u_seq: [T,H,W], t >= k-1
        return: hist_xy [1,k,3,H,W]
        """
        k = self.k
        u_win = u_seq[t - k + 1: t + 1]            # [k,H,W]
        Xw = self.X.to(u_win.device).expand(k, -1, -1)
        Yw = self.Y.to(u_win.device).expand(k, -1, -1)
        hw = torch.stack([u_win, Xw, Yw], dim=1)   # [k,3,H,W]
        return hw.unsqueeze(0).to(self.device)     # [1,k,3,H,W]

    def _forward_model(self, hist_xy: torch.Tensor, dt_raw: int, t0: int):
#first try with histary
        B = hist_xy.shape[0]
        if self.use_dt_norm:
            dtv = torch.tensor([[self._dt_norm(t0, int(dt_raw))]],
                               device=self.device, dtype=hist_xy.dtype).expand(B, 1)
        else:
            dtv = torch.tensor([[int(dt_raw)]], device=self.device, dtype=hist_xy.dtype).expand(B, 1)

        try:
            return self.model(hist_xy, dtv)
        except TypeError:
            pass 

        # only FNO / one-shot。last step [3,H,W]
        last = hist_xy[:, -1]  
        try:
            return self.model(last)
        except TypeError:
            pass

        #  one-shot with dt map(4 channels input)
        dt_map = dtv.view(B, 1, 1, 1).expand(-1, 1, self.H, self.W) 
        x4 = torch.cat([last, dt_map], dim=1)                        
        return self.model(x4)

    # Scenario A
    @torch.no_grad()
    def scenario_a(self, allowed_dts=(1,2,5,10,20), t_start=0, max_trajs=None, show_progress=True) -> Dict[int, Dict]:
   
        t_start = max(self.k - 1, int(t_start))
        max_dt = self.T - 1 - t_start
        dts = [dt for dt in allowed_dts if 0 < dt <= max_dt]
        trajs = self.traj_indices[: (max_trajs or len(self.traj_indices))]
        results = {}
        iterator = tqdm(dts, desc="Variable-Horizon A") if show_progress else dts

        for dt in iterator: #dt timegap
            errs_rel, errs_mse = [], []
            for n in trajs:
                u_seq = self.ds.u[n]                               # [T,H,W]
                hist = self._make_hist_window(u_seq, t_start)      # [1,k,3,H,W]
                u_td = u_seq[t_start + dt].unsqueeze(0).unsqueeze(0).to(self.device)  # target
                u_hat = self._forward_model(hist, dt_raw=dt, t0=t_start) #predict result
                errs_rel.append(rel_l2(u_hat, u_td).item())
                errs_mse.append(F.mse_loss(u_hat, u_td).item())
            results[dt] = {
                "rel_l2": sum(errs_rel)/len(errs_rel),
                "mse":    sum(errs_mse)/len(errs_mse),
                "n":      len(errs_rel),
            }
        return results

    # Scenario B: any start any Δt 
    @torch.no_grad()
    def scenario_b(self, max_pairs_per_traj=64, dt_candidates=None, show_progress=True) -> Dict[int, Dict]:
        if dt_candidates is None:
            dt_candidates = list(range(1, self.T))
        dt_candidates = [d for d in dt_candidates if 0 < d < self.T]

        bucket_rel = {d: [] for d in dt_candidates}
        bucket_mse = {d: [] for d in dt_candidates}

        iterator = tqdm(self.traj_indices, desc="Variable-Horizon B") if show_progress else self.traj_indices
        for n in iterator:
            u_seq = self.ds.u[n]
            pairs = 0
            while pairs < max_pairs_per_traj:
                dt = random.choice(dt_candidates)
  
                t0_min = self.k - 1
                t0_max = self.T - 1 - dt
                if t0_min > t0_max:
                    break
                t0 = random.randint(t0_min, t0_max)

                hist = self._make_hist_window(u_seq, t0)                           
                u_td = u_seq[t0 + dt].unsqueeze(0).unsqueeze(0).to(self.device)    
                u_hat = self._forward_model(hist, dt_raw=dt, t0=t0)

                bucket_rel[dt].append(rel_l2(u_hat, u_td).item())
                bucket_mse[dt].append(F.mse_loss(u_hat, u_td).item())
                pairs += 1

        results = {}
        for dt in dt_candidates:
            if bucket_rel[dt]:
                results[dt] = {
                    "rel_l2": sum(bucket_rel[dt])/len(bucket_rel[dt]),
                    "mse":    sum(bucket_mse[dt])/len(bucket_mse[dt]),
                    "n":      len(bucket_rel[dt]),
                }
        return results
