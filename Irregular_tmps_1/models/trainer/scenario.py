# models/trainer/variable_horizon_direct.py
import torch
import torch.nn.functional as F
from typing import Optional, List, Dict, Iterable
import random
from tqdm import tqdm

@torch.no_grad()
def rel_l2(pred: torch.Tensor, tgt: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Relative L2 per sample then mean over batch.
    pred, tgt: [B, 1, H, W]
    """
    B = pred.shape[0]
    diff = (pred - tgt).reshape(B, -1)
    tgtv = tgt.reshape(B, -1)
    return (torch.linalg.norm(diff, dim=1) / (torch.linalg.norm(tgtv, dim=1) + eps)).mean()

def _print_results(self, name: str, results: Dict[int, Dict]):
    print(f"\n{name} results:")
    for dt, r in sorted(results.items()):
        print(f"  Δt={dt:>3d} | rel_l2={r['rel_l2']:.6f} | mse={r['mse']:.6f} | n={r['n']}")
    print("-" * 60)

class OneShotDeltaEvaluator:
    """
    兼容两类模型：
      1) Δt-conditioned: forward(hist_xy:[B,k,3,H,W], dt:[B,1]) -> [B,1,H,W]
      2) one-step / one-shot: forward(x:[B,3,H,W]) -> [B,1,H,W]
         或需要 [B,4,H,W]（把 dt 映射为常量通道） -> [B,1,H,W]

    dataset 需提供：ds.u [N,T,H,W], ds.X [H,W] or [1,H,W], ds.Y [H,W] or [1,H,W]
    """

    def __init__(self,
                 model,
                 dataset,
                 device,
                 traj_indices: Optional[List[int]] = None,
                 seed: int = 42,
                 window_size: int = 4,
                 use_dt_norm: bool = False):
        self.model  = model.to(device).eval()
        self.ds     = dataset
        self.device = device
        self.k      = int(max(1, window_size))     # 窗口长度
        self.use_dt_norm = bool(use_dt_norm)

        random.seed(seed)
        self.u = self.ds.u.to(device)              # [N,T,H,W]
        self.N, self.T, self.H, self.W = self.u.shape

        # 统一 X/Y 为 [1,H,W]
        X = self.ds.X
        Y = self.ds.Y
        if X.ndim == 2: X = X.unsqueeze(0)
        if Y.ndim == 2: Y = Y.unsqueeze(0)
        self.X = X.to(device)                      # [1,H,W]
        self.Y = Y.to(device)                      # [1,H,W]

        if traj_indices is None:
            M = min(256, self.N)
            self.traj_indices = random.sample(range(self.N), M)
        else:
            self.traj_indices = list(traj_indices)

        # 物理时间（可选）
        self.t_phys = getattr(self.ds, 't_phys', None)
        self.t_span = getattr(self.ds, 't_span', None)

        # 显式能力标志（可在模型里设置）
        self.accepts_dt  = bool(getattr(self.model, 'accepts_dt', False))
        self.need_dt_map = bool(getattr(self.model, 'need_dt_map', False))

    # ---------- helpers ----------
    def _dt_norm(self, t0: int, dt: int) -> float:
        if self.t_phys is not None and self.t_span is not None:
            dphys = float(self.t_phys[t0 + dt] - self.t_phys[t0])
            return dphys / max(self.t_span, 1e-8)
        return dt / (self.T - 1)

    def _stack_hist_xy(self, u_win: torch.Tensor) -> torch.Tensor:
        """
        u_win: [k,H,W]  -> hist_xy: [1,k,3,H,W]  (channels per frame: [u, X, Y])
        """
        k = u_win.shape[0]
        Xw = self.X.expand(k, -1, -1)             # [k,H,W]
        Yw = self.Y.expand(k, -1, -1)             # [k,H,W]
        hw = torch.stack([u_win, Xw, Yw], dim=1)  # [k,3,H,W]
        return hw.unsqueeze(0)                    # [1,k,3,H,W]

    def _make_hist_window(self, u_seq: torch.Tensor, t: int) -> torch.Tensor:
        """
        u_seq: [T,H,W], t >= k-1
        """
        u_win = u_seq[t - self.k + 1: t + 1]      # [k,H,W]
        return self._stack_hist_xy(u_win).to(self.device)

    def _make_hist_window_with_pad(self, u_seq: torch.Tensor, t: int, pad_left: bool) -> torch.Tensor:
        """
        pad_left=True 时允许 t < k-1：左侧用 u[0] 补齐窗口长度
        """
        if (t - self.k + 1) >= 0 or not pad_left:
            return self._make_hist_window(u_seq, max(t, self.k - 1))

        need = self.k - (t + 1)
        left = u_seq[0:1].repeat(need, 1, 1)      # [need,H,W]
        right = u_seq[0:t+1]                      # [t+1,H,W]
        u_win = torch.cat([left, right], dim=0)   # [k,H,W]
        return self._stack_hist_xy(u_win).to(self.device)

    def _make_dt_tensor(self, dt_raw: int, t0: int, B: int, dtype: torch.dtype) -> torch.Tensor:
        if self.use_dt_norm:
            v = self._dt_norm(t0, int(dt_raw))
        else:
            v = int(dt_raw)
        return torch.tensor([[v]], device=self.device, dtype=dtype).expand(B, 1)

    def _forward_direct(self, hist_xy: torch.Tensor, dt_raw: int, t0: int) -> torch.Tensor:
        """
        Direct jump:
          - 若模型声明 accepts_dt=True，调用 model(hist_xy, dt)
          - 否则回退为：
              a) 若 need_dt_map=True：拼 [last, dt_map] 后 model(x4)
              b) 否则仅用最后一帧 3 通道 model(last)
        返回: [B,1,H,W]
        """
        B = hist_xy.shape[0]
        dtype = hist_xy.dtype
        last = hist_xy[:, -1]                     # [B,3,H,W]
        dtv = self._make_dt_tensor(dt_raw, t0, B, dtype)

        if self.accepts_dt:
            return self.model(hist_xy, dtv)

        if self.need_dt_map:
            dt_map = dtv.view(B, 1, 1, 1).expand(-1, 1, self.H, self.W)  # [B,1,H,W]
            x4 = torch.cat([last, dt_map], dim=1)                        # [B,4,H,W]
            return self.model(x4)

        # one-step / one-shot
        return self.model(last)

    def _forward_one_step(self, hist_xy: torch.Tensor, t0_cur: int) -> torch.Tensor:
        """
        单步预测（Δt=1）
        - 若 accepts_dt=True 优先传 dt=1
        - 否则根据 need_dt_map / last 走分支
        返回: [B,1,H,W]
        """
        return self._forward_direct(hist_xy, dt_raw=1, t0=t0_cur)

    def _rollout(self, u_seq: torch.Tensor, t_start: int, dt_steps: int, pad_left: bool=False) -> torch.Tensor:
        """
        从 t_start 开始 roll Δt 次：
          每一步用上一窗口做单步预测，然后滑窗追加预测帧。
        返回最后一步预测：û_{t_start+Δt}  [1,1,H,W]
        """
        # 初始化窗口
        hist_xy = self._make_hist_window_with_pad(u_seq, t_start, pad_left=pad_left)  # [1,k,3,H,W]
        # 维护一个 u_win 缓存（仅 u 通道，便于滑窗）
        u_win = hist_xy[0, :, 0].clone()   # [k,H,W]

        t_cur = t_start
        pred = None
        for _ in range(int(dt_steps)):
            # 构建当前 hist_xy（用缓存 u_win + 固定 X/Y）
            hist_xy = self._stack_hist_xy(u_win).unsqueeze(0).to(self.device)  # [1,k,3,H,W]
            pred = self._forward_one_step(hist_xy, t_cur)                       # [1,1,H,W]
            u_next = pred[0, 0]                                                # [H,W]
            # 滑窗：去掉最老帧，追加预测
            u_win = torch.cat([u_win[1:], u_next.unsqueeze(0)], dim=0)         # [k,H,W]
            t_cur += 1

        return pred  # [1,1,H,W]

    # ---------- Scenario A: 固定起点，预设 Δt（Direct） ----------
    @torch.no_grad()
    def scenario_a(self,
                   allowed_dts: Iterable[int] = (1,2,5,10,20),
                   t_start: int = 0,
                   max_trajs: Optional[int] = None,
                   show_progress: bool = True,
                   pad_left: bool = False) -> Dict[int, Dict]:
        """
        直接一跳到 t_start+Δt（适用于 Δt-aware 模型）
        pad_left=True 时允许 t_start < k-1
        """
        t_safe = max(self.k - 1, int(t_start)) if not pad_left else int(t_start)
        max_dt = self.T - 1 - t_safe
        dts = [dt for dt in allowed_dts if 0 < dt <= max_dt]

        trajs = self.traj_indices[: (max_trajs or len(self.traj_indices))]
        iterator = tqdm(dts, desc="Scenario A (direct)") if show_progress else dts

        results = {}
        for dt in iterator:
            errs_rel, errs_mse = [], []
            for n in trajs:
                u_seq = self.u[n]  # [T,H,W]
                hist = self._make_hist_window_with_pad(u_seq, t_safe, pad_left)  # [1,k,3,H,W]
                u_td = u_seq[t_safe + dt].unsqueeze(0).unsqueeze(0)             # [1,1,H,W]
                u_hat = self._forward_direct(hist, dt_raw=dt, t0=t_safe)        # [1,1,H,W]
                errs_rel.append(rel_l2(u_hat, u_td).item())
                errs_mse.append(F.mse_loss(u_hat, u_td).item())
            results[dt] = {
                "rel_l2": sum(errs_rel)/len(errs_rel),
                "mse":    sum(errs_mse)/len(errs_mse),
                "n":      len(errs_rel),
            }
        if show_progress:
            self._print_results("Scenario A (direct)", results)
        return results

    # ---------- Scenario A: 固定起点，预设 Δt（Rollout） ----------
    @torch.no_grad()
    def scenario_a_rollout(self,
                           allowed_dts: Iterable[int] = (1,2,5,10,20),
                           t_start: int = 0,
                           max_trajs: Optional[int] = None,
                           show_progress: bool = True,
                           pad_left: bool = False) -> Dict[int, Dict]:
        """
        Rollout Δt 次（适用于仅学 Δt=1 的 one-step 模型）
        pad_left=True 时允许 t_start < k-1
        """
        t_safe = max(self.k - 1, int(t_start)) if not pad_left else int(t_start)
        max_dt = self.T - 1 - t_safe
        dts = [dt for dt in allowed_dts if 0 < dt <= max_dt]

        trajs = self.traj_indices[: (max_trajs or len(self.traj_indices))]
        iterator = tqdm(dts, desc="Scenario A (rollout)") if show_progress else dts

        results = {}
        for dt in iterator:
            errs_rel, errs_mse = [], []
            for n in trajs:
                u_seq = self.u[n]  # [T,H,W]
                u_hat = self._rollout(u_seq, t_start=t_safe, dt_steps=dt, pad_left=pad_left)  # [1,1,H,W]
                u_td = u_seq[t_safe + dt].unsqueeze(0).unsqueeze(0)                           # [1,1,H,W]
                errs_rel.append(rel_l2(u_hat, u_td).item())
                errs_mse.append(F.mse_loss(u_hat, u_td).item())
            results[dt] = {
                "rel_l2": sum(errs_rel)/len(errs_rel),
                "mse":    sum(errs_mse)/len(errs_mse),
                "n":      len(errs_rel),
            }
        if show_progress:
            self._print_results("Scenario A (rollout)", results)
        return results

    # ---------- Scenario B: 任意起点，任意 Δt（分桶均衡采样 + tqdm） ----------
    @torch.no_grad()
    def scenario_b(self,
                   dt_candidates: Optional[Iterable[int]] = None,
                   pairs_per_dt: int = 200,
                   show_progress: bool = True) -> Dict[int, Dict]:
        """
        按 Δt 分桶，每个 Δt 采 pairs_per_dt 个 (t0, t0+Δt) 样本（跨所有测试轨迹随机抽取），
        并带 tqdm 进度显示（外层 Δt，内层 pair 计数）。
        """
        if dt_candidates is None:
            dt_candidates = (1,2,5,10,20)
        dts = [int(d) for d in dt_candidates if 0 < int(d) < self.T]

        bucket_rel = {d: [] for d in dts}
        bucket_mse = {d: [] for d in dts}

        dt_iter = tqdm(dts, desc="Scenario B (per-Δt)") if show_progress else dts
        for dt in dt_iter:
            need = int(pairs_per_dt)
            inner = tqdm(total=need, desc=f"  Δt={dt}", leave=False) if show_progress else None

            while need > 0:
                # 随机选一条测试轨迹
                n = random.choice(self.traj_indices)
                u_seq = self.u[n]

                # t0 合法范围
                t0_min = self.k - 1
                t0_max = self.T - 1 - dt
                if t0_min > t0_max:
                    break  # 该 Δt 无法取样

                t0 = random.randint(t0_min, t0_max)

                # 构造窗口 & 预测（direct 或 one-step 均可）
                hist = self._make_hist_window(u_seq, t0)                      # [1,k,3,H,W]
                # 这里评估 Scenario B 的 direct 版本（若模型不吃 dt 也会自动回退）
                u_hat = self._forward_direct(hist, dt_raw=dt, t0=t0)         # [1,1,H,W]
                u_td  = u_seq[t0 + dt].unsqueeze(0).unsqueeze(0)             # [1,1,H,W]

                bucket_rel[dt].append(rel_l2(u_hat, u_td).item())
                bucket_mse[dt].append(F.mse_loss(u_hat, u_td).item())

                need -= 1
                if inner is not None:
                    inner.update(1)

            if inner is not None:
                inner.close()

        results = {}
        for dt in dts:
            if bucket_rel[dt]:
                results[dt] = {
                    "rel_l2": sum(bucket_rel[dt])/len(bucket_rel[dt]),
                    "mse":    sum(bucket_mse[dt])/len(bucket_mse[dt]),
                    "n":      len(bucket_rel[dt]),
                }
        if show_progress:
            self._print_results("Scenario B", results)
        return results
