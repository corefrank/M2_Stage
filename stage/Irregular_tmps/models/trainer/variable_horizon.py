# models/trainer/variable_horizon.py
import math
import torch
import torch.nn.functional as F
from tqdm import tqdm
from typing import Iterable, Dict, Tuple, Optional, List
import random

def _to_hw3(u_hw: torch.Tensor, X_chw: torch.Tensor, Y_chw: torch.Tensor) -> torch.Tensor:
    """
    u_hw:  [B,1,H,W]
    X_chw: [1,1,H,W]
    Y_chw: [1,1,H,W]
    return: [B,3,H,W]  = cat([u, X, Y], dim=1)
    """
    B, _, H, W = u_hw.shape
    # 广播到 batch 维
    Xb = X_chw.expand(B, -1, -1, -1)  # [B,1,H,W]
    Yb = Y_chw.expand(B, -1, -1, -1)  # [B,1,H,W]
    return torch.cat([u_hw, Xb, Yb], dim=1)

@torch.no_grad()
def rel_l2(pred: torch.Tensor, tgt: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    逐样本相对L2，然后取平均。
    输入: [B,1,H,W]
    """
    B = pred.shape[0]
    diff = (pred - tgt).reshape(B, -1)
    tgtv = tgt.reshape(B, -1)
    num = torch.linalg.norm(diff, dim=1)
    den = torch.linalg.norm(tgtv, dim=1) + eps
    return (num / den).mean()

class VariableHorizonEvaluator:
    """
    适用于你的 FNO2D 一步模型（in: [u_t, X, Y], out: u_{t+1}）。
    - Scenario A: 固定起点 t_start=0（论文里常写 t=1），评估若干 Δt。
    - Scenario B: 在整条轨迹上随机采样若干 (t, Δt) 对。
    """
    def __init__(
        self,
        model: torch.nn.Module,
        dataset,                # 需要 dataset.u, dataset.X, dataset.Y
        device: torch.device,
        traj_indices: Optional[Iterable[int]] = None,  # 评估哪些轨迹；None则默认随机取若干
        seed: int = 42
    ):
        self.model   = model.to(device).eval()
        self.ds      = dataset
        self.device  = device
        random.seed(seed)

        # 取基础信息
        self.N, self.T, self.H, self.W = self.ds.u.shape  # [N,T,H,W]
        # 处理 X, Y 到 [1,1,H,W]
        X = self.ds.X
        Y = self.ds.Y
        if X.dim() == 2:      # [H,W] -> [1,1,H,W]
            X = X.unsqueeze(0).unsqueeze(0)
        elif X.dim() == 3:    # [1,H,W] -> [1,1,H,W]
            X = X.unsqueeze(1)
        if Y.dim() == 2:
            Y = Y.unsqueeze(0).unsqueeze(0)
        elif Y.dim() == 3:
            Y = Y.unsqueeze(1)
        self.XCHW = X.to(device)  # [1,1,H,W]
        self.YCHW = Y.to(device)  # [1,1,H,W]
        # 选择轨迹
        if traj_indices is None:
            # 默认抽 256 条（或所有N中较小的）
            M = min(256, self.N)
            self.traj_indices = random.sample(range(self.N), M)
        else:
            self.traj_indices = list(traj_indices)

    @torch.no_grad()
    def _roll_k(self, u0_hw: torch.Tensor, k: int) -> torch.Tensor:
        ut = u0_hw  # [B,1,H,W]
        for _ in range(k):
            x_in = _to_hw3(ut, self.XCHW, self.YCHW)  # 现在形状一致
            ut   = self.model(x_in.to(self.device))   # [B,1,H,W]
        return ut


    def scenario_a(
        self,
        allowed_dts: Iterable[int] = (1, 2, 5, 10, 20, 200),
        t_start: int = 0,
        max_trajs: Optional[int] = None,
        show_progress: bool = True,
    ) -> Dict[int, Dict[str, float]]:
        """
        固定起点 t_start（默认0），评估多个 Δt。
        返回: {Δt: {"rel_l2": float, "mse": float, "n": int}}
        会自动过滤超过时间长度的 Δt（Δt <= T-1-t_start）。
        """
        # 过滤非法 Δt
        max_dt = self.T - 1 - t_start
        dts = [dt for dt in allowed_dts if dt <= max_dt and dt > 0]
        if len(dts) == 0:
            raise ValueError(f"No valid Δt. With T={self.T}, t_start={t_start}, the maximum is {max_dt}.")

        trajs = self.traj_indices[: (max_trajs or len(self.traj_indices))]
        results = {}
        iterator = dts
        if show_progress:
            iterator = tqdm(dts, desc="Scenario A (fixed start)")

        for dt in iterator:
            errs_rel = []
            errs_mse = []
            for n in trajs:
                # 取 u_t, u_{t+dt}
                u_seq = self.ds.u[n]        # [T,H,W]
                u_t   = u_seq[t_start]      # [H,W]
                u_td  = u_seq[t_start+dt]   # [H,W]
                # batch=1
                u_t_b = u_t.unsqueeze(0).unsqueeze(0).to(self.device)    # [1,1,H,W]
                u_td_b= u_td.unsqueeze(0).unsqueeze(0).to(self.device)   # [1,1,H,W]
                u_hat = self._roll_k(u_t_b, dt)                          # [1,1,H,W]
                errs_rel.append(rel_l2(u_hat, u_td_b).item())
                errs_mse.append(F.mse_loss(u_hat, u_td_b).item())

            results[dt] = {
                "rel_l2": sum(errs_rel)/len(errs_rel),
                "mse":    sum(errs_mse)/len(errs_mse),
                "n":      len(errs_rel),
            }
        return results

    def scenario_b(
        self,
        max_pairs_per_traj: int = 64,
        dt_candidates: Optional[Iterable[int]] = None,
        show_progress: bool = True,
    ) -> Dict[int, Dict[str, float]]:
        """
        任意起点 t，任意 Δt（可选候选集）。对每条轨迹随机抽若干 (t, Δt) 对。
        返回: {Δt: {"rel_l2": mean_rel, "mse": mean_mse, "n": count}}
        """
        trajs = self.traj_indices
        # 如果不给 dt_candidates，就用 1..T-1 的全范围
        if dt_candidates is None:
            dt_candidates = list(range(1, self.T))  # 1..T-1
        dt_candidates = [dt for dt in dt_candidates if dt > 0 and dt < self.T]

        # 为了统计按 Δt 聚合
        bucket_rel: Dict[int, List[float]] = {dt: [] for dt in dt_candidates}
        bucket_mse: Dict[int, List[float]] = {dt: [] for dt in dt_candidates}

        iterator = trajs
        if show_progress:
            iterator = tqdm(trajs, desc="Scenario B (arbitrary start/gap)")

        for n in iterator:
            u_seq = self.ds.u[n]     # [T,H,W]
            # 可达的 dt 取决于每个 t：t+dt < T
            # 随机抽取若干对
            pairs = 0
            while pairs < max_pairs_per_traj:
                dt = random.choice(dt_candidates)
                t  = random.randint(0, self.T - 1 - dt)
                u_t  = u_seq[t]
                u_td = u_seq[t + dt]
                u_t_b  = u_t.unsqueeze(0).unsqueeze(0).to(self.device)
                u_td_b = u_td.unsqueeze(0).unsqueeze(0).to(self.device)
                u_hat  = self._roll_k(u_t_b, dt)
                bucket_rel[dt].append(rel_l2(u_hat, u_td_b).item())
                bucket_mse[dt].append(F.mse_loss(u_hat, u_td_b).item())
                pairs += 1

        # 聚合
        results = {}
        for dt in dt_candidates:
            vals_rel = bucket_rel[dt]
            vals_mse = bucket_mse[dt]
            if len(vals_rel) == 0:
                continue
            results[dt] = {
                "rel_l2": sum(vals_rel)/len(vals_rel),
                "mse":    sum(vals_mse)/len(vals_mse),
                "n":      len(vals_rel),
            }
        return results
