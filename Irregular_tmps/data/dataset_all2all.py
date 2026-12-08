# data/dataset_curriculum_all2all.py
import numpy as np
import torch
from torch.utils.data import Dataset
import h5py
import random

class Dataset_NS2D_FNO_Curriculum(Dataset):
    """
    混合策略：
      - Warmup：仅 Δt=1（one-step）
      - Curriculum 后：按权重加权采样 Δt ∈ allowed_dts
    与 neuralop.FNO 的方案A匹配：仅提供 u 和 Δt 通道，坐标由模型 grid embedding 自动加。

    返回：
      x: [2, H, W] = [u(t_i), Δt_norm]
      y: [1, H, W] = u(t_j)
      dt: int (未归一化，便于统计)
    """
    def __init__(self,
                 file_path: str,
                 n_samples: int = 10000,
                 # Curriculum
                 allowed_dts=(1, 2, 5, 10),
                 dt_weights=(0.7, 0.2, 0.07, 0.03),
                 warmup_ratio: float = 0.3,      # 前30% epoch 只用 Δt=1
                 # 采样范围
                 min_dt: int = 1,
                 max_dt: int | None = None,
                 # Δt 归一化策略
                 dt_norm_mode: str = "max",      # "max" | "range" | None
                 seed: int = 42):
        super().__init__()
        self.file_path = file_path
        self.n_samples = n_samples

        # curriculum 配置
        self.allowed_dts = list(allowed_dts)
        self.dt_weights  = list(dt_weights)
        assert len(self.allowed_dts) == len(self.dt_weights)
        assert 1 in self.allowed_dts, "allowed_dts 必须包含 1 才能进行 warmup"

        self.warmup_ratio   = float(warmup_ratio)
        self.curriculum_on  = False  # 是否进入加权 all-to-all 阶段（由 set_epoch 控制）
        self.total_epochs   = None
        self.current_epoch  = None

        self.min_dt = min_dt
        self.max_dt_user = max_dt
        self.dt_norm_mode = dt_norm_mode

        self.rng = random.Random(seed)

        # 读取数据 u(t,x,y)
        with h5py.File(file_path, 'r') as f:
            u = np.array(f['u'])  # (T, H, W, N)
        u = np.transpose(u, (3, 0, 1, 2)).astype(np.float32)  # (N, T, H, W)
        self.u = u
        self.N, self.T, self.H, self.W = self.u.shape

        # 设置 max_dt
        self.max_dt = (self.T - 1) if self.max_dt_user is None else min(self.max_dt_user, self.T - 1)

        # 简单全局归一化（可换为更复杂策略）
        mean, std = self.u.mean(), self.u.std() + 1e-6
        self.u = (self.u - mean) / std

        # 预计算 allowed_dts 中可用的最大值，避免越界
        self.max_allowed_dt = min(max(self.allowed_dts), self.max_dt)

        # 将权重归一化
        wsum = sum(self.dt_weights)
        self.dt_weights = [w / wsum for w in self.dt_weights]

    # ---- 让 Trainer 在每个 epoch 开头调用，以切换 warmup / curriculum ----
    def set_epoch(self, epoch: int, total_epochs: int):
        self.current_epoch = epoch
        self.total_epochs  = total_epochs
        # 进入 curriculum 的判据：epoch 进度超过 warmup_ratio
        self.curriculum_on = (epoch / max(total_epochs, 1)) >= self.warmup_ratio

    def __len__(self):
        return self.n_samples

    def _pick_dt(self):
        if not self.curriculum_on:
            # Warmup：严格 Δt=1
            return 1
        # Curriculum：按权重采样 allowed_dts，但不能超过 max_dt / 序列边界
        # 这里直接用权重采样；也可按当前 t_i 裁剪，但实现更复杂
        return self.rng.choices(self.allowed_dts, weights=self.dt_weights, k=1)[0]

    def _norm_dt(self, dt: int):
        if self.dt_norm_mode == "max":
            return dt / float(self.T - 1)
        elif self.dt_norm_mode == "range":
            lo, hi = self.min_dt, self.max_allowed_dt
            return (dt - lo) / float(max(hi - lo, 1e-6))
        else:
            return float(dt)

    def __getitem__(self, idx):
        # 采样一个样本 & 时间对
        sim_idx = self.rng.randint(0, self.N - 1)

        dt = self._pick_dt()
        # 保证 t_i + dt 不越界
        t_i_max = self.T - dt - 1
        t_i = self.rng.randint(0, t_i_max)
        t_j = t_i + dt

        u_ti = self.u[sim_idx, t_i]  # [H,W]
        u_tj = self.u[sim_idx, t_j]  # [H,W]

        # 输入：u + Δt 常数通道（与 neuralop 的 grid embedding 方案兼容）
        dt_norm = self._norm_dt(dt)
        u_ti_t  = torch.from_numpy(u_ti).unsqueeze(0)                  # [1,H,W]
        dt_map  = torch.full_like(u_ti_t, fill_value=dt_norm)          # [1,H,W]
        x = torch.cat([u_ti_t, dt_map], dim=0)                         # [2,H,W]
        y = torch.from_numpy(u_tj).unsqueeze(0)                        # [1,H,W]
        return x, y, dt
