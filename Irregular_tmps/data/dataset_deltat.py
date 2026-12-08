import torch
from torch.utils.data import Dataset, Subset
import h5py
import numpy as np
class Dataset_NS2D_FNO(Dataset):
    def __init__(self, file_path: str, n_samples: int=None, dtype=torch.float32,
                 normalize_time: bool = True):   # NEW: 是否把时间归一化到[0,1]
        self.file_path, self.dtype = file_path, dtype

        with h5py.File(file_path, 'r') as f:
            u = np.array(f['u'])            # [T, H, W, N]
            if 't' in f.keys():             # NEW: 读取时间轴
                t = np.array(f['t']).squeeze()  # [T] or [T,1] -> [T]
            else:
                # 没有 t 时，默认等间隔索引时间 1..T
                t = np.arange(u.shape[0], dtype=np.float32) + 1

        # [T,H,W,N] -> [N,T,H,W]
        u = np.transpose(u, (3, 0, 1, 2))
        if n_samples is not None:
            u = u[:n_samples]

        self.u = torch.from_numpy(u).to(self.dtype)         # [N,T,H,W]
        self.t = torch.from_numpy(t).to(self.dtype)         # [T]
        self.N, self.T, self.H, self.W = self.u.shape

        # 归一化时间（可选）
        if normalize_time:
            t_min, t_max = float(self.t.min()), float(self.t.max())
            scale = (t_max - t_min) if (t_max > t_min) else 1.0
            self.t_norm = (self.t - t_min) / scale          # [0,1]
        else:
            self.t_norm = self.t.clone()

        # 预先计算 Δt 序列（对应每个 t_idx -> t_idx+1 的步长）
        self.dt_seq = self.t_norm[1:] - self.t_norm[:-1]    # [T-1]

        # 坐标通道
        x = torch.linspace(0., 1., self.W, dtype=self.dtype)
        y = torch.linspace(0., 1., self.H, dtype=self.dtype)
        X, Y = torch.meshgrid(y, x, indexing='ij')
        self.X = X.unsqueeze(0)  # [1,H,W]
        self.Y = Y.unsqueeze(0)  # [1,H,W]

    def __len__(self):
        # 每个样本可形成 (T-1) 个 (t -> t+1) 训练对
        return self.N * (self.T - 1)

    def __getitem__(self, idx):
        sim_idx = idx // (self.T - 1)
        t_idx   = idx %  (self.T - 1)

        u_t   = self.u[sim_idx, t_idx]       # [H,W]
        u_tp1 = self.u[sim_idx, t_idx + 1]   # [H,W]

        # 标量 Δt（供 Conditional LayerNorm 使用）
        dt_scalar = self.dt_seq[t_idx].unsqueeze(0)         # [1]

        # 显式 Δt 通道（H×W 常数平面）
        dt_map = dt_scalar.view(1,1,1).expand(1, self.H, self.W)  # [1,H,W]

        # 输入拼接：[u_t, X, Y, Δt_map]  ==> 4 通道
        x_in = torch.stack([u_t, self.X.squeeze(0), self.Y.squeeze(0)], dim=0) # [3,H,W]
        x_in = torch.cat([x_in, dt_map], dim=0)                                 # [4,H,W]

        y_out = u_tp1.unsqueeze(0)  # [1,H,W]
        return x_in, y_out, dt_scalar  # NEW: 返回 (x, y, time)

    def inspect(self):
        print(f"N={self.N}, T={self.T}, H={self.H}, W={self.W}, in=[4,H,W], out=[1,H,W]")
