# dataset_fullseq.py
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class Dataset_NS2D_FullSeq_NoWindow(Dataset):

    def __init__(
        self,
        file_path: str,
        n_samples: int,
        T_in: int = 40,
        use_real_time: bool = True,
        add_xy: bool = True,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.file_path = file_path
        self.n_samples = int(n_samples)
        self.T_in = int(T_in)
        self.use_real_time = bool(use_real_time)
        self.add_xy = bool(add_xy)
        self.dtype = dtype
        self.device = device

        # ---- 读取 .mat（h5py）
        with h5py.File(self.file_path, 'r') as f:
            # u: (T_total, H, W, N)  —— 来自 PDEBench / Li et al. 数据格式
            u = np.array(f['u'])            # float32
            # t: (T_total, 1) 或 (T_total,)
            t = np.array(f['t']).squeeze()  # float32, 形状 (T_total,)

        # 转为 [N, T_total, H, W]
        # 原来 u 的维度顺序是 (T, H, W, N)
        u = np.transpose(u, (3, 0, 1, 2))  # -> (N, T_total, H, W)

        self.N, self.T_total, self.H, self.W = u.shape

        # 限制使用的样本条数
        if self.n_samples > self.N:
            raise ValueError(f"n_samples={self.n_samples} > N={self.N}")
        u = u[:self.n_samples]
        self.N = self.n_samples

        # 保存为 torch 张量
        self.u_all = torch.from_numpy(u).to(self.dtype)                   # [N, T_total, H, W]
        self.t_all = torch.from_numpy(t).to(self.dtype)                   # [T_total]

        # 时间戳处理
        if not self.use_real_time:
            # 用等距的 0..T_total-1
            self.t_all = torch.arange(self.T_total, dtype=self.dtype)

        # 预生成 XY 网格（归一化到 [0,1]）
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, self.H, dtype=self.dtype),
            torch.linspace(0.0, 1.0, self.W, dtype=self.dtype),
            indexing='ij'
        )
        # [H, W]
        self.grid_x = xx            # X(x,y)
        self.grid_y = yy            # Y(x,y)

    def __len__(self):
        return self.N

    def _to_device(self, *tensors):
        if self.device is None:
            return tensors
        return tuple(t.to(self.device, non_blocking=True) for t in tensors)

    def __getitem__(self, idx: int):
        """
        返回：
          sample = {
            'x_seq':   [T_in, 3, H, W]   —— 输入给模型的整序列（前 T_in）
            't_in':    [T_in]            —— 前 T_in 的对应时间
            'u_all':   [T_total, 1, H, W]—— 全时长真值（便于训练/验证灵活地用 supervise）
            't_all':   [T_total]         —— 全时长时间戳
            'meta':    dict              —— 附带信息（索引等）
          }
        说明：
          - 如果你训练时只想监督前 T_in，可用 (x_seq, t_in) → 模型输出  → 与 u_all[:T_in] 对齐计算 loss
          - 如果你测试想外插，可将 query_ts = t_all[T_in:] 传给模型，用输出与 u_all[T_in:] 对齐计算误差
        """
        # 取该样本的全时长场： [T_total, H, W]
        u_seq = self.u_all[idx]                                 # [T_total, H, W]

        # 前 T_in 帧作为模型输入 u_in： [T_in, H, W]
        if self.T_in > self.T_total:
            raise ValueError(f"T_in={self.T_in} > T_total={self.T_total}")
        u_in = u_seq[:self.T_in]                                 # [T_in, H, W]
        t_in = self.t_all[:self.T_in]                            # [T_in]

        # 构造输入通道 [u, X, Y]
        if self.add_xy:
            # 扩展到时间维：把 [H,W] 复制到 [T_in, H, W]
            X_rep = self.grid_x.unsqueeze(0).expand(self.T_in, -1, -1)     # [T_in, H, W]
            Y_rep = self.grid_y.unsqueeze(0).expand(self.T_in, -1, -1)     # [T_in, H, W]
            # 堆叠成 [T_in, 3, H, W]
            x_seq = torch.stack([u_in, X_rep, Y_rep], dim=1)               # [T_in, 3, H, W]
        else:
            # 只用 u（保持接口一致，多一个“通道维”）
            x_seq = u_in.unsqueeze(1)                                      # [T_in, 1, H, W]

        # 全时长真值用于灵活监督/评估： [T_total, 1, H, W]
        u_all = u_seq.unsqueeze(1)                                         # [T_total, 1, H, W]
        t_all = self.t_all.clone()                                         # [T_total]

        # 可选搬设备
        x_seq, t_in, u_all, t_all = self._to_device(x_seq, t_in, u_all, t_all)

        sample = {
            'x_seq': x_seq,     # [T_in, 3, H, W]
            't_in':  t_in,      # [T_in]
            'u_all': u_all,     # [T_total, 1, H, W]
            't_all': t_all,     # [T_total]
            'meta':  {'index': idx, 'H': self.H, 'W': self.W, 'T_in': self.T_in, 'T_total': self.T_total}
        }
        return sample
