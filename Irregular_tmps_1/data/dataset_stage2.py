# dataset_stage2.py
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Optional, Sequence, Callable, Union, Tuple

IndexLike = Union[Sequence[int], np.ndarray, torch.Tensor]
Selector = Union[IndexLike, Callable[[int], IndexLike], None]


# -----------------------------
# 基础底座：一次性读入 -> 供子视图复用
# -----------------------------
class NS2DBase:
    """
    读取 .mat:
      - u: (T, H, W, N)
      - t: (T, 1) or (T,)
    转成:
      - u_all: [N, T, H, W]
      - t_all: [T]
    """
    def __init__(self, file_path: str, n_samples: Optional[int] = None,
                 dtype=torch.float32, normalize: bool = False):
        with h5py.File(file_path, 'r') as f:
            u = np.array(f['u'])        # (T,H,W,N)
            t = np.array(f['t']).squeeze()

        # [N,T,H,W]
        u = np.transpose(u, (3, 0, 1, 2))
        N_all, T_total, H, W = u.shape

        if n_samples is None:
            n_samples = N_all
        if n_samples > N_all:
            raise ValueError(f"n_samples={n_samples} > available={N_all}")

        self.u_all = torch.from_numpy(u[:n_samples]).to(dtype)   # [N,T,H,W]
        self.t_all = torch.from_numpy(t).to(dtype)               # [T]
        self.N = n_samples
        self.T_total = T_total
        self.H, self.W = H, W

        # 可选标准化（对 u 全局）
        self.norm = None
        if normalize:
            mean = self.u_all.mean()
            std = self.u_all.std().clamp_min(1e-6)
            self.u_all = (self.u_all - mean) / std
            self.norm = (mean, std)

    def make_xy(self, normalized: bool = True, dtype=torch.float32):
        if normalized:
            xs = torch.linspace(0.0, 1.0, self.W, dtype=dtype)
            ys = torch.linspace(0.0, 1.0, self.H, dtype=dtype)
        else:
            xs = torch.arange(self.W, dtype=dtype)
            ys = torch.arange(self.H, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')
        return xx, yy  # [H,W], [H,W]


# -----------------------------
# 时间索引工具
# -----------------------------
def ensure_indices(selector: Selector, T_total: int) -> np.ndarray:
    """
    将 selector 统一转换为 np.ndarray[int]：
      - None:            -> [0..T_total-1]
      - callable(T):     -> 返回的索引
      - array-like:      -> 自身
    并进行去重 + 排序 + 边界裁剪
    """
    if selector is None:
        idx = np.arange(T_total, dtype=np.int64)
    elif callable(selector):
        idx = selector(T_total)
        idx = np.asarray(idx, dtype=np.int64)
    else:
        idx = np.asarray(selector, dtype=np.int64)

    idx = np.unique(idx)
    idx = idx[(idx >= 0) & (idx < T_total)]
    return idx


def make_step_selector(step: int, start: int = 0, limit_T: Optional[int] = None):
    """
    生成一个 callable：
      - 从 start 开始，每隔 step 取一个时间点
      - 若 limit_T 不为 None，则最多取到 start+(limit_T-1)*step
      例如: step=2, start=0, limit_T=10 -> [0,2,4,6,8,10,12,14,16,18] (会再被 ensure_indices() 截到 T_total 范围)
    """
    def _sel(T_total: int):
        if limit_T is None:
            max_end = T_total - 1
        else:
            max_end = min(start + (limit_T - 1) * step, T_total - 1)
        return np.arange(start, max_end + 1, step, dtype=np.int64)
    return _sel


# -----------------------------
# Stage-2 专用 Dataset
# -----------------------------
class Dataset_NS2D_Stage2(Dataset):
    """
    目的：为 Stage-2 (FNO + ContiFormer) 提供序列：
      - x_seq: [T_in, C_in, H, W]，其中 C_in=3=(u,x,y)
      - t_seq: [T_in]
      - y_seq: [T_tgt, 1, H, W]   （监督目标；若不指定，默认与 x_seq 时间对齐）
    功能：
      - 控制输入时间步总数 T_in（limit_T_in）
      - 控制输入时间索引（显式列表或按步长 step 取如 0,2,4,...）
      - 控制目标时间索引（不设则等于输入索引）
    """
    def __init__(self,
                 file_path: str,
                 n_samples: Optional[int] = None,
                 add_xy: bool = True,
                 # 输入时间索引控制（两选一）：indices_in 或 (step_in, start_in, limit_T_in)
                 indices_in: Selector = None,
                 step_in: Optional[int] = None,
                 start_in: int = 0,
                 limit_T_in: Optional[int] = None,
                 # 目标时间索引（可与输入不同；不设则=输入）
                 indices_tgt: Selector = None,
                 # 其他
                 dtype=torch.float32,
                 normalize: bool = False,
                 device: Optional[torch.device] = None,
                 t_norm: bool = False):
        super().__init__()
        self.base = NS2DBase(file_path, n_samples=n_samples, dtype=dtype, normalize=normalize)
        self.add_xy = add_xy
        self.dtype = dtype
        self.device = device
        self.t_norm = t_norm  

        self.grid_x, self.grid_y = self.base.make_xy(True, dtype)

        # ---- 计算输入索引 ----
        if indices_in is None and step_in is not None:
            indices_in = make_step_selector(step=step_in, start=start_in, limit_T=limit_T_in)
        self.idx_in = ensure_indices(indices_in, self.base.T_total)  # [T_in]

        # ---- 计算目标索引（默认等于输入）----
        if indices_tgt is None:
            self.idx_tgt = self.idx_in.copy()
        else:
            self.idx_tgt = ensure_indices(indices_tgt, self.base.T_total)

        # 一些元信息
        self.N = self.base.N
        self.T_in = len(self.idx_in)
        self.T_tgt = len(self.idx_tgt)
        self.H, self.W = self.base.H, self.base.W

        if self.T_in == 0:
            raise ValueError("T_in == 0，输入时间步为空。请检查 indices_in 或 step_in。")

    def __len__(self):
        return self.N

    def _to_device(self, *tensors):
        if self.device is None:
            return tensors
        return tuple(t.to(self.device, non_blocking=True) for t in tensors)

    def __getitem__(self, idx):
        """
        返回：
          x_seq: [T_in, 3, H, W]
          t_seq: [T_in]
          y_seq: [T_tgt, 1, H, W]
          meta:  dict(原始索引等)
        """
        u_seq = self.base.u_all[idx]     # [T, H, W]
        t_all = self.base.t_all          # [T]

        u_in = u_seq[self.idx_in]        # [T_in, H, W]
        t_in = t_all[self.idx_in] 
        u_tgt = u_seq[self.idx_tgt].unsqueeze(1)  # [T_tgt, 1, H, W]

        if self.add_xy:
            X = self.grid_x
            Y = self.grid_y
            X_rep = X.unsqueeze(0).expand(self.T_in, -1, -1)  # [T_in,H,W]
            Y_rep = Y.unsqueeze(0).expand(self.T_in, -1, -1)  # [T_in,H,W]
            x_seq = torch.stack([u_in, X_rep, Y_rep], dim=1)  # [T_in,3,H,W]
        else:
            x_seq = u_in.unsqueeze(1)                         # [T_in,1,H,W]
        
        # ---- (可选) 时间归一化 ----
        if getattr(self, "t_norm", False):
            t_min = t_in.min()
            t_max = t_in.max()
            if (t_max - t_min) > 1e-8:
                t_in = (t_in - t_min) / (t_max - t_min)
            else:
                t_in = torch.zeros_like(t_in)




        sample = {
            "x_seq": x_seq,          # [T_in, C_in, H, W]
            "t_seq": t_in,           # [T_in]
            "y_seq": u_tgt,          # [T_tgt, 1, H, W]
            "meta": {
                "index": idx,
                "H": self.H, "W": self.W,
                "T_total": self.base.T_total,
                "idx_in": self.idx_in,
                "idx_tgt": self.idx_tgt
            }
        }
        return sample


# -----------------------------
# 便捷选择器（可选）
# -----------------------------
def every_k_indices(k: int, start: int = 0):
    return make_step_selector(step=k, start=start, limit_T=None)

def first_T_indices(T: int, start: int = 0):
    def _sel(T_total: int):
        end = min(start + T - 1, T_total - 1)
        return np.arange(start, end + 1, dtype=np.int64)
    return _sel
