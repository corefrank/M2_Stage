import h5py
import numpy as np
import torch
from torch.utils.data import Dataset



class NS2DBase:
    def __init__(self, file_path: str, n_samples: int | None = None, dtype=torch.float32,
                 T_cap: int | None = None):   # <-- add this
        with h5py.File(file_path, 'r') as f:
            u = np.array(f['u'])                 # (T, H, W, N)
            t = np.array(f['t']).squeeze()       # (T,)
        u = np.transpose(u, (3, 0, 1, 2))        # [N, T, H, W]
        N_all, T_total, H, W = u.shape

        if T_cap is not None:
            T_total = min(T_total, int(T_cap))
            u = u[:, :T_total, ...]
            t = t[:T_total]

        if n_samples is None:
            n_samples = N_all
        if n_samples > N_all:
            raise ValueError(f"n_samples={n_samples} > available={N_all}")

        self.u_all = torch.from_numpy(u[:n_samples]).to(dtype)   # [N, T, H, W]
        self.t_all = torch.from_numpy(t).to(dtype)               # [T]
        self.N = n_samples
        self.T_total = T_total
        self.H, self.W = H, W


    def make_xy(self, normalized: bool = True, dtype=torch.float32):
        if normalized:
            xs = torch.linspace(0.0, 1.0, self.W, dtype=dtype)
            ys = torch.linspace(0.0, 1.0, self.H, dtype=dtype)
        else:
            xs = torch.arange(self.W, dtype=dtype)
            ys = torch.arange(self.H, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')
        return xx, yy  # [H, W], [H, W]

class Dataset_NS2D_OneStepPairs(Dataset):
    def __init__(self, file_path: str, n_samples: int | None = None, add_xy: bool = True,
                 use_real_time: bool = True, dtype=torch.float32, mode: str = 'random',
                 device: torch.device | None = None, seed: int = 42,
                 T_cap: int | None = None):                                  # <-- add
        super().__init__()
        self.base = NS2DBase(file_path, n_samples, dtype, T_cap=T_cap)       # <-- pass

        self.add_xy = add_xy
        self.use_real_time = use_real_time
        self.dtype = dtype
        self.device = device
        self.mode = mode
        self.rng = np.random.default_rng(seed)

        self.grid_x, self.grid_y = self.base.make_xy(True, dtype)  # [H,W]
        self.N = self.base.N
        self.T_total = self.base.T_total
        self.H, self.W = self.base.H, self.base.W

        if mode not in ('random', 'sequential'):
            raise ValueError("mode must be 'random' or 'sequential'")

        # sequential 模式下，我们把 (sample_id, t) 展开为一个大表
        if self.mode == 'sequential':
            pairs = []
            for sid in range(self.N):
                for t in range(self.T_total - 1):
                    pairs.append((sid, t))
            self._pairs = pairs  # list of (sid, t)

    def __len__(self):
        if self.mode == 'random':
            return self.N
        else:
            return len(self._pairs)

    def _to_device(self, *tensors):
        if self.device is None:
            return tensors
        return tuple(t.to(self.device, non_blocking=True) for t in tensors)

    def __getitem__(self, idx):
        if self.mode == 'random':
            sid = int(self.rng.integers(0, self.N))
            t = int(self.rng.integers(0, self.T_total - 1))
        else:
            sid, t = self._pairs[idx]

        u_all = self.base.u_all[sid]                 # [T, H, W]
        u_t   = u_all[t]                             # [H, W]
        u_tp1 = u_all[t+1]                           # [H, W]

        if self.add_xy:
            x = torch.stack([u_t, self.grid_x, self.grid_y], dim=0)   # [3, H, W]
        else:
            x = u_t.unsqueeze(0)                                      # [1, H, W]

        y = u_tp1.unsqueeze(0)                                        # [1, H, W]

        (x, y) = self._to_device(x, y)
        return x, y  # 直接喂给 Stage-1 模型：FNOStage1(x)->y

class Dataset_NS2D_ObsQuery(Dataset):
    def __init__(self, file_path: str, n_samples: int | None = None, add_xy: bool = True,
                 obs_selector=None, query_selector=None, dtype=torch.float32,
                 device: torch.device | None = None, T_cap: int | None = None):  # <-- add
        super().__init__()
        self.base = NS2DBase(file_path, n_samples, dtype, T_cap=T_cap)           # <-- pass


        self.add_xy = add_xy
        self.dtype = dtype
        self.device = device

        self.grid_x, self.grid_y = self.base.make_xy(True, dtype)
        self.N = self.base.N
        self.T_total = self.base.T_total
        self.H, self.W = self.base.H, self.base.W

        self.obs_selector = obs_selector
        self.query_selector = query_selector

    def __len__(self):
        return self.N

    def _select_indices(self, selector):
        # selector 可以是 callable / array-like / None
        if selector is None:
            return np.arange(self.T_total, dtype=np.int64)
        if callable(selector):
            idx = selector(self.T_total)
            return np.asarray(idx, dtype=np.int64)
        return np.asarray(selector, dtype=np.int64)

    def _to_device(self, *tensors):
        if self.device is None:
            return tensors
        return tuple(t.to(self.device, non_blocking=True) for t in tensors)

    def __getitem__(self, idx):
        u_seq = self.base.u_all[idx]      # [T, H, W]
        t_all = self.base.t_all           # [T]

        obs_idx = self._select_indices(self.obs_selector)    # [T_obs]
        qry_idx = self._select_indices(self.query_selector)  # [T_q]

        # 去重 & 排序（可选，稳妥起见）
        obs_idx = np.unique(obs_idx)
        qry_idx = np.unique(qry_idx)

        # 观测序列
        u_obs = u_seq[obs_idx]                     # [T_obs, H, W]
        t_obs = t_all[obs_idx]                     # [T_obs]

        if self.add_xy:
            X_rep = self.grid_x.unsqueeze(0).expand(len(obs_idx), -1, -1)
            Y_rep = self.grid_y.unsqueeze(0).expand(len(obs_idx), -1, -1)
            x_obs = torch.stack([u_obs, X_rep, Y_rep], dim=1)  # [T_obs, 3, H, W]
        else:
            x_obs = u_obs.unsqueeze(1)                         # [T_obs, 1, H, W]

        # 查询真值（用于监督）：只提供目标，不提供输入 u
        u_qry = u_seq[qry_idx].unsqueeze(1)        # [T_q, 1, H, W]
        t_qry = t_all[qry_idx]                     # [T_q]

        x_obs, t_obs, t_qry, u_qry = self._to_device(x_obs, t_obs, t_qry, u_qry)
        sample = {
            "x_obs": x_obs,       # [T_obs, C_in, H, W]
            "t_obs": t_obs,       # [T_obs]
            "t_query": t_qry,     # [T_q]
            "u_query": u_qry,     # [T_q, 1, H, W]
            "meta": {"index": idx, "H": self.H, "W": self.W, "T_total": self.T_total,
                     "T_obs": len(obs_idx), "T_query": len(qry_idx),
                     "obs_idx": obs_idx, "query_idx": qry_idx}
        }
        return sample

# -----------------------------
# 一些便捷的“索引选择器”生成器
# -----------------------------
def every_k_indices(k: int, start: int = 0):
    """
    返回一个 callable：给定 T_total -> np.arange(start, T_total, k)
    例：every_k_indices(5)(50) = [0,5,10,15,20,25,30,35,40,45]
    """
    def _sel(T_total: int):
        return np.arange(start, T_total, k, dtype=np.int64)
    return _sel

def full_indices():
    """返回 callable：全索引 [0..T-1]。"""
    return lambda T_total: np.arange(T_total, dtype=np.int64)

def last_m_indices(m: int):
    """返回 callable：最后 m 个时间点。"""
    def _sel(T_total: int):
        m2 = min(m, T_total)
        return np.arange(T_total - m2, T_total, dtype=np.int64)
    return _sel


import numpy as np

# ===========================================================
# 工具函数：选择观测/查询时间索引
# ===========================================================

def every_k_until(k: int, end_inclusive: int, start: int = 0):
    """
    返回一个 lambda 函数：在给定总长度 T_total 下，返回 [start, start+k, ..., end_inclusive]。
    若 T_total < end_inclusive，则自动截断。
    例：
        f = every_k_until(5, 40)
        f(50) -> [0,5,10,15,20,25,30,35,40]
        f(30) -> [0,5,10,15,20,25,30]
    """
    return lambda T: np.arange(start, min(end_inclusive, T - 1) + 1, k, dtype=np.int64)


def full_indices():
    """
    返回一个 lambda 函数：给定 T_total -> [0, 1, 2, ..., T_total-1]。
    用于 “全时刻观测” 的情况。
    """
    return lambda T: np.arange(T, dtype=np.int64)
