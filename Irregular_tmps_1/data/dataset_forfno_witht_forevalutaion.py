# data/dataset_dt.py
import torch
from torch.utils.data import Dataset
import numpy as np
import random

class Dataset_NS2D_FNO_DeltaT(Dataset):
    """
    One-shot Δt dataset for Navier–Stokes 2D:
      input  = [u_t, X, Y, dt_norm]   (4, H, W)
      target =  u_{t+Δt}              (1, H, W)

    Assumptions:
      - self.u: [N, T, H, W] float32
      - self.t: [T, 1]       float32 (physical time stamps)
      - self.X, self.Y: [H, W] or [1,H,W]
      - Δt_norm = (t_phys[t+Δt] - t_phys[t]) / (t_phys[-1] - t_phys[0])  (∈(0,1])
        (If 't' is missing or constant-step, we fallback to Δt / (T-1)).
    """
    def __init__(self, file_path: str, n_samples: int = None,
                 allowed_dts=(1,2,5,10,20), dt_weights=None,
                 pairs_per_traj: int = None,  # if None, use (T-1) per traj
                 seed: int = 42, dtype=torch.float32):
        import h5py
        rng = random.Random(seed)

        with h5py.File(file_path, 'r') as f:
            # HDF5 layout from your description:
            # a: (64,64,N), t: (T,1), u: (T,64,64,N)
            a = np.array(f['a'])            # (H,W,N)
            t = np.array(f['t'])            # (T,1)
            u = np.array(f['u'])            # (T,H,W,N)

        # Reorder to [N,T,H,W]
        H, W, N = a.shape
        T = u.shape[0]
        u = np.transpose(u, (3,0,1,2))      # [N,T,H,W]
        if n_samples is not None:
            N = min(N, n_samples)
            u = u[:N]

        self.u = torch.tensor(u, dtype=dtype)           # [N,T,H,W]
        self.N, self.T, self.H, self.W = self.u.shape

        # time grid
        self.t_phys = torch.tensor(t.squeeze(-1), dtype=dtype) if t is not None else None  # [T]
        if self.t_phys is not None and self.t_phys.numel() == self.T:
            t_min = float(self.t_phys[0])
            t_max = float(self.t_phys[-1])
            self.t_span = max(t_max - t_min, 1e-8)
        else:
            self.t_phys, self.t_span = None, None

        # coordinate grids X, Y from 'a' (if you already store them elsewhere, you can reuse)
        # normalize to [0,1] if you want; here keep as is
        X = torch.linspace(0, 1, self.W).repeat(self.H, 1)  # (H,W) fallback if needed
        Y = torch.linspace(0, 1, self.H).unsqueeze(1).repeat(1, self.W)
        # prefer using provided 'a' to get true coords if 'a' encodes them; else use the fallback above
        # If a actually stores something else, comment the next 2 lines:
        X = torch.tensor(a[:,:,0], dtype=dtype)  # (H,W)
        Y = torch.tensor(a[:,:,0], dtype=dtype)  # (H,W)

        # ensure shapes [1, H, W] for easy broadcast
        self.X = X.unsqueeze(0)  # [1,H,W]
        self.Y = Y.unsqueeze(0)  # [1,H,W]

        # Δt candidates
        all_dts = [int(d) for d in allowed_dts if 0 < d < self.T]
        if len(all_dts) == 0:
            raise ValueError(f"No valid allowed_dts under T={self.T}: got {allowed_dts}")
        self.allowed_dts = all_dts
        if dt_weights is None:
            dt_weights = [1.0] * len(self.allowed_dts)
        s = float(sum(dt_weights))
        self.dt_probs = [w/s for w in dt_weights]

        # Build an index list of (n, t, dt)
        # per trajectory we sample 'pairs_per_traj' (or default T-1 pairs)
        if pairs_per_traj is None:
            pairs_per_traj = self.T - 1
        indices = []
        for n in range(self.N):
            k = 0
            while k < pairs_per_traj:
                dt = rng.choices(self.allowed_dts, weights=self.dt_probs, k=1)[0]
                t0 = rng.randint(0, self.T - 1 - dt)
                indices.append((n, t0, dt))
                k += 1
        self.indices = indices  # length ≈ N * pairs_per_traj

    def __len__(self):
        return len(self.indices)

    def _dt_norm(self, t0: int, dt: int) -> float:
        # physical normalization preferred
        if self.t_phys is not None and self.t_span is not None:
            dphys = float(self.t_phys[t0 + dt] - self.t_phys[t0])
            return dphys / self.t_span
        # fallback: index-based
        return dt / (self.T - 1)

    def __getitem__(self, idx: int):
        n, t0, dt = self.indices[idx]
        u_seq = self.u[n]                     # [T,H,W]
        u_t   = u_seq[t0]                     # [H,W]
        u_td  = u_seq[t0 + dt]                # [H,W]

        # channels
        u_ch  = u_t.unsqueeze(0)              # [1,H,W]
        # constant Δt channel
        dt_norm = torch.full((1, self.H, self.W),
                             fill_value=self._dt_norm(t0, dt),
                             dtype=self.u.dtype)         # [1,H,W]
        x_in = torch.cat([u_ch, self.X, self.Y, dt_norm], dim=0)  # [4,H,W]
        y    = u_td.unsqueeze(0)                             # [1,H,W]
        return x_in, y
