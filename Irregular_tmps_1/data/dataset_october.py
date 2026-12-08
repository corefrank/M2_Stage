import torch
from torch.utils.data import Dataset
import h5py, numpy as np
import random

class Dataset_NS2D_FNO_DeltaTWindow_cepoch(Dataset):
    """
    Train/Val/Test dataset for 2D NS vorticity with flexible time sampling.

    Returns:
      hist_xy:  [W, 3, H, W]   (per-frame channels: [u, X, Y])
      dt:       [1]            (scalar Δt)
      target:   [1, H, W]      (u_{t+Δt})
      t_hist:   [W]            (history time indices for each frame)

    New features:
      - fixed_dt:   if not None, always use this Δt (e.g., fixed_dt=1 for validation)
      - sampling:   'random' or 'sequential'
          * random:   t ~ Uniform([t_min, t_max])
          * sequential: t is deterministically mapped from (traj_idx, local_pair_id)
      - fix_initial: if True and sampling='sequential', t starts from fixed_t (optional)
      - fixed_t:   int or None. 起点（配合 fix_initial）
      - pad_left:  if True and fixed_t < (W-1), left-pad history window to keep W frames
      - epoch_change / pre_dt_weights / post_dt_weights: same as before (for train)
    """
    def __init__(self, file_path: str, n_samples: int=None, window_size:int=4,
                 allowed_dts=(1,2,5,10,20), dt_weights=None,
                 pairs_per_traj:int=32, dtype=torch.float32,
                 epoch_change:int=None, pre_dt_weights=None, post_dt_weights=None,
                 fixed_dt:int=None, sampling:str='random',
                 fix_initial:bool=False, fixed_t:int=None, pad_left:bool=False):
        super().__init__()
        self.file_path, self.dtype = file_path, dtype
        self.window_size = window_size
        self.allowed_dts = list(allowed_dts)

        # ---------- Δt weights (train curriculum) ----------
        if post_dt_weights is None:
            post_dt_weights = dt_weights
        if pre_dt_weights is None:
            pre_dt_weights = [1.0 if d == 1 else 0.0 for d in self.allowed_dts]

        self.pre_dt_weights  = pre_dt_weights
        self.post_dt_weights = post_dt_weights
        self.epoch_change    = epoch_change
        self.dt_probs = None
        self._set_probs_from_weights(self.pre_dt_weights)

        # ---------- load data ----------
        with h5py.File(file_path, 'r') as f:
            u = np.array(f['u'])  # [T, H, W, N]
        u = np.transpose(u, (3,0,1,2))  # [N, T, H, W]
        if n_samples is not None:
            u = u[:n_samples]
        self.u = torch.from_numpy(u).to(self.dtype)
        self.N, self.T, self.H, self.W = self.u.shape

        # coords
        x = torch.linspace(0., 1., self.W, dtype=self.dtype)
        y = torch.linspace(0., 1., self.H, dtype=self.dtype)
        X, Y = torch.meshgrid(y, x, indexing='ij')
        self.X = X  # [H,W]
        self.Y = Y  # [H,W]

        # epoch size control
        self.pairs_per_traj = pairs_per_traj

        # ---------- eval/sampling controls ----------
        self.fixed_dt   = fixed_dt
        self.sampling   = sampling
        self.fix_initial = fix_initial
        self.fixed_t    = fixed_t
        self.pad_left   = pad_left

        assert self.sampling in ('random', 'sequential'), "sampling must be 'random' or 'sequential'"

    # ---------- utils ----------
    def _normalize(self, weights):
        if weights is None:
            return None
        w = torch.tensor(weights, dtype=torch.float32)
        s = w.sum()
        if s <= 0:
            w = torch.ones_like(w) / len(w)
        else:
            w = w / s
        return w

    def _set_probs_from_weights(self, weights):
        probs = self._normalize(weights)
        self.dt_probs = probs

    # call at epoch start (1-based)
    def on_epoch_start(self, epoch: int):
        if self.epoch_change is None:
            return
        if epoch < self.epoch_change:
            self._set_probs_from_weights(self.pre_dt_weights)
        else:
            self._set_probs_from_weights(self.post_dt_weights)

    def __len__(self):
        return self.N * self.pairs_per_traj

    def _sample_dt(self):
        if self.fixed_dt is not None:
            return int(self.fixed_dt)
        if self.dt_probs is None:
            return random.choice(self.allowed_dts)
        idx = torch.multinomial(self.dt_probs, 1).item()
        return self.allowed_dts[idx]

    def _valid_t_bounds(self, dt: int):
        """Return (t_min, t_max) inclusive without padding."""
        t_min = self.window_size - 1
        t_max = self.T - 1 - dt
        return t_min, t_max

    def _map_pair_to_t_sequential(self, traj_idx: int, local_pair_id: int, dt: int):
        """
        Deterministic t mapping for sequential mode.
        If fix_initial=True and fixed_t is set, use it as start (with optional padding).
        Otherwise, sweep the full valid range [t_min, t_max].
        """
        t_min, t_max = self._valid_t_bounds(dt)

        if self.fix_initial and self.fixed_t is not None:
            start = int(self.fixed_t)
            if not self.pad_left:
                start = max(start, t_min)
            t_span = max(1, (t_max - start + 1))
            t = start + (local_pair_id % t_span)
        else:
            total = max(1, (t_max - t_min + 1))
            t = t_min + (local_pair_id % total)

        return int(t)

    def _get_history_with_padding(self, traj_idx: int, t: int):
        """
        Build history window [t-W+1, ..., t] and its time index array.
        If pad_left=True and t - (W-1) < 0, pad with the earliest frame.
        """
        W = self.window_size
        t0 = t - (W - 1)

        if t0 >= 0 or not self.pad_left:
            # use [max(t0,0) .. t], then pad if needed
            start = max(t0, 0)
            hist = self.u[traj_idx, start:t+1]  # [L,H,W]
            idxs = torch.arange(start, t+1, dtype=self.dtype)
            if hist.shape[0] < W:
                pad_len = W - hist.shape[0]
                pad_block = hist[:1].repeat(pad_len, 1, 1)
                hist = torch.cat([pad_block, hist], dim=0)
                pad_times = idxs[:1].repeat(pad_len)
                idxs = torch.cat([pad_times, idxs], dim=0)
        else:
            # need left padding entirely
            L = t + 1  # frames [0..t]
            hist = self.u[traj_idx, 0:t+1]
            idxs = torch.arange(0, t+1, dtype=self.dtype)
            pad_len = W - L
            pad_block = hist[:1].repeat(pad_len, 1, 1)
            hist = torch.cat([pad_block, hist], dim=0)
            pad_times = idxs[:1].repeat(pad_len)
            idxs = torch.cat([pad_times, idxs], dim=0)

        # safety: ensure length W
        if hist.shape[0] != W:
            # should not happen, but keep safe
            if hist.shape[0] > W:
                hist = hist[-W:]
                idxs = idxs[-W:]
            else:
                pad_len = W - hist.shape[0]
                pad_block = hist[:1].repeat(pad_len, 1, 1)
                hist = torch.cat([pad_block, hist], dim=0)
                pad_times = idxs[:1].repeat(pad_len)
                idxs = torch.cat([pad_times, idxs], dim=0)

        return hist, idxs  # [W,H,W], [W]

    def __getitem__(self, idx):
        traj_idx = idx // self.pairs_per_traj
        local_pair_id = idx % self.pairs_per_traj

        dt = self._sample_dt()
        t_min, t_max = self._valid_t_bounds(dt)

        # choose t
        if self.sampling == 'random':
            t = random.randint(t_min, t_max)
        else:  # sequential
            t = self._map_pair_to_t_sequential(traj_idx, local_pair_id, dt)

        # history (with optional left padding) + time index
        hist, t_hist = self._get_history_with_padding(traj_idx, t)  # [W,H,W], [W]

        # build [W,3,H,W]
        Xw = self.X.unsqueeze(0).expand(hist.shape)
        Yw = self.Y.unsqueeze(0).expand(hist.shape)
        hist_xy = torch.stack([hist, Xw, Yw], dim=1)  # [W,3,H,W]

        target = self.u[traj_idx, t + dt].unsqueeze(0)  # [1,H,W]
        dt_tensor = torch.tensor([dt], dtype=self.dtype)
        t_hist_tensor = t_hist.to(self.dtype)           # [W]

        return hist_xy, dt_tensor, target, t_hist_tensor
