# pruned_dataloader_seq.py  (NO NORMALIZATION; train=pruned, test=full; split by sample)
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Optional, Dict
from data.dataset import Dataset_NS  # your existing Dataset_NS


def _make_kept_indices(T: int, prune_ratio: float, rng: np.random.Generator) -> np.ndarray:
    """
    Return sorted kept time indices (always keep first=0 and last=T-1).
    No normalization is applied anywhere in this file.
    """
    assert 0.0 <= prune_ratio < 1.0
    n_drop = int(round(prune_ratio * (T - 2)))
    middle = np.arange(1, T - 1)
    if n_drop <= 0:
        kept_mid = middle
    else:
        drop = rng.choice(middle, size=n_drop, replace=False)
        kept_mid = np.setdiff1d(middle, drop, assume_unique=False)
    kept = np.sort(np.concatenate([[0], kept_mid, [T - 1]]))
    return kept


def _build_chunks_from_kept(kept: np.ndarray, chunk_len: int) -> List[Tuple[int, int]]:
    """
    Given kept indices (ascending), build (start_pos_in_kept, L) for sequences of L consecutive kept steps.
    Need at least L+1 kept indices to form L 'input->next' pairs inside a chunk.
    """
    max_start = len(kept) - (chunk_len + 1)
    if max_start < 0:
        return []
    return [(p, chunk_len) for p in range(0, max_start + 1)]


class PrunedSequenceDataset(Dataset):
    """
    Emit contiguous time chunks of length L from given trajectories.
    - If prune_ratio is None or <=0: use FULL timeline (kept = [0..T-1]) and Δt is FORCED to 1.0 (to match your previous test setting).
    - Else: use pruned kept indices and Δt = raw gaps (out_times - in_times), NO normalization.

    Returns per item:
      x:  [L, S, C]   where C=1 (u) or C=2 (u, dt) with dt broadcast over space
      y:  [L, S]      next states for each step inside the chunk
      dt: [L]         raw Δt (train: gaps; test(full): all ones)
    """
    def __init__(
        self,
        dataset: Dataset_NS,
        prune_ratio: Optional[float],          # None/<=0 => FULL timeline
        chunk_len: int = 4,
        include_dt_channel: bool = True,
        seed: int = 42,
        sim_ids: Optional[List[int]] = None,   # which trajectories to include
        role: str = "train",                   # "train" or "test" (for clarity)
        dt_full_value: float = 1.0,            # Δt value used for FULL timeline (test)
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        assert chunk_len >= 1
        self.ds = dataset
        self.T = dataset.T
        self.S = dataset.Nx
        self.N = dataset.N
        self.dtype = dtype
        self.include_dt_channel = include_dt_channel
        self.chunk_len = chunk_len
        self.prune_ratio = None if prune_ratio is None else float(prune_ratio)
        self.role = role
        self.dt_full_value = float(dt_full_value)
        self.rng = np.random.default_rng(seed)

        # select trajectories
        self.ids: List[int] = list(range(self.N)) if sim_ids is None else list(sim_ids)

        # kept indices per trajectory id
        self.kept_map: Dict[int, np.ndarray] = {}
        # global chunk index: list of (sim_id, start_pos_in_kept)
        self.chunks: List[Tuple[int, int]] = []

        for sim_id in self.ids:
            if (self.prune_ratio is None) or (self.prune_ratio <= 0.0):
                kept = np.arange(self.T)  # FULL timeline
            else:
                kept = _make_kept_indices(self.T, self.prune_ratio, self.rng)

            self.kept_map[sim_id] = kept
            local_chunks = _build_chunks_from_kept(kept, self.chunk_len)
            self.chunks.extend([(sim_id, start) for (start, _L) in local_chunks])

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx: int):
        sim_id, start = self.chunks[idx]
        kept = self.kept_map[sim_id]               # ascending kept indices

        in_times  = kept[start : start + self.chunk_len]            # [L]
        out_times = kept[start + 1 : start + self.chunk_len + 1]    # [L]

        # Base field: [N, T, S]
        u_seq = self.ds.tensor[sim_id, in_times, :]                 # [L, S]
        y_seq = self.ds.tensor[sim_id, out_times, :]                # [L, S]

        # Δt sequence: NO normalization
        if (self.prune_ratio is None) or (self.prune_ratio <= 0.0):
            # FULL timeline → your previous test setting uses constant Δt = 1.0
            dt_seq = torch.full((self.chunk_len,), self.dt_full_value, dtype=torch.float32)
        else:
            # pruned timeline → raw integer gaps
            gaps = (out_times - in_times).astype(np.float32)        # e.g., 1,3,7,...
            dt_seq = torch.from_numpy(gaps)                         # [L]

        if self.include_dt_channel:
            dt_broad = dt_seq.view(self.chunk_len, 1).repeat(1, self.S)  # [L, S]
            x = torch.stack([u_seq, dt_broad], dim=-1)                   # [L, S, 2]
        else:
            x = u_seq.unsqueeze(-1)                                      # [L, S, 1]

        return x.to(self.dtype), y_seq.to(self.dtype), dt_seq.to(self.dtype)

    @staticmethod
    def collate_fn(batch):
        xs, ys, dts = zip(*batch)
        x = torch.stack(xs, dim=0)   # [B, L, S, C]
        y = torch.stack(ys, dim=0)   # [B, L, S]
        dt = torch.stack(dts, dim=0) # [B, L]
        return x, y, dt


def _split_by_sample_ids(N: int, test_frac: float, seed: int):
    g = np.random.default_rng(seed)
    idx = np.arange(N)
    g.shuffle(idx)
    n_test = int(round(test_frac * N))
    test_ids = idx[:n_test].tolist()
    train_ids = idx[n_test:].tolist()
    return train_ids, test_ids


def build_sequence_loaders_split_by_sample(
    dataset: Dataset_NS,
    prune_ratio_train: float,
    chunk_len_train: int = 4,
    chunk_len_test: Optional[int] = None,     # default to chunk_len_train if None
    include_dt_channel: bool = True,
    batch_size: int = 128,
    test_frac: float = 0.2,
    seed: int = 42,
    num_workers: int = 8,
    dtype: torch.dtype = torch.float32,
    dt_full_value: float = 1.0,               # ensure test uses Δt = 1.0 (full timeline)
):
    """
    Train on pruned chunks; Test on full timeline chunks (Δt=1.0).
    Split is by sample (trajectory) IDs to avoid leakage.
    """
    if chunk_len_test is None:
        chunk_len_test = chunk_len_train

    train_ids, test_ids = _split_by_sample_ids(dataset.N, test_frac, seed)

    train_ds = PrunedSequenceDataset(
        dataset=dataset,
        prune_ratio=prune_ratio_train,                # pruned
        chunk_len=chunk_len_train,
        include_dt_channel=include_dt_channel,
        seed=seed,
        sim_ids=train_ids,
        role="train",
        dt_full_value=dt_full_value,                  # unused in train, but kept for API symmetry
        dtype=dtype,
    )
    test_ds = PrunedSequenceDataset(
        dataset=dataset,
        prune_ratio=0.0,                              # FULL timeline
        chunk_len=chunk_len_test,
        include_dt_channel=include_dt_channel,
        seed=seed + 1,
        sim_ids=test_ids,
        role="test",
        dt_full_value=dt_full_value,                  # Δt constant = 1.0
        dtype=dtype,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        collate_fn=PrunedSequenceDataset.collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        collate_fn=PrunedSequenceDataset.collate_fn,
    )
    return train_loader, test_loader


# Backward-compatible wrapper
def build_sequence_loaders(
    dataset: Dataset_NS,
    prune_ratio: float,
    chunk_len: int = 4,
    include_dt_channel: bool = True,
    batch_size: int = 128,
    test_train_split: float = 0.2,
    shuffle: bool = True,           # kept for compatibility; not used because we split by sample
    seed: int = 42,
    num_workers: int = 8,
    dtype: torch.dtype = torch.float32,
    dt_full_value: float = 1.0,
):
    """
    Train on pruned chunks with prune_ratio; Test on FULL timeline (Δt=1.0).
    Split by sample IDs to avoid leakage.
    """
    return build_sequence_loaders_split_by_sample(
        dataset=dataset,
        prune_ratio_train=prune_ratio,
        chunk_len_train=chunk_len,
        chunk_len_test=chunk_len,           # or set to 1 if你要严格对齐旧口径的“单步测试”
        include_dt_channel=include_dt_channel,
        batch_size=batch_size,
        test_frac=test_train_split,
        seed=seed,
        num_workers=num_workers,
        dtype=dtype,
        dt_full_value=dt_full_value,
    )
