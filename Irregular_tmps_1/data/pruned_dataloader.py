import random
import torch
from torch.utils.data import Dataset, DataLoader, Subset

def compute_kept_indices_per_traj(
    T: int,
    train_traj_ids,
    prune_ratio: float,
    keep_first_last: bool = True,
    seed: int = 42,
):
    all_indices = list(range(T))
    fixed = [0, T - 1] if keep_first_last else []
    remaining = [i for i in all_indices if i not in fixed]
    num_to_prune = int(len(remaining) * prune_ratio)

    kept = {}
    for traj_id in train_traj_ids:
        sample_seed = seed + int(traj_id)
        random.seed(sample_seed)
        to_prune = set(random.sample(remaining, num_to_prune))
        kept_t = sorted([i for i in all_indices if i not in to_prune])
        kept[traj_id] = kept_t
    return kept



class PrunedTrainDataset(Dataset):
    def __init__(self, base_dataset, kept_indices_per_traj, window_size: int = 1):
        super().__init__()
        self.base = base_dataset         
        self.kept = kept_indices_per_traj 
        self.W = int(window_size)
        self.N, self.T, self.X = self.base.tensor.shape

        items = []
        for traj_id, kept_t in self.kept.items():
            K = len(kept_t)
            if K <= self.W: 
                continue
         
            items.extend((traj_id, i) for i in range(K - self.W))
        self._items = items

    def __len__(self):
        return len(self._items)

    def __getitem__(self, idx):
        traj_id, i = self._items[idx]
        kept_t = self.kept[traj_id]
        t_start = kept_t[i]
        t_end   = kept_t[i + self.W]   
        dt = float(t_end - t_start)   

        # Slice minimally from the base tensor (no trajectory copy)
        # u_seq: [W, X], u_next: [X]
        # NOTE: kept_t[i:i+W] are the ORIGINAL indices, not 0..K
        time_window = kept_t[i:i + self.W]
        u_seq  = self.base.tensor[traj_id, time_window, :]     
        u_next = self.base.tensor[traj_id, t_end, :]           # [X]

        # Build x = [W, X, 2] with channel0=u, channel1=Δt (broadcast)
        x = torch.empty((self.W, self.X, 2), dtype=u_seq.dtype)
        x[..., 0] = u_seq
        x[..., 1].fill_(dt)
        y = u_next
        return x, y


class TestWithDeltaT(Dataset):

    def __init__(self, test_subset, dt_value: float = 1.0):
        super().__init__()
        self.test_subset = test_subset
        self.dt_value = float(dt_value)

    def __len__(self):
        return len(self.test_subset)

    def __getitem__(self, idx):
        u_seq, u_next = self.test_subset[idx]   # [W, X], [X]
        W, X = u_seq.shape
        x = torch.empty((W, X, 2), dtype=u_seq.dtype)
        x[..., 0] = u_seq
        x[..., 1].fill_(self.dt_value)
        return x, u_next


from data.dataloader import Dataloader_NS

def create_pruned_loaders_matching_benchmark_streaming(
    dataset,
    prune_ratio=0.7,
    batch_size=128,
    test_train_split=0.2,
    keep_first_last=True,
    window_size=1,
    seed=42,
    num_workers=8,
):
    print("Splitting dataset (as in benchmark)...")
    loader = Dataloader_NS(
        dataset=dataset,
        batch_size=batch_size,
        test_train_split=test_train_split,
        shuffle=True,
        seed=seed,
    )

    # Recover TRAIN trajectory IDs from the flat Subset indices
    print("Extracting trajectory IDs from train subset indices...")
    trajs_per_item = (dataset.T - dataset.window_size)
    train_traj_ids = sorted(set([
        idx // trajs_per_item for idx in loader.train_dataset.indices
    ]))
    print(f" Selected {len(train_traj_ids)} training trajectories")

    # Compute kept indices per trajectory (no tensor slicing)
    kept = compute_kept_indices_per_traj(
        T=dataset.T,
        train_traj_ids=train_traj_ids,
        prune_ratio=prune_ratio,
        keep_first_last=keep_first_last,
        seed=seed,
    )

    # Build streaming train dataset
    train_stream = PrunedTrainDataset(
        base_dataset=dataset,
        kept_indices_per_traj=kept,
        window_size=window_size,
    )

    train_loader = DataLoader(
        train_stream,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    # Wrap the original test subset to inject Δt=1.0 on the fly
    test_stream = TestWithDeltaT(loader.test_dataset, dt_value=1.0)
    test_loader = DataLoader(
        test_stream,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    print(f" Train items: {len(train_stream)}   Test items: {len(test_stream)}")
    return train_loader, test_loader
