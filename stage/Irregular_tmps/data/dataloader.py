import torch
from torch.utils.data import DataLoader, random_split
from data.dataset import Dataset_NS 

class Dataloader_NS:
    """
    Module to load train and test loaders. 
    """
    def __init__(
        self,
        dataset,
        batch_size: int =128, #default 32
        test_train_split: float = 0.2,
        shuffle: bool = True,
        num_workers: int = 8, #default 4
        dtype: torch.dtype = torch.float32,
        seed: int=42
    ):
        self.batch_size  = batch_size
        self.num_workers = num_workers

        # Determine split sizes
        total_size = len(dataset)
        test_size  = int(test_train_split * total_size)
        train_size = total_size - test_size


        # Optionally shuffle before split

        generator = torch.Generator().manual_seed(seed) if shuffle else None # If the generator is None there is no shuffle.
        self.train_dataset, self.test_dataset = random_split(
                dataset,
                [train_size, test_size],
                generator=generator
            )

        # Create DataLoaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )