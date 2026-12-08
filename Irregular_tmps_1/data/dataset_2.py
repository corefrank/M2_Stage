import torch
from torch.utils.data import Dataset
import h5py

class Dataset_NS(Dataset):
    def __init__(self, data_name: str, nu: float=None, window_size=1, n_samples: int=None, stride: int=1, dtype=torch.float32):
        """
        Dataset for time-dependent numerical simulations.

        Args:
            window_size: number of past time steps for input (a.k.a. memory length)
            n_samples: number of trajectories to use (after striding)
            stride: take 1 trajectory every `stride` trajectories
        """
        self.data_name, self.window_size, self.dtype = data_name, window_size, dtype

        # Retrieve the path where the data are located
        if data_name.lower() == 'burgers':
            data_path = f"data/raw_data/burgers/burgers_nu{nu}.hdf5"
        
        data_dict = self._load_and_transform(data_path)

        # Apply stride along the trajectory dimension (axis 0)
        tensor_all = data_dict['tensor'][::stride]   # every `stride`-th trajectory
        if n_samples is not None:
            tensor_all = tensor_all[:n_samples]      # optional truncation

        self.t_grid = data_dict['t-coordinate']
        self.tensor = tensor_all
        self.x_grid = data_dict['x-coordinate']

        self.N, self.T, self.Nx = self.tensor.shape
    
    def _load_and_transform(self, path):
        """Load data from an HDF5 file and convert arrays to the prescribed dtype. Returns a dictionary."""
        with h5py.File(path, 'r') as f:
            return {
                k: torch.from_numpy(f[k][:]).to(self.dtype)
                for k in f.keys()
            }
    
    def __len__(self):
        return self.N * (self.T - self.window_size)
        
    def __getitem__(self, idx):
        # Compute simulation and time indexes
        sim_idx = idx // (self.T - self.window_size)
        t_idx = idx % (self.T - self.window_size)

        input = self.tensor[sim_idx, t_idx: t_idx + self.window_size]
        target = self.tensor[sim_idx, t_idx + self.window_size]  # (Nx,)
        return input, target

    def inspect(self): 
        print(f"-------------------------------------------- {self.data_name} data --------------------------------------------")
        print(f"Number of trajectories: {self.N} | Number of mesh points: {self.Nx} | Number of time steps per trajectory: {self.T}")
        print(f"------------------------------------------------------------------------------------------------------")
