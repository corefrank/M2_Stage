import torch
from torch.utils.data import Dataset, Subset
import h5py

class Dataset_NS(Dataset):
    def __init__(self, data_name: str, nu: float=None, window_size=1, n_samples: int=None, dtype=torch.float32):
        """
        Dataset for time-dependent numerical simulations:

        Important args:
            window_size: number of past time steps for input (a.k.a. memeory length)
        """
        self.data_name, self.window_size, self.dtype = data_name, window_size, dtype

        # Retrieve the path where the data are located
        if data_name.lower() == 'burgers':
            data_path = f"data/raw_data/burgers/burgers_nu{nu}.hdf5"
        
        data_dict = self._load_and_transform(data_path)
        self.t_grid, self.tensor, self.x_grid = data_dict['t-coordinate'], data_dict['tensor'][:n_samples], data_dict['x-coordinate']

        self.N, self.T, self.Nx = self.tensor.shape

        
    
    def _load_and_transform(self, path):
        """
        Load data from an HDF5 file and convert arrays to the prescribed dtype. Returns a dictionary.
        """
        with h5py.File(path, 'r') as f:
            return {
                k: torch.from_numpy(f[k][:]).to(self.dtype)
                for k in f.keys()
            }
    
    def __len__(self):
        return self.N * (self.T - self.window_size)
        
    def __getitem__(self, idx):
        """
        Return a tuple (input[idx], target[idx])
        """      
        # Compute simulation and time indexes
        sim_idx = idx // (self.T - self.window_size)
        t_idx = idx % (self.T - self.window_size)
        input = self.tensor[sim_idx, t_idx: t_idx + self.window_size]

        # target: next time step, shape (Nx,)
        target = self.tensor[sim_idx, t_idx + self.window_size]
        return input, target

    def inspect(self): 
        """
        Print the content of the data with the relative shapes.
        """
        print(f"-------------------------------------------- {self.data_name} data --------------------------------------------")
        print(f"Number of trajectories: {self.N} | Number of mesh points: {self.Nx} | Number of time steps per trajectory: {self.T}")
        print(f"------------------------------------------------------------------------------------------------------")




import torch
from torch.utils.data import Dataset, Subset
import h5py

class Dataset_NS_new_burger(Dataset):
    def __init__(self, data_name: str,  window_size=1, n_samples: int=None, dtype=torch.float32):
        """
        Dataset for time-dependent numerical simulations:

        Important args:
            window_size: number of past time steps for input (a.k.a. memeory length)
        """
        self.data_name, self.window_size, self.dtype = data_name, window_size, dtype

        # Retrieve the path where the data are located
        if data_name.lower() == 'burgers':
           # data_path = f"data/raw_data/train/Burgers_256.h5"
            data_path = f"data/raw_data/train/Burgers_4096.h5"
        
        self._load_and_transform(data_path)
        if n_samples is not None:
            n = min(int(n_samples), self.tensor.shape[0])
            self.tensor = self.tensor[:n]
        
        self.N, self.T, self.X = self.tensor.shape

        
    
    def _load_and_transform(self, path):
        """
        Load data from an HDF5 file and convert arrays to the prescribed dtype. Returns a dictionary.
        """
        with h5py.File(path, "r") as f:
            self.tensor   = torch.from_numpy(f["train/u"][:]).to(self.dtype)   # [N,T,X] = [4096,250,100]
            self.t_coords = torch.from_numpy(f["train/t"][:]).to(self.dtype)   # [T]
            self.x_coords = torch.from_numpy(f["train/x"][:]).to(self.dtype)   # [X]

        assert self.tensor.dim() == 3, f"tensor must be [N,T,X], got {self.tensor.shape}"
        assert self.t_coords.dim() == 1, f"t must be [T], got {self.t_coords.shape}"
        assert self.x_coords.dim() == 1, f"x must be [X], got {self.x_coords.shape}"
        assert self.tensor.shape[1] == self.t_coords.shape[0], "T mismatch between u and t"
        assert self.tensor.shape[2] == self.x_coords.shape[0], "X mismatch between u and x"


    def __len__(self):
        return self.N * (self.T - self.window_size)
        
    def __getitem__(self, idx):
        """
        Return a tuple (input[idx], target[idx])
        """      
        # Compute simulation and time indexes
        sim_idx = idx // (self.T - self.window_size)
        t_idx = idx % (self.T - self.window_size)
        input = self.tensor[sim_idx, t_idx: t_idx + self.window_size]

        # target: next time step, shape (Nx,)
        target = self.tensor[sim_idx, t_idx + self.window_size]
        return input, target

    def inspect(self): 
        """
        Print the content of the data with the relative shapes.
        """
        print(f"-------------------------------------------- {self.data_name} data --------------------------------------------")
        print(f"Number of trajectories: {self.N} | Number of mesh points: {self.X} | Number of time steps per trajectory: {self.T}")
        print("t[0:3]:", self.t_coords[:3].tolist(), " ... t[-3:]:", self.t_coords[-3:].tolist())
        print("x[0:3]:", self.x_coords[:3].tolist(), " ... x[-3:]:", self.x_coords[-3:].tolist())
        print(f"------------------------------------------------------------------------------------------------------")

import torch
from torch.utils.data import Dataset, Subset
import h5py

class Dataset_NS_new_burger_val(Dataset):
    def __init__(self, data_name: str,  window_size=1, n_samples: int=None, dtype=torch.float32):
        """
        Dataset for time-dependent numerical simulations:

        Important args:
            window_size: number of past time steps for input (a.k.a. memeory length)
        """
        self.data_name, self.window_size, self.dtype = data_name, window_size, dtype

        # Retrieve the path where the data are located
        if data_name.lower() == 'burgers':
            data_path = f"data/raw_data/train/Burgers_256.h5"
           
        
        self._load_and_transform(data_path)
        if n_samples is not None:
            n = min(int(n_samples), self.tensor.shape[0])
            self.tensor = self.tensor[:n]
        
        self.N, self.T, self.X = self.tensor.shape

        
    
    def _load_and_transform(self, path):
        """
        Load data from an HDF5 file and convert arrays to the prescribed dtype. Returns a dictionary.
        """
        with h5py.File(path, "r") as f:
            self.tensor   = torch.from_numpy(f["valid/u"][:]).to(self.dtype)   # [N,T,X] = [4096,250,100]
            self.t_coords = torch.from_numpy(f["valid/t"][:]).to(self.dtype)   # [T]
            self.x_coords = torch.from_numpy(f["valid/x"][:]).to(self.dtype)   # [X]

        assert self.tensor.dim() == 3, f"tensor must be [N,T,X], got {self.tensor.shape}"
        assert self.t_coords.dim() == 1, f"t must be [T], got {self.t_coords.shape}"
        assert self.x_coords.dim() == 1, f"x must be [X], got {self.x_coords.shape}"
        assert self.tensor.shape[1] == self.t_coords.shape[0], "T mismatch between u and t"
        assert self.tensor.shape[2] == self.x_coords.shape[0], "X mismatch between u and x"


    def __len__(self):
        return self.N * (self.T - self.window_size)
        
    def __getitem__(self, idx):
        """
        Return a tuple (input[idx], target[idx])
        """      
        # Compute simulation and time indexes
        sim_idx = idx // (self.T - self.window_size)
        t_idx = idx % (self.T - self.window_size)
        input = self.tensor[sim_idx, t_idx: t_idx + self.window_size]

        # target: next time step, shape (Nx,)
        target = self.tensor[sim_idx, t_idx + self.window_size]
        return input, target

    def inspect(self): 
        """
        Print the content of the data with the relative shapes.
        """
        print(f"-------------------------------------------- {self.data_name} data --------------------------------------------")
        print(f"Number of trajectories: {self.N} | Number of mesh points: {self.X} | Number of time steps per trajectory: {self.T}")
        print("t[0:3]:", self.t_coords[:3].tolist(), " ... t[-3:]:", self.t_coords[-3:].tolist())
        print("x[0:3]:", self.x_coords[:3].tolist(), " ... x[-3:]:", self.x_coords[-3:].tolist())
        print(f"------------------------------------------------------------------------------------------------------")



class Dataset_NS2D_FNO(Dataset):
    def __init__(self, file_path: str, n_samples: int=None, dtype=torch.float32, use_mat=True):
 
        self.file_path, self.dtype = file_path, dtype

        with h5py.File(file_path, 'r') as f:
            u = np.array(f['u'])      

        u = np.transpose(u, (3, 0, 1, 2))
        if n_samples is not None:
            u = u[:n_samples]

        self.u = torch.from_numpy(u).to(self.dtype)  
        self.N, self.T, self.H, self.W = self.u.shape


        x = torch.linspace(0., 1., self.W, dtype=self.dtype)
        y = torch.linspace(0., 1., self.H, dtype=self.dtype)
        X, Y = torch.meshgrid(y, x, indexing='ij')  
    
        self.X = X.unsqueeze(0)  
        self.Y = Y.unsqueeze(0)  

    def __len__(self):
        # 每个样本可形成 (T-1) 个 (t -> t+1) 训练对
        return self.N * (self.T - 1)

    def __getitem__(self, idx):
        sim_idx = idx // (self.T - 1)  
        t_idx  = idx %  (self.T - 1)   

        u_t   = self.u[sim_idx, t_idx]     
        u_tp1 = self.u[sim_idx, t_idx + 1]   
    
        x_in = torch.stack([u_t, self.X.squeeze(0), self.Y.squeeze(0)], dim=0)
        y_out = u_tp1.unsqueeze(0)

        return x_in, y_out

    def inspect(self):
        print(f"N={self.N}, T={self.T}, H={self.H}, W={self.W}, in=[3,H,W], out=[1,H,W]")


# --- ADD to data/dataset.py ---
import torch
from torch.utils.data import Dataset
import h5py, numpy as np
import random

class Dataset_NS2D_FNO_DeltaTWindow(Dataset):
    """
    Returns a short history window [u_{t-k+1},...,u_t] and a scalar Δt,
    target is u_{t+Δt}. We use pairs_per_traj sampling to control epoch size.
    """
    def __init__(self, file_path: str, n_samples: int=None, window_size:int=4,
                 allowed_dts=(1,2,5,10,20), dt_weights=None,
                 pairs_per_traj:int=32, dtype=torch.float32):
        super().__init__()
        self.file_path, self.dtype = file_path, dtype
        self.window_size = window_size
        self.allowed_dts = list(allowed_dts)
        self.dt_probs = None if dt_weights is None else torch.tensor(dt_weights, dtype=torch.float32)
        if self.dt_probs is not None:
            self.dt_probs = self.dt_probs / self.dt_probs.sum()

        with h5py.File(file_path, 'r') as f:
            u = np.array(f['u'])  # [T, H, W, N]
        u = np.transpose(u, (3,0,1,2))  # [N, T, H, W]
        if n_samples is not None:
            u = u[:n_samples]
        self.u = torch.from_numpy(u).to(self.dtype)  # [N,T,H,W]
        self.N, self.T, self.H, self.W = self.u.shape

        # coords
        x = torch.linspace(0., 1., self.W, dtype=self.dtype)
        y = torch.linspace(0., 1., self.H, dtype=self.dtype)
        X, Y = torch.meshgrid(y, x, indexing='ij')
        self.X = X; self.Y = Y

        # For controlled epoch length
        self.pairs_per_traj = pairs_per_traj
        self._epoch_indices = None  # built on each __len__ call if needed

    def __len__(self):
        # number of (traj, pair) samples per epoch
        return self.N * self.pairs_per_traj

    def _sample_dt(self):
        if self.dt_probs is None:
            return random.choice(self.allowed_dts)
        idx = torch.multinomial(self.dt_probs, 1).item()
        return self.allowed_dts[idx]

    def __getitem__(self, idx):
        traj_idx = idx // self.pairs_per_traj
        # pick a valid end index t such that we have window and t+Δt in range
        dt = self._sample_dt()
        t_max = self.T - 1 - dt
        t = random.randint(self.window_size-1, t_max)  # inclusive
        t0 = t - (self.window_size - 1)

        hist = self.u[traj_idx, t0:t+1]                      # [W, H, W]
        # build [W, 3, H, W]: [u, X, Y] per frame
        X = self.X; Y = self.Y
        hist_xy = torch.stack([hist, X.expand_as(hist), Y.expand_as(hist)], dim=1)  # [W,3,H,W]

        target = self.u[traj_idx, t + dt].unsqueeze(0)       # [1, H, W]
        dt_tensor = torch.tensor([dt], dtype=self.dtype)     # [1]

        return hist_xy, dt_tensor, target





import torch
from torch.utils.data import Dataset
import h5py, numpy as np
import random

class Dataset_NS2D_FNO_DeltaTWindow_cepoch(Dataset):
    """
    Returns a short history window [u_{t-k+1},...,u_t] and a scalar Δt,
    target is u_{t+Δt}. We use pairs_per_traj sampling to control epoch size.

    New:
      - epoch_change: before this epoch, sample ONLY Δt=1; from this epoch on,
        use post_dt_weights (default to dt_weights).
      - pre_dt_weights: weights used before epoch_change (defaults to all mass on Δt=1)
      - post_dt_weights: weights used from epoch_change onward (defaults to dt_weights)
      - Call self.on_epoch_start(epoch) each epoch to update Δt sampling.
    """
    def __init__(self, file_path: str, n_samples: int=None, window_size:int=4,
                 allowed_dts=(1,2,5,10,20), dt_weights=None,
                 pairs_per_traj:int=32, dtype=torch.float32,
                 epoch_change:int=None, pre_dt_weights=None, post_dt_weights=None):
        super().__init__()
        self.file_path, self.dtype = file_path, dtype
        self.window_size = window_size
        self.allowed_dts = list(allowed_dts)

        # --- weights config ---
        # legacy arg dt_weights maps to "post" regime by default
        if post_dt_weights is None:
            post_dt_weights = dt_weights

        # default "pre" regime = all mass on Δt=1
        if pre_dt_weights is None:
            pre_dt_weights = [1.0 if d == 1 else 0.0 for d in self.allowed_dts]

        # store raw lists; we'll normalize to probs when epoch starts
        self.pre_dt_weights  = pre_dt_weights
        self.post_dt_weights = post_dt_weights
        self.epoch_change    = epoch_change

        # current probs (initialized to pre-regime by default)
        self.dt_probs = None
        self._set_probs_from_weights(self.pre_dt_weights)

        # --- load data ---
        with h5py.File(file_path, 'r') as f:
            u = np.array(f['u'])  # [T, H, W, N]
        u = np.transpose(u, (3,0,1,2))  # [N, T, H, W]
        if n_samples is not None:
            u = u[:n_samples]
        self.u = torch.from_numpy(u).to(self.dtype)  # [N,T,H,W]
        self.N, self.T, self.H, self.W = self.u.shape

        # coords
        x = torch.linspace(0., 1., self.W, dtype=self.dtype)
        y = torch.linspace(0., 1., self.H, dtype=self.dtype)
        X, Y = torch.meshgrid(y, x, indexing='ij')
        self.X = X  # [H,W]
        self.Y = Y  # [H,W]

        # epoch size control
        self.pairs_per_traj = pairs_per_traj

    # ---------- utils ----------
    def _normalize(self, weights):
        if weights is None:
            return None
        w = torch.tensor(weights, dtype=torch.float32)
        s = w.sum()
        if s <= 0:
            # fallback to uniform if invalid
            w = torch.ones_like(w) / len(w)
        else:
            w = w / s
        return w

    def _set_probs_from_weights(self, weights):
        probs = self._normalize(weights)
        self.dt_probs = probs  # torch.tensor or None

    # Call this at the beginning of each epoch (epoch is 1-based)
    def on_epoch_start(self, epoch: int):
        if self.epoch_change is None:
            # Static regime; if dt_weights provided at init, it was set in __init__
            return
        if epoch < self.epoch_change:
            self._set_probs_from_weights(self.pre_dt_weights)
        else:
            self._set_probs_from_weights(self.post_dt_weights)

    def __len__(self):
        # number of (traj, pair) samples per epoch
        return self.N * self.pairs_per_traj

    def _sample_dt(self):
        if self.dt_probs is None:
            # uniform over allowed_dts
            return random.choice(self.allowed_dts)
        # multinomial over probs
        idx = torch.multinomial(self.dt_probs, 1).item()
        return self.allowed_dts[idx]

    def __getitem__(self, idx):
        traj_idx = idx // self.pairs_per_traj

        # sample dt and a valid time index
        dt = self._sample_dt()
        t_max = self.T - 1 - dt
        t = random.randint(self.window_size - 1, t_max)  # inclusive
        t0 = t - (self.window_size - 1)

        # history [W,H,W]
        hist = self.u[traj_idx, t0:t+1]  # [W, H, W]

        # build [W, 3, H, W]: [u, X, Y] per frame
        # expand coords to [W,H,W] explicitly for safety
        Xw = self.X.unsqueeze(0).expand(hist.shape)  # [W,H,W]
        Yw = self.Y.unsqueeze(0).expand(hist.shape)  # [W,H,W]
        hist_xy = torch.stack([hist, Xw, Yw], dim=1)  # [W,3,H,W]

        target = self.u[traj_idx, t + dt].unsqueeze(0)  # [1, H, W]
        dt_tensor = torch.tensor([dt], dtype=self.dtype)  # [1]

        return hist_xy, dt_tensor, target
