import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

def sinusoidal_pe(length: int, dim: int, device=None, dtype=None) -> torch.Tensor:

    device = device or torch.device("cpu")
    dtype = dtype or torch.float32
    position = torch.arange(0, length, dtype=dtype, device=device).unsqueeze(1)  
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=dtype, device=device) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, dtype=dtype, device=device)
    pe[:, 0::2] = torch.sin(position * div_term) # [length, dim/2]
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe  


class Transformer1D(nn.Module):
 
    def __init__(self,
                 input_dim: int,
                 model_dim: int = 64,
                 num_heads: int = 4,
                 num_layers: int = 4,
                 dropout: float = 0.1,
                 max_len_cache: int = 1024):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, model_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=4*model_dim,
            dropout=dropout,
            batch_first=True,   
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(model_dim, 1)

        self.register_buffer("_pos_cache", torch.empty(0, 0), persistent=False)
        self._pos_cache_len = 0
        self._pos_cache_dim = 0
        self._max_len_cache = max_len_cache 
        self._ensure_pos_cache(length=1, dim=model_dim, device=None, dtype=None)
    def _ensure_pos_cache(self, length: int, dim: int, device, dtype):
        need_new = (
            self._pos_cache_len < length
            or self._pos_cache_dim != dim
            or (device is not None and self._pos_cache.device != device)
            or (dtype  is not None and self._pos_cache.dtype  != dtype)
        )
        if need_new:
            L = max(length, self._max_len_cache)
            pe = sinusoidal_pe(L, dim, device=device, dtype=dtype)  
            self._pos_cache = pe
            self._pos_cache_len = L
            self._pos_cache_dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        B, N, C = x.shape # x is the input tensor , N here is the sequence length
        device, dtype = x.device, x.dtype

        self._ensure_pos_cache(length=N, dim=self.input_proj.out_features, device=device, dtype=dtype)
        pos = self._pos_cache[:N, :]  # [N, D]
        pos = pos.unsqueeze(0)        # [1, N, D]

        h = self.input_proj(x) + pos  # [B, N, D] + [1,N,D] 自动广播到[B, N, D]
        h = self.encoder(h)    
        out = self.output_proj(h).squeeze(-1)  # [B, N]
        return out


class Transformer1D_Wrapper(nn.Module):
    def __init__(self,
                 window_size: int,
                 input_dim: int = 2,           # [u, Δt]
                 model_dim: int = 64,
                 num_heads: int = 4,
                 num_layers: int = 4,
                 dropout: float = 0.1,
                 fuse_window: str = "last",    # "last" or "mean"
                 max_len: int = 100,           # when X > max_len downsamples
                 max_len_cache: int = 1024   #  Position embedding cache 
                 ):
        super().__init__()
        assert fuse_window in ("last", "mean"), "fuse_window must be 'last' or 'mean'"
        self.window_size = window_size
        self.fuse_window = fuse_window
        self.max_len = max_len

        self.backbone = Transformer1D(
            input_dim=input_dim,
            model_dim=model_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            max_len_cache=max_len_cache)

    def _fuse_time_window(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, W, X, 2] -> [B, X, 2]
        """
        if self.window_size == 1 or self.fuse_window == "last":
            return x[:, -1]          
        else:  # "mean"
            return x.mean(dim=1)  

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, W, X, 2]
        return: [B, X]
        """
        B, W, X, C = x.shape
        x_ = self._fuse_time_window(x)  

        if X > self.max_len:
            idx = torch.linspace(0, X - 1, self.max_len, device=x.device).round().long()
            x_down = x_.index_select(dim=1, index=idx)      
            y_down = self.backbone(x_down)                 
            y = F.interpolate(y_down.unsqueeze(1), size=X, mode="linear", align_corners=False).squeeze(1)  # [B, X]
            return y
        else:
            return self.backbone(x_)  # [B, X]
