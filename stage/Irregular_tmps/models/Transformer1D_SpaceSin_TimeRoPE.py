import math
import torch
import torch.nn as nn
from typing import Optional, Tuple


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x_even = x[..., ::2]
    x_odd  = x[..., 1::2]
    x_rot  = torch.stack((-x_odd, x_even), dim=-1)  # [ [-x1, x0], [-x3, x2], ...]
    return x_rot.flatten(-2)  # 从倒数第二维开始直到最后一维，全部摊平成一个维度


class TimeRoPE_MHA(nn.Module):

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
        dt_scale: float = 200.0,      # normalize Δt by this 
        time_mode: str = "k_only",    # "k_only" or "q_pos_k_neg"
        learnable_alpha: float = 0.1  # initial scale for Δt angle
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads
        assert self.head_dim % 2 == 0, "head_dim must be even for RoPE pairing"

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.o_proj = nn.Linear(embed_dim, embed_dim)

        self.attn_dropout = nn.Dropout(dropout)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        #10000** （-2i/d）
        inv_freq = rope_base ** (-torch.arange(0, self.head_dim, 2).float() / self.head_dim)  # [d/2]
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.dt_scale = float(dt_scale)
        self.alpha = nn.Parameter(torch.tensor(float(learnable_alpha)))  # learnable Magnification放大 factor

        assert time_mode in ("k_only", "q_pos_k_neg")
        self.time_mode = time_mode

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [B, N, D] -> [B, H, N, d]
        B, N, D = x.shape
        return x.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [B, H, N, d] -> [B, N, D]
        B, H, N, d = x.shape
        return x.permute(0, 2, 1, 3).contiguous().view(B, N, H * d)

    def _time_angles(self, dt: torch.Tensor, dtype, device) -> Tuple[torch.Tensor, torch.Tensor]:
        dt_norm = (dt.to(dtype) / self.dt_scale) * self.alpha  
        theta = dt_norm.view(-1, 1, 1, 1) * self.inv_freq.view(1, 1, 1, -1)  # [B,1,1,d/2]
        cos = torch.cos(theta).repeat_interleave(2, dim=-1)  # [B,1,1,d]
        sin = torch.sin(theta).repeat_interleave(2, dim=-1)  
        return cos, sin

    def forward(self, x: torch.Tensor, dt: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x  : [B, N, D]
        dt : [B]  (global Δt per sample, same across tokens)
        """
        B, N, D = x.shape
        q = self._split_heads(self.q_proj(x))  # [B,H,N,d]
        k = self._split_heads(self.k_proj(x))  
        v = self._split_heads(self.v_proj(x))  

        # Build time-rotation
        cos_t, sin_t = self._time_angles(dt, dtype=x.dtype, device=x.device)  # [B,1,1,d]

        # Inject Δt into attention via RoPE on Q/K (avoid same-direction rotation)
        if self.time_mode == "k_only":
            k = (k * cos_t) + (rotate_half(k) * sin_t)            
        else:  # "q_pos_k_neg"
            q = (q * cos_t) + (rotate_half(q) * sin_t)             # +θ
            k = (k * cos_t) - (rotate_half(k) * sin_t)             # -θ

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale   # [B,H,N,N]
        if attn_mask is not None:
            attn = attn.masked_fill(attn_mask == 0, float("-inf"))

        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        out  = torch.matmul(attn, v)                                # [B,H,N,d]
        out = self._merge_heads(out)                                # [B,N,D]
        out = self.o_proj(out)                                      # [B,N,D]
        return out


class EncoderLayer_TimeRoPE(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        rope_base: float = 10000.0,
        dt_scale: float = 200.0,
        time_mode: str = "k_only",
        learnable_alpha: float = 0.1,
    ):
        super().__init__()
        self.self_attn = TimeRoPE_MHA(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            rope_base=rope_base,
            dt_scale=dt_scale,
            time_mode=time_mode,
            learnable_alpha=learnable_alpha,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, dt: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # MHA with time RoPE
        h = self.self_attn(x, dt, attn_mask=attn_mask)
        x = self.norm1(x + h)
        # FFN
        h = self.ffn(x)
        x = self.norm2(x + h)
        return x


class Transformer1D_SpaceSin_TimeRoPE(nn.Module):
    def __init__(
        self,
        input_dim: int = 2,      # we will project only the first channel (u)
        model_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 4,
        dropout: float = 0.1,
        rope_base: float = 10000.0,
        dt_scale: float = 200.0,        # ≈ T-1
        time_mode: str = "k_only",      # or "q_pos_k_neg"
        learnable_alpha: float = 0.1,
        max_len: int = 256
    ):
        super().__init__()
        assert input_dim >= 2, "Expect x[...,0]=u and x[...,1]=Δt"

        # project ONLY content u
        self.input_proj = nn.Linear(1, model_dim)

        pos_embed = torch.zeros(max_len, model_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, model_dim, 2).float() * (-math.log(10000.0) / model_dim))
        pos_embed[:, 0::2] = torch.sin(position * div_term[: model_dim // 2])
        if model_dim % 2 == 1:
            pos_embed[:, 1::2] = torch.cos(position * div_term[: model_dim // 2])
        else:
            pos_embed[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pos_embed", pos_embed.unsqueeze(0), persistent=False)  # [1, 256, D]

        # stack of encoder layers with time-RoPE
        self.layers = nn.ModuleList([
            EncoderLayer_TimeRoPE(
                d_model=model_dim,
                nhead=num_heads,
                dim_feedforward=4 * model_dim,
                dropout=dropout,
                rope_base=rope_base,
                dt_scale=dt_scale,
                time_mode=time_mode,
                learnable_alpha=learnable_alpha,
            ) for _ in range(num_layers)
        ])

        self.output_proj = nn.Linear(model_dim, 1)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: [B, N, 2]  (channel0 = u, channel1 = Δt broadcast)
        returns: [B, N]
        """
        assert x.dim() == 3 and x.size(-1) >= 2, "Expected x=[B,N,2]"
        B, N, C = x.shape
        device, dtype = x.device, x.dtype

        u  = x[..., 0:1]     # [B,N,1]  
        #x[...,0] is u， x[...,1] is Δt； x[..., 0:1] keeps the last dimension，如果没有: x[...,0] would be [B,N]
        dt = x[:, 0, 1]      # [B]      one scalar per sample (broadcast across N)
        # (robust alternative if not perfectly broadcast: dt = x[..., 1].mean(dim=1))

        h = self.input_proj(u)                        # [B,N,1] to[B,N,D]
        h = h + self.pos_embed[:, :N, :].to(device=device, dtype=dtype)

        # pass through time-RoPE layers
        for layer in self.layers:
            h = layer(h, dt, attn_mask=attn_mask)     # [B,N,D]

        out = self.output_proj(h).squeeze(-1)         # [B,N]
        return out
