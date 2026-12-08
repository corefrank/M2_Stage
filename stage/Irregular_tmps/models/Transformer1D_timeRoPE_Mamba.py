# Transformer1D_timeRoPE_Mamba.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba


# ----------------------------- #
# Utilities: sinusoidal PE (space)
# ----------------------------- #
def build_sinusoidal_pos_embed(n_pos: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(n_pos, d_model)
    position = torch.arange(0, n_pos, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term[: (d_model // 2)])
    pe[:, 1::2] = torch.cos(position * div_term[: (d_model // 2)]) if d_model % 2 == 0 else \
                  torch.cos(position * div_term[: (d_model // 2)])
    return pe.unsqueeze(0)  # [1, n_pos, d_model]


# ----------------------------- #
# Time-RoPE for Q/K with scalar Δt
# ----------------------------- #
class TimeRoPE:
    def __init__(self, head_dim: int, base: float = 10000.0, alpha: float = 1.0, device=None):
        assert head_dim % 2 == 0, "head_dim must be even for RoPE."
        self.head_dim = head_dim
        self.base = base
        self.alpha = alpha
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.registered_inv_freq = inv_freq if device is None else inv_freq.to(device)

    def to(self, device):
        self.registered_inv_freq = self.registered_inv_freq.to(device)
        return self

    def _rope_rotate(self, x, sin, cos):
        x1, x2 = x[..., ::2], x[..., 1::2]
        x_rot_even = x1 * cos - x2 * sin
        x_rot_odd  = x1 * sin + x2 * cos
        out = torch.empty_like(x)
        out[..., ::2] = x_rot_even
        out[..., 1::2] = x_rot_odd
        return out

    def apply(self, q, k, dt_scalar):
        B, H, N, D = q.shape
        inv_freq = self.registered_inv_freq.to(q.device)
        dt = dt_scalar.view(B, 1, 1) * self.alpha
        angles = dt[..., None] * inv_freq.view(1, 1, 1, -1)
        sin, cos = torch.sin(angles), torch.cos(angles)
        q = self._rope_rotate(q, sin, cos)
        k = self._rope_rotate(k, sin, cos)
        return q, k


# ----------------------------- #
# Multi-head self-attn with Time-RoPE
# ----------------------------- #
class MHSA_TimeRoPE(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.0, rope_alpha: float = 1.0):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.rope = TimeRoPE(self.head_dim, alpha=rope_alpha)

    def forward(self, x, dt_scalar):
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        self.rope.to(x.device)
        q, k = self.rope.apply(q, k, dt_scalar)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = self.proj_drop(self.proj(out))
        return out


# ----------------------------- #
# Feed-forward block
# ----------------------------- #
class FFN(nn.Module):
    def __init__(self, d_model, dropout=0.0, expansion=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, expansion * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expansion * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# ----------------------------- #
# Encoder block (spatial) with Time-RoPE
# ----------------------------- #
class EncoderBlock_TimeRoPE(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.0, rope_alpha=1.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MHSA_TimeRoPE(d_model, nhead, dropout=dropout, rope_alpha=rope_alpha)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, dropout=dropout, expansion=4)

    def forward(self, x, dt_scalar):
        h = x + self.attn(self.ln1(x), dt_scalar)
        h = h + self.ffn(self.ln2(h))
        return h


# ----------------------------- #
# Temporal Mamba (per spatial token across time)
# ----------------------------- #
class TemporalMamba(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, dt_film: bool = True):
        super().__init__()
        self.mamba = Mamba(d_model=d_model, d_state=d_state, expand=expand)
        self.dt_film = dt_film
        if dt_film:
            self.dt_proj = nn.Linear(1, d_model, bias=False)
        self.ln = nn.LayerNorm(d_model)

    def forward(self, H_seq: torch.Tensor, dt_seq: torch.Tensor):
        B, L, S, D = H_seq.shape
        X = H_seq.contiguous().view(B * S, L, D)
        if self.dt_film:
            dt = dt_seq.unsqueeze(-1)             # [B,L,1]
            dt = self.dt_proj(dt)                 # [B,L,D]
            dt = dt.repeat_interleave(S, dim=0)   # [B*S,L,D]
            X = X + dt
        Y = self.mamba(self.ln(X))                # [B*S,L,D]
        Y = Y.view(B, L, S, D)
        return Y


# ----------------------------- #
# Interleaved Transformer + Time-RoPE + Temporal Mamba
# ----------------------------- #
class Transformer_TimeRoPE_Mamba(nn.Module):
    """
    - Tokens = spatial points (S).
    - Input x: [B,S,C] or [B,L,S,C], with C=2 → channel0=u, channel1=dt (broadcast across space).
    - Projects BOTH u and dt (input_dim=2) into d_model, AND also uses dt in RoPE / (optional) FiLM.
    """
    def __init__(
        self,
        input_dim: int = 2,          # <--- CHANGED default to 2 (u + dt)
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 4,
        dropout: float = 0.1,
        rope_alpha: float = 1.0,
        downsample_to: int = 256,
        mamba_at: int | None = None,
        mamba_d_state: int = 16,
        mamba_expand: int = 2,
        mamba_dt_film: bool = True,
        predict_last_only: bool = True
    ):
        super().__init__()
        assert d_model % nhead == 0

        self.input_dim = input_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dropout = dropout
        self.downsample_to = downsample_to
        self.predict_last_only = predict_last_only

        # Projections
        self.in_proj  = nn.Linear(input_dim, d_model)  # <--- CHANGED to accept 2 channels
        self.out_proj = nn.Linear(d_model, 1)

        # Positional encoding (space)
        self.register_buffer("pos_embed_256", build_sinusoidal_pos_embed(256, d_model), persistent=False)

        # Spatial blocks
        self.blocks = nn.ModuleList([
            EncoderBlock_TimeRoPE(d_model, nhead, dropout=dropout, rope_alpha=rope_alpha)
            for _ in range(num_layers)
        ])

        # Temporal Mamba (interleaved mid-stack) + residual gate
        self.mamba_at = (num_layers // 2) if mamba_at is None else int(mamba_at)
        self.mamba = TemporalMamba(d_model, d_state=mamba_d_state, expand=mamba_expand,
                                   dt_film=mamba_dt_film)
        self.mamba_gain = nn.Parameter(torch.tensor(0.0))   # <--- NEW: safe residual gate

        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    # ---------- helpers ----------
    def _downsample(self, x_u, target_len):
        if x_u.dim() == 2:
            B, S = x_u.shape
            if S == target_len:
                return x_u
            x = x_u.unsqueeze(1)  # [B,1,S]
            y = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
            return y.squeeze(1)
        else:
            B, L, S = x_u.shape
            if S == target_len:
                return x_u
            x = x_u.reshape(B * L, 1, S)
            y = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
            return y.view(B, L, target_len)

    def _upsample(self, y, target_len):
        if y.dim() == 2:
            B, S = y.shape
            if S == target_len:
                return y
            x = y.unsqueeze(1)
            z = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
            return z.squeeze(1)
        else:
            B, L, S = y.shape
            if S == target_len:
                return y
            x = y.reshape(B * L, 1, S)
            z = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
            return z.view(B, L, target_len)

    def _extract_u_dt(self, x):
        """
        x: [B,S,C] or [B,L,S,C]; returns (u, dt_seq)
        u: [B,S] or [B,L,S]; dt_seq: [B,1] or [B,L]
        """
        if x.dim() == 3:
            B, S, C = x.shape
            u = x[..., 0]
            dt_seq = x[..., 1].mean(dim=1, keepdim=True) if C > 1 else torch.zeros(B, 1, device=x.device, dtype=x.dtype)
            return u, dt_seq
        elif x.dim() == 4:
            B, L, S, C = x.shape
            u = x[..., 0]
            dt_seq = x[..., 1].mean(dim=2) if C > 1 else torch.zeros(B, L, device=x.device, dtype=x.dtype)
            return u, dt_seq
        else:
            raise ValueError("x must be [B,S,C] or [B,L,S,C]")

    # ---------- forward ----------
    def forward(self, x, original_spatial_len: int | None = 1024):
        """
        x: [B,S,2] or [B,L,S,2], channel0=u, channel1=dt (broadcast across space).
        Returns:
          If predict_last_only: [B, original_spatial_len]
          else:                 [B, L, original_spatial_len]
        """
        u, dt_seq = self._extract_u_dt(x)  # u: [B,S] or [B,L,S]; dt_seq: [B,1] or [B,L]
        S_ds = self.downsample_to

        # -------- single-step --------
        if u.dim() == 2:
            u_ds = self._downsample(u, S_ds)                   # [B,S_ds]
            B, S = u_ds.shape
            # build 2-channel feature [u, dt] at downsampled S
            dt0 = (dt_seq[:, 0] if dt_seq.dim() == 2 else dt_seq.squeeze(-1))  # [B]
            dt_sp = dt0.unsqueeze(-1).expand(B, S)             # [B,S_ds]
            feat = torch.stack([u_ds, dt_sp], dim=-1)          # [B,S_ds,2]
            H = self.in_proj(feat)                             # [B,S_ds,D]

            pe = (self.pos_embed_256 if S_ds == 256 else build_sinusoidal_pos_embed(S_ds, self.d_model).to(H.device))
            H = H + pe[:, :S_ds, :]

            # spatial blocks (use dt0 as scalar per step)
            for i, blk in enumerate(self.blocks):
                H = blk(H, dt0)
                # Mamba over L=1 is effectively a no-op; keep stack simple for single-step
            H = self.norm(self.drop(H))
            y_ds = self.out_proj(H).squeeze(-1)                # [B,S_ds]
            y = self._upsample(y_ds, original_spatial_len)     # [B,S_orig]
            return y

        # -------- chunked sequence --------
        else:
            B, L, S_orig = u.shape
            u_ds = self._downsample(u, S_ds)                   # [B,L,S_ds]
            S = u_ds.shape[-1]

            # 2-channel feature [u, dt] at downsampled S
            dt_ds = dt_seq.unsqueeze(-1).expand(-1, -1, S)     # [B,L,S_ds]
            feat = torch.stack([u_ds, dt_ds], dim=-1)          # [B,L,S_ds,2]
            H = self.in_proj(feat)                             # [B,L,S_ds,D]

            pe = (self.pos_embed_256 if S_ds == 256 else build_sinusoidal_pos_embed(S_ds, self.d_model).to(H.device))
            H = H + pe[:, :S, :].unsqueeze(1)                  # [B,L,S,D]

            # left spatial stack (per step, time-aware via dt_t)
            for i in range(self.mamba_at):
                blk = self.blocks[i]
                H_list = []
                for t in range(L):
                    H_list.append(blk(H[:, t], dt_seq[:, t]))  # [B,S,D]
                H = torch.stack(H_list, dim=1)

            # temporal Mamba (per spatial token) + gated residual
            H_m = self.mamba(H, dt_seq)                        # [B,L,S,D]
            H = H + self.mamba_gain * H_m                      # <--- gated fusion

            # right spatial stack
            for i in range(self.mamba_at, self.num_layers):
                blk = self.blocks[i]
                H_list = []
                for t in range(L):
                    H_list.append(blk(H[:, t], dt_seq[:, t]))
                H = torch.stack(H_list, dim=1)

            H = self.norm(self.drop(H))                        # [B,L,S,D]
            y_ds = self.out_proj(H).squeeze(-1)                # [B,L,S]
            if self.predict_last_only:
                y_last = y_ds[:, -1]                           # [B,S]
                y = self._upsample(y_last, original_spatial_len)
                return y
            else:
                y = self._upsample(y_ds.reshape(B * L, S), original_spatial_len).view(B, L, original_spatial_len)
                return y
