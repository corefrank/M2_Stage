# models/dt_transop.py
import math, torch
import torch.nn as nn
import torch.nn.functional as F
from neuralop.models import FNO  # you already use this

# -------- Δt-aware RoPE helpers --------
def rotary_embed(x, cos, sin):
    # x: [..., 2m], split even/odd
    x1 = x[..., ::2]; x2 = x[..., 1::2]
    xr = x1 * cos - x2 * sin
    xi = x1 * sin + x2 * cos
    x_rot = torch.stack([xr, xi], dim=-1).flatten(-2)
    return x_rot

def dt_scaled_rope_angles(seq_len, dim, device, dt, base=10000.0):
    # dt: [B,1]
    # standard RoPE angles, then scale by α(dt)
    pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)  # [L,1]
    i   = torch.arange(0, dim, 2, device=device, dtype=torch.float32)  # [dim/2]
    freqs = (pos / (base ** (i / dim)))  # [L, dim/2]

    # α(dt) learned: tiny MLP on log(dt)
    logdt = torch.log(dt.clamp_min(1e-6))  # [B,1]
    # simple affine for clarity; you can replace by small MLP
    a = 0.5; b = 1.0
    alpha = torch.sigmoid(a*logdt + b)  # [B,1] in (0,1); larger dt → smaller alpha (more low-freq)
    # broadcast to [B,L,dim/2]
    alpha = alpha.view(-1,1,1).expand(-1, freqs.shape[0], freqs.shape[1])
    ang = alpha * freqs.unsqueeze(0)  # [B,L,dim/2]
    return ang

class MultiheadSelfAttentionDT(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.dk = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        # optional per-head dt gate
        self.head_gate = nn.Sequential(nn.Linear(1, n_heads), nn.Sigmoid())

    def forward(self, x, dt):
        # x: [B, L, D]
        B, L, D = x.shape
        q = self.q(x).view(B, L, self.h, self.dk)
        k = self.k(x).view(B, L, self.h, self.dk)
        v = self.v(x).view(B, L, self.h, self.dk)

        # Δt-aware RoPE on q,k
        ang = dt_scaled_rope_angles(L, self.dk, x.device, dt)  # [B, L, dk/2]
        cos = torch.cos(ang).unsqueeze(2)  # [B,L,1,dk/2]
        sin = torch.sin(ang).unsqueeze(2)

        q = rotary_embed(q, cos, sin)
        k = rotary_embed(k, cos, sin)

        attn = torch.einsum('blhd,blhd->blh', q, k) / math.sqrt(self.dk)  # wrong shape; use full matmul
        # correct attention: [B,h,L,L]
        qh = q.permute(0,2,1,3)  # [B,h,L,dk]
        kh = k.permute(0,2,3,1)  # [B,h,dk,L]
        att = torch.matmul(qh, kh) / math.sqrt(self.dk)  # [B,h,L,L]
        # causal mask along time
        mask = torch.triu(torch.ones(L, L, device=x.device), diagonal=1).bool()
        att = att.masked_fill(mask, float('-inf'))
        att = torch.softmax(att, dim=-1)

        vh = v.permute(0,2,1,3)  # [B,h,L,dk]
        out = torch.matmul(att, vh)  # [B,h,L,dk]
        out = out.permute(0,2,1,3).contiguous().view(B, L, D)

        # per-head dt gate on outputs (optional, stabilizes large dt)
        gates = self.head_gate(dt)        # [B, h]
        gates = gates.view(B, 1, self.h, 1)  # broadcast to tokens and dim
        out = out.view(B, L, self.h, self.dk) * gates + 0.0
        out = out.view(B, L, D)

        return self.o(out)

class TransformerBlockDT(nn.Module):
    def __init__(self, d_model, n_heads, mlp_ratio=4):
        super().__init__()
        self.attn = MultiheadSelfAttentionDT(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model*mlp_ratio),
            nn.GELU(),
            nn.Linear(d_model*mlp_ratio, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, dt):
        x = x + self.attn(self.norm1(x), dt)
        x = x + self.mlp(self.norm2(x))
        return x

class TemporalTransformerDT(nn.Module):
    def __init__(self, d_model=128, depth=2, n_heads=4):
        super().__init__()
        self.blocks = nn.ModuleList([TransformerBlockDT(d_model, n_heads) for _ in range(depth)])

    def forward(self, x, dt):
        # x: [B, L, D]
        for blk in self.blocks:
            x = blk(x, dt)
        return x

class DTTransOp(nn.Module):
    """
    FNO trunk -> flatten spatial to tokens per time step -> Temporal Transformer (Δt-aware)
    -> decode residual -> ψ(dt) scaling -> u_{t+Δt}.
    """
    def __init__(self, n_modes=(16,16), hidden_channels=64, d_model=128, t_depth=2, t_heads=4):
        super().__init__()
        self.fno = FNO(n_modes=n_modes, hidden_channels=hidden_channels, in_channels=3, out_channels=hidden_channels)
        self.enc = nn.Conv2d(hidden_channels, d_model, kernel_size=1)
        self.temporal = TemporalTransformerDT(d_model=d_model, depth=t_depth, n_heads=t_heads)
        self.dec = nn.Sequential(
            nn.Linear(d_model, hidden_channels),
            nn.GELU(),
        )
        self.out = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        # ψ(Δt) step scaling (residual integrator)
        self.psi = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 1))
        with torch.no_grad():
            last = self.psi[-1]          # 取最后一层 Linear(32→1)
            last.weight.zero_()          # 权重置 0
            last.bias.fill_(1.0) 

    def forward(self, hist_xy, dt):
        # hist_xy: [B, W, 3, H, W], dt: [B,1]
        B, W, C, H, Wsp = hist_xy.shape

        feats = []  # list of [B, C, H, W]
        for i in range(W):
            fi = self.fno(hist_xy[:, i, ...])      # [B, hidden, H, W]
            fi = self.enc(fi)                       # [B, d_model, H, W]
            feats.append(fi)
        F = torch.stack(feats, dim=1)               # [B, W, D, H, W]

        # 2) 变形为“按像素的时间序列”
        B, W, D, H, Z = F.shape
        F = F.permute(0, 3, 4, 1, 2).contiguous()   # [B, H, W, W(time), D]
        F = F.view(B*H*Z, W, D)                     # [B*H*W, W, D]

        # 3) 时间 Transformer（Δt-aware）
        dt_expanded = dt.repeat_interleave(H*Z, dim=0)  # [B*H*W, 1]
        F_out = self.temporal(F, dt_expanded)           # [B*H*W, W, D]
        last = F_out[:, -1, :]                          # 取最后一个时间步 [B*H*W, D]

        # 4) 还原空间，并解码为残差图
        last = last.view(B, H, Z, D).permute(0, 3, 1, 2).contiguous()  # [B, D, H, W]
        dec  = self.dec(last)                    # [B, hidden, H, W]
        residual = self.out(dec)                 # [B, 1, H, W]

        # 5) Δt 规模化残差，做一步
        psi = self.psi(dt).view(B,1,1,1)
        u_t = hist_xy[:, -1, 0:1, ...]
        u_next = u_t + psi * residual
        return u_next

