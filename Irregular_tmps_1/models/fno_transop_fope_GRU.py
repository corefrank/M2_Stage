# models/dt_transop.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from neuralop.models import FNO


# -------------------------------
# Δt-aware ConvGRU2D 时间积分器
# -------------------------------
class ConvGRU2D_DeltaT(nn.Module):
    def __init__(self, channels: int, dt_embed_dim: int = 64):
        super().__init__()
        self.C = channels
        self.conv_x = nn.Conv2d(channels, 3 * channels, kernel_size=3, padding=1)
        self.conv_h = nn.Conv2d(channels, 3 * channels, kernel_size=3, padding=1)
        # Δt 嵌入（外部提供 dt_emb）
        self.dt_to_film = nn.Conv2d(dt_embed_dim, 6 * channels, kernel_size=1)
        # 长时推进的一阶修正（可用 α(dt) 打开）
        self.post_mlp = nn.Sequential(
            nn.Conv2d(channels, channels, 1), nn.SiLU(),
            nn.Conv2d(channels, channels, 1)
        )

    def _gru_cell(self, x, h, film_scale, film_shift):
        gx = self.conv_x(x)
        gh = self.conv_h(h)
        i_r, i_z, i_n = torch.chunk(gx, 3, dim=1)
        h_r, h_z, h_n = torch.chunk(gh, 3, dim=1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        h_new = (1 - z) * n + z * h
        # FiLM
        h_new = film_scale * h_new + film_shift
        return h_new

    def forward(self, X_seq: torch.Tensor, dt: torch.Tensor, dt_emb: torch.Tensor):
        """
        X_seq : [B, W, C, H, W]
        dt    : [B, 1]
        dt_emb: [B, E]
        """
        B, Wn, C, H, W = X_seq.shape
        assert C == self.C

        # dt_emb -> FiLM maps
        film = dt_emb.view(B, -1, 1, 1).expand(-1, -1, H, W)     # [B,E,H,W]
        film = self.dt_to_film(film)                              # [B,6C,H,W]
        s1, s2, s3, b1, b2, b3 = torch.chunk(film, 6, dim=1)
        film_scale = 1.0 + torch.tanh(s1)
        film_shift = b1

        # GRU 累积
        h = torch.zeros(B, C, H, W, device=X_seq.device, dtype=X_seq.dtype)
        for t in range(Wn):
            x_t = X_seq[:, t]                                     # [B,C,H,W]
            h = self._gru_cell(x_t, h, film_scale, film_shift)    # [B,C,H,W]

        # 可选：长时推进修正（先关掉）
        h = h + self.post_mlp(h) * 0.0
        return h  # [B,C,H,W]


# -------------------------------
# 工具：频率半径网格
# -------------------------------
def make_r_grid(H: int, W: int, device: torch.device):
    ky = torch.fft.fftfreq(H, d=1.0).to(device).view(H, 1)
    kx = torch.fft.fftfreq(W, d=1.0).to(device).view(1, W)
    r = torch.sqrt(kx**2 + ky**2)
    r = r / (r.max() + 1e-8)
    return r[None, None, ...]


# -------------------------------
# FoPE for Δt  (给 dt_fope 使用的参数名：num_frequencies/min_freq/max_freq/use_log)
# -------------------------------
def dt_fope(dt: torch.Tensor,
            num_frequencies: int = 8,
            min_freq: float = 1.0,
            max_freq: float = 64.0,
            use_log: bool = True) -> torch.Tensor:
    # 稳定：避免 log(0)
    s = torch.log(dt.clamp_min(1e-6)) if use_log else dt
    s = s.unsqueeze(-1)  # [B,1,1]
    omegas = torch.logspace(
        math.log10(min_freq), math.log10(max_freq), steps=num_frequencies,
        device=dt.device, dtype=dt.dtype
    ).view(1, 1, -1)  # [1,1,M]
    phase = s * omegas                # [B,1,M]
    sin_feat = torch.sin(phase)       # [B,1,M]
    cos_feat = torch.cos(phase)       # [B,1,M]
    base = torch.log(dt.clamp_min(1e-6)) if use_log else dt  # [B,1]
    fope = torch.cat([base, sin_feat.squeeze(1), cos_feat.squeeze(1)], dim=-1)  # [B, 1+2M]
    return fope


# -------------------------------
# Δt 调制器（FiLM + 通道注意力）
# -------------------------------
class DeltaTModulator(nn.Module):
    def __init__(self, d_model: int, dt_embed_dim: int = 64,
                 fope_m: int = 8, fope_min: float = 1.0, fope_max: float = 64.0, fope_use_log: bool = True):
        super().__init__()
        self.fope_m = fope_m
        self.fope_min = fope_min
        self.fope_max = fope_max
        self.fope_use_log = fope_use_log
        fope_in_dim = 1 + 2 * fope_m  # [logdt, sin..., cos...]

        self.dt_mlp = nn.Sequential(
            nn.Linear(fope_in_dim, dt_embed_dim), nn.SiLU(),
            nn.Linear(dt_embed_dim, dt_embed_dim), nn.SiLU(),
        )
        # FiLM：通道级 scale/shift
        self.film = nn.Conv2d(d_model + dt_embed_dim, 2 * d_model, kernel_size=1)
        # SE 通道注意力
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(d_model, d_model // 4, 1), nn.SiLU(),
            nn.Conv2d(d_model // 4, d_model, 1), nn.Sigmoid()
        )

    def forward(self, X_space: torch.Tensor, dt: torch.Tensor):
        B, D, H, W = X_space.shape
        fope = dt_fope(dt, self.fope_m, self.fope_min, self.fope_max, self.fope_use_log)  # 位置参数传入
        dt_emb = self.dt_mlp(fope).view(B, -1, 1, 1).expand(-1, -1, H, W)  # [B,E,H,W]

        film_in = torch.cat([X_space, dt_emb], dim=1)  # [B,D+E,H,W]
        scale, shift = torch.chunk(self.film(film_in), 2, dim=1)  # [B,D,H,W]×2
        X = (1.0 + torch.tanh(scale)) * X_space + shift

        w = self.se(X)  # [B,D,1,1]
        Z_dt = X * w
        return Z_dt


# -------------------------------
# 轻量 Dual-Attention（空间 + 通道）
# -------------------------------
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding)
    def forward(self, x: torch.Tensor):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        att = torch.sigmoid(self.conv(x_cat))
        return att


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, ratio: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // ratio, 1), nn.SiLU(),
            nn.Conv2d(channels // ratio, channels, 1), nn.Sigmoid()
        )
    def forward(self, x: torch.Tensor):
        return self.net(x)  # [B,D,1,1]


# -------------------------------
# Patch Cross-Attention（可选）
# -------------------------------
class PatchCrossAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, patch_size: int = 4):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.dk = d_model // n_heads
        self.patch = patch_size
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)

    def forward(self, Xs: torch.Tensor, Zt: torch.Tensor):
        B, D, H, W = Xs.shape
        p = self.patch
        Hp, Wp = H // p, W // p
        Xp = F.adaptive_avg_pool2d(Xs, (Hp, Wp))
        Zp = F.adaptive_avg_pool2d(Zt, (Hp, Wp))
        N = Hp * Wp
        Xtok = Xp.view(B, D, N).transpose(1, 2)  # [B,N,D]
        Ztok = Zp.view(B, D, N).transpose(1, 2)  # [B,N,D]

        q = self.q(Xtok).view(B, N, self.h, self.dk).transpose(1, 2)
        k = self.k(Ztok).view(B, N, self.h, self.dk).transpose(1, 2)
        v = self.v(Ztok).view(B, N, self.h, self.dk).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dk)
        att = torch.softmax(att, dim=-1)
        out = torch.matmul(att, v)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = self.o(out)
        out = out.transpose(1, 2).contiguous().view(B, D, Hp, Wp)
        out_up = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
        return out_up


# -------------------------------
# STF 融合层（频谱门控 + Dual-Attn + 可选 Cross-Attn）
# -------------------------------
class STFusion(nn.Module):
    def __init__(self, d_model: int, H: int, W: int, dt_embed_dim: int = 64,
                 use_cross_attn: bool = False, n_heads: int = 4, patch_size: int = 4,
                 fope_m: int = 8, fope_min: float = 1.0, fope_max: float = 64.0, fope_use_log: bool = True):
        super().__init__()
        self.D, self.H, self.W = d_model, H, W
        self.register_buffer("r_grid", make_r_grid(H, W, device=torch.device("cpu")), persistent=False)

        self.fope_m = fope_m
        self.fope_min = fope_min
        self.fope_max = fope_max
        self.fope_use_log = fope_use_log
        fope_in_dim = 1 + 2 * fope_m

        self.dt_mlp = nn.Sequential(
            nn.Linear(fope_in_dim, dt_embed_dim), nn.SiLU(),
            nn.Linear(dt_embed_dim, dt_embed_dim), nn.SiLU(),
        )
        self.dt_to_thresh = nn.Linear(dt_embed_dim, 2)
        self.dt_to_gains  = nn.Linear(dt_embed_dim, 2)

        self.chan_attn = ChannelAttention(d_model, ratio=4)
        self.spa_attn  = SpatialAttention(kernel_size=7)

        self.use_cross = use_cross_attn
        if use_cross_attn:
            self.xattn = PatchCrossAttention(d_model, n_heads=n_heads, patch_size=patch_size)

        self.refine = nn.Sequential(
            nn.Conv2d(d_model, d_model, 1), nn.SiLU(),
            nn.Conv2d(d_model, d_model, 1)
        )

    def forward(self, X_space: torch.Tensor, Z_dt: torch.Tensor, dt: torch.Tensor):
        B, D, H, W = X_space.shape
        device = X_space.device
        if self.r_grid.device != device or self.r_grid.shape[-2:] != (H, W):
            self.r_grid = make_r_grid(H, W, device)

        fope = dt_fope(dt, self.fope_m, self.fope_min, self.fope_max, self.fope_use_log)  # 位置参数
        dt_emb = self.dt_mlp(fope)
        tau_eps = self.dt_to_thresh(dt_emb)
        gains   = self.dt_to_gains(dt_emb)

        tau = tau_eps[:, :1].tanh() * 0.9 + 0.05
        eps = tau_eps[:, 1:2].sigmoid() * 0.2 + 0.05
        g_low  = gains[:, :1].sigmoid() * 1.5
        g_high = gains[:, 1:2].sigmoid() * 1.0

        r = self.r_grid.to(device)  # [1,1,H,W]
        M_low  = torch.sigmoid((tau.view(B,1,1,1) - r) / (eps.view(B,1,1,1)))
        M_high = 1.0 - M_low

        Xg = g_low.view(B,1,1,1) * M_low * X_space + g_high.view(B,1,1,1) * M_high * X_space

        c_w = self.chan_attn(Xg)
        s_w = self.spa_attn(Z_dt)
        Xd  = Xg * c_w
        Zd  = Z_dt * s_w

        if self.use_cross:
            Zx = self.xattn(Xd, Zd)
        else:
            Zx = Xd + Zd

        X_fused = self.refine(Zx) + X_space
        return X_fused


# -------------------------------
# 主模型：FNO 干路 + 时间积分器 + Δt 调制 + STF + ψ(Δt)
# -------------------------------
class DTTransOp(nn.Module):
    def __init__(self,
                 n_modes=(16,16),
                 hidden_channels=64,
                 d_model=128,
                 use_cross_attn=False,
                 t_heads=4,
                 patch_size=4,
                 fope_m: int = 8, fope_min: float = 1.0, fope_max: float = 64.0, fope_use_log: bool = True):
        super().__init__()
        self.d_model = d_model

        # —— 保存两套参数（各用其所）
        # 1) 给 dt_fope 用的键名
        self.fope_args_dtfope = dict(
            num_frequencies=fope_m,
            min_freq=fope_min,
            max_freq=fope_max,
            use_log=fope_use_log,
        )
        # 2) 给 DeltaTModulator / STFusion 构造器使用
        self.fope_m = fope_m
        self.fope_min = fope_min
        self.fope_max = fope_max
        self.fope_use_log = fope_use_log

        # 空间干路
        self.fno = FNO(n_modes=n_modes, hidden_channels=hidden_channels,
                       in_channels=3, out_channels=hidden_channels)
        self.enc = nn.Conv2d(hidden_channels, d_model, kernel_size=1)

        # Δt 调制器
        self.dt_mod = DeltaTModulator(
            d_model=d_model, dt_embed_dim=64,
            fope_m=self.fope_m, fope_min=self.fope_min,
            fope_max=self.fope_max, fope_use_log=self.fope_use_log
        )

        # 时间积分器
        self.temporal = ConvGRU2D_DeltaT(channels=d_model, dt_embed_dim=64)

        # STF 融合
        self.stf = None
        self.use_cross = use_cross_attn
        self.t_heads   = t_heads
        self.patch     = patch_size

        # 解码 + 输出
        self.dec = nn.Sequential(
            nn.Conv2d(d_model, hidden_channels, kernel_size=1),
            nn.GELU(),
        )
        self.out = nn.Conv2d(hidden_channels, 1, kernel_size=1)

        # ψ(Δt) 残差步进（初始化 ψ≈1）
        self.psi = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 1))
        with torch.no_grad():
            self.psi[-1].weight.zero_()
            self.psi[-1].bias.fill_(1.0)

    def _ensure_stf(self, H, W, device):
        if self.stf is None:
            self.stf = STFusion(
                d_model=self.d_model, H=H, W=W, dt_embed_dim=64,
                use_cross_attn=self.use_cross, n_heads=self.t_heads, patch_size=self.patch,
                fope_m=self.fope_m, fope_min=self.fope_min,
                fope_max=self.fope_max, fope_use_log=self.fope_use_log
            ).to(device)

    def forward(self, hist_xy: torch.Tensor, dt: torch.Tensor):
        """
        hist_xy: [B, W, 3, H, W]  — 用完整 W 帧历史
        dt     : [B, 1]
        """
        B, Wn, C, H, W = hist_xy.shape
        device = hist_xy.device
        self._ensure_stf(H, W, device)

        # 1) 历史每帧 FNO->enc
        feats = []
        for t in range(Wn):
            x_t = hist_xy[:, t, ...]                    # [B,3,H,W]
            f_t = self.fno(x_t)                         # [B,hidden,H,W]
            z_t = self.enc(f_t)                         # [B,D,H,W]
            feats.append(z_t)
        X_seq = torch.stack(feats, dim=1)               # [B,W,D,H,W]

        # 2) Δt 的 FoPE 嵌入（重用 Δt MLP 的结构；只取 embedding）
        fope = dt_fope(dt, **self.fope_args_dtfope)     # [B, 1+2M]
        dt_emb = self.dt_mod.dt_mlp(fope)               # [B, E]

        # 3) 时间积分器（融合历史 + Δt 门控）
        H_dt = self.temporal(X_seq, dt, dt_emb)         # [B,D,H,W]

        # 4) Δt 调制器作用在 H_dt 上
        Z_dt = self.dt_mod(H_dt, dt)                    # [B,D,H,W]

        # 5) STF 融合（Δt 条件化的谱-时融合）
        X_fused = self.stf(H_dt, Z_dt, dt)              # [B,D,H,W]

        # 6) 解码 + ψ(Δt) 残差步进
        h = self.dec(X_fused)                           # [B,hidden,H,W]
        residual = self.out(h)                          # [B,1,H,W]
        psi = self.psi(torch.log(dt.clamp_min(1e-6))).view(B,1,1,1)

        u_t = hist_xy[:, -1, 0:1, ...]                  # 最后一帧的 u_t
        u_next = u_t + psi * residual
        return u_next
