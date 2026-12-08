# models/dt_transop.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from neuralop.models import FNO


class CTMHALite(nn.Module):
    """
    连续时间轻量注意力（CT-MHA-Lite）
    - 在空间上做自注意力（H*W 作为 tokens）
    - 用 Δt 的嵌入对 Q/K 做“相位旋转 + 头部增益”调制，模拟连续时间核
    - 计算量：O(B * H*W * D * heads)，对 64x64, D=128, h=4 很可控
    """
    def __init__(self, dim: int, n_heads: int = 4, dt_dim: int = 64):
        super().__init__()
        assert dim % n_heads == 0, "dim 必须能整除 heads"
        self.dim = dim
        self.h   = n_heads
        self.dk  = dim // n_heads

        # 线性投影（在 tokens 维度上做）
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)

        # Δt → per-head 相位 + 增益（2*h）
        self.dt_to_phase_gain = nn.Sequential(
            nn.Linear(dt_dim, dt_dim), nn.SiLU(),
            nn.Linear(dt_dim, 2 * n_heads)
        )

        # 固定频率基（dk 维），用于相位旋转（仿射频率）
        w = torch.linspace(0.1, 3.0, self.dk)  # 也可以把范围做成可配
        self.register_buffer("w", w, persistent=False)

        # 残差+规范化
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, dt_emb_vec: torch.Tensor):
        """
        x           : [B, D, H, W]
        dt_emb_vec  : [B, E]  (比如来自 dt_mod.embed_dt(dt))
        return      : [B, D, H, W]
        """
        B, D, H, W = x.shape
        N = H * W

        # 展平到 tokens
        x_tok = x.view(B, D, N).transpose(1, 2).contiguous()  # [B, N, D]

        # 线性投影 + 头分裂
        q = self.q(x_tok).view(B, N, self.h, self.dk).transpose(1, 2)  # [B,h,N,dk]
        k = self.k(x_tok).view(B, N, self.h, self.dk).transpose(1, 2)  # [B,h,N,dk]
        v = self.v(x_tok).view(B, N, self.h, self.dk).transpose(1, 2)  # [B,h,N,dk]

        # Δt → (phase, gain) for each head
        pg = self.dt_to_phase_gain(dt_emb_vec)    # [B, 2h]
        phase, gain = torch.chunk(pg, 2, dim=-1)  # [B,h], [B,h]
        phase = phase.unsqueeze(-1).unsqueeze(-1) # [B,h,1,1]
        gain  = gain .unsqueeze(-1).unsqueeze(-1) # [B,h,1,1]

        # 生成 head-wise 相位向量：phi = phase * w
        # 形状广播到 [B,h,1,dk]
        phi = phase * self.w.view(1, 1, 1, self.dk)

        # 对 Q/K 做连续时间相位旋转（简洁稳定的仿射形式）
        # q' = q * cos(phi) + gain * sin(phi)
        # k' = k * cos(phi) - gain * sin(phi)
        c = torch.cos(phi)
        s = torch.sin(phi)
        q = q * c + gain * s
        k = k * c - gain * s

        # 注意力
        att = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dk)  # [B,h,N,N]
        att = torch.softmax(att, dim=-1)
        out = torch.matmul(att, v)                                       # [B,h,N,dk]

        # 合并头
        out = out.transpose(1, 2).contiguous().view(B, N, D)             # [B,N,D]
        out = self.o(out)                                                # [B,N,D]

        # 残差 + LN
        out = self.norm(out + x_tok)                                     # [B,N,D]

        # 回到 [B,D,H,W]
        out = out.transpose(1, 2).contiguous().view(B, D, H, W)
        return out
 
class PatchEmbed2D(nn.Module):
    """Conv-Embed: [B,C,H,W] -> [B,D,H/2,W/2]"""
    def __init__(self, in_ch: int, embed_dim: int, patch: int = 2, gn_groups: int = 32):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch, stride=patch, padding=0)
        self.norm = nn.GroupNorm(num_groups=min(gn_groups, embed_dim), num_channels=embed_dim)
    def forward(self, x):  # [B,C,H,W]
        x = self.proj(x)   # [B,D,H/2,W/2]
        x = self.norm(x)
        return x

class PatchMerging2D(nn.Module):
    """2x2 merge: [B,C,H,W] -> [B,2C,H/2,W/2]"""
    def __init__(self, in_dim: int, gn_groups: int = 32):
        super().__init__()
        self.reduction = nn.Conv2d(in_dim*4, in_dim*2, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=min(gn_groups, in_dim*4), num_channels=in_dim*4)
    def forward(self, x):  # [B,C,H,W]
        B,C,H,W = x.shape
        assert H % 2 == 0 and W % 2 == 0, "H/W must be even for PatchMerging2D"
        x0 = x[:, :, 0::2, 0::2]
        x1 = x[:, :, 0::2, 1::2]
        x2 = x[:, :, 1::2, 0::2]
        x3 = x[:, :, 1::2, 1::2]
        x_cat = torch.cat([x0,x1,x2,x3], dim=1)  # [B,4C,H/2,W/2]
        x_cat = self.norm(x_cat)
        x_out = self.reduction(x_cat)            # [B,2C,H/2,W/2]
        return x_out

class PatchExpand2D(nn.Module):
    """上采样： [B,C,H,W] -> [B,out_dim,2H,2W] （PixelShuffle）"""
    def __init__(self, in_dim: int, out_dim: int, gn_groups: int = 32):
        super().__init__()
        self.proj = nn.Conv2d(in_dim, out_dim*4, kernel_size=1)
        self.shuffle = nn.PixelShuffle(2)
        self.norm = nn.GroupNorm(num_groups=min(gn_groups, out_dim), num_channels=out_dim)
    def forward(self, x):  # [B,C,H,W]
        x = self.proj(x)      # [B,4*out_dim,H,W]
        x = self.shuffle(x)   # [B,out_dim,2H,2W]
        x = self.norm(x)
        return x


# -------------------------------
# Δt-aware ConvGRU2D（固定分辨率/通道）
# -------------------------------
class ConvGRU2D_DeltaT(nn.Module):
    def __init__(self, channels: int, dt_embed_dim: int = 64):
        super().__init__()
        self.C = channels
        self.conv_x = nn.Conv2d(channels, 3 * channels, kernel_size=3, padding=1)
        self.conv_h = nn.Conv2d(channels, 3 * channels, kernel_size=3, padding=1)
        self.dt_to_film = nn.Conv2d(dt_embed_dim, 2 * channels, kernel_size=1)
        self.post_mlp = nn.Sequential(  # 可选长时推进修正（默认关）
            nn.Conv2d(channels, channels, 1), nn.SiLU(),
            nn.Conv2d(channels, channels, 1)
        )

    def _gru_cell(self, x, h, gamma, beta):
        gx = self.conv_x(x)
        gh = self.conv_h(h)
        i_r, i_z, i_n = torch.chunk(gx, 3, dim=1)
        h_r, h_z, h_n = torch.chunk(gh, 3, dim=1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        h_new = (1 - z) * n + z * h
        return gamma * h_new + beta  # FiLM

    def forward(self, X_seq: torch.Tensor, dt_emb: torch.Tensor):
        """
        X_seq : [B, W, C, H, W]
        dt_emb: [B, E]
        """
        B, Wn, C, H, W = X_seq.shape
        assert C == self.C, f"ConvGRU channels mismatch: {C} vs {self.C}"

        film = dt_emb.view(B, -1, 1, 1).expand(-1, -1, H, W)   # [B,E,H,W]
        film = self.dt_to_film(film)                           # [B,2C,H,W]
        gamma, beta = torch.chunk(film, 2, dim=1)              # [B,C,H,W]×2
        gamma = 1.0 + torch.tanh(gamma)

        h = torch.zeros(B, C, H, W, device=X_seq.device, dtype=X_seq.dtype)
        for t in range(Wn):
            x_t = X_seq[:, t]
            h = self._gru_cell(x_t, h, gamma, beta)

        h = h + 0.0 * self.post_mlp(h)  # 默认关闭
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
# FoPE for Δt
# -------------------------------
def dt_fope(dt: torch.Tensor,
            num_frequencies: int = 8,
            min_freq: float = 1.0,
            max_freq: float = 64.0,
            use_log: bool = True) -> torch.Tensor:
    s = torch.log(dt.clamp_min(1e-6)) if use_log else dt
    s = s.unsqueeze(-1)  # [B,1,1]
    omegas = torch.logspace(
        math.log10(min_freq), math.log10(max_freq), steps=num_frequencies,
        device=dt.device, dtype=dt.dtype
    ).view(1, 1, -1)
    phase = s * omegas
    sin_feat = torch.sin(phase)         # [B,1,M]
    cos_feat = torch.cos(phase)         # [B,1,M]
    base = torch.log(dt.clamp_min(1e-6)) if use_log else dt  # [B,1]
    fope = torch.cat([base, sin_feat.squeeze(1), cos_feat.squeeze(1)], dim=-1)  # [B,1+2M]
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
        fope_in_dim = 1 + 2 * fope_m

        self.dt_mlp = nn.Sequential(
            nn.Linear(fope_in_dim, dt_embed_dim), nn.SiLU(),
            nn.Linear(dt_embed_dim, dt_embed_dim), nn.SiLU(),
        )
        self.film = nn.Conv2d(d_model + dt_embed_dim, 2 * d_model, kernel_size=1)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(d_model, d_model // 4, 1), nn.SiLU(),
            nn.Conv2d(d_model // 4, d_model, 1), nn.Sigmoid()
        )

    def forward(self, X_space: torch.Tensor, dt: torch.Tensor):
        B, D, H, W = X_space.shape
        fope = dt_fope(dt, self.fope_m, self.fope_min, self.fope_max, self.fope_use_log)
        dt_emb_map = self.dt_mlp(fope).view(B, -1, 1, 1).expand(-1, -1, H, W)  # [B,E,H,W]

        film_in = torch.cat([X_space, dt_emb_map], dim=1)
        scale, shift = torch.chunk(self.film(film_in), 2, dim=1)
        X = (1.0 + torch.tanh(scale)) * X_space + shift

        w = self.se(X)
        Z_dt = X * w
        return Z_dt

    def embed_dt(self, dt: torch.Tensor):
        fope = dt_fope(dt, self.fope_m, self.fope_min, self.fope_max, self.fope_use_log)
        return self.dt_mlp(fope)  # [B,E]


# -------------------------------
# 轻量 Dual-Attention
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
        return torch.sigmoid(self.conv(x_cat))

class ChannelAttention(nn.Module):
    def __init__(self, channels: int, ratio: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // ratio, 1), nn.SiLU(),
            nn.Conv2d(channels // ratio, channels, 1), nn.Sigmoid()
        )
    def forward(self, x: torch.Tensor):
        return self.net(x)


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
        Ztok = Zp.view(B, D, N).transpose(1, 2)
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

        fope = dt_fope(dt, self.fope_m, self.fope_min, self.fope_max, self.fope_use_log)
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
# 主模型：一次 FNO + 历史帧轻编码 + 矢量化金字塔 + 降维GRU + 上采样 + Δt调制 + STF + ψ(Δt)
# -------------------------------
class DTTransOp(nn.Module):
    def __init__(self,
                 n_modes=(16,16),
                 hidden_channels=64,
                 d_model=128,
                 use_cross_attn=False,
                 t_heads=4,
                 patch_size=4,
                 fope_m: int = 8, fope_min: float = 1.0, fope_max: float = 64.0, fope_use_log: bool = True,
                 gru_c_small: int = 128  # ⭐ 新增：GRU工作通道（建议 96/128/192/256）
                 ):
        super().__init__()
        self.d_model = d_model
        self.gru_c_small = gru_c_small

        # —— dt_fope 调用参数
        self.fope_args_dtfope = dict(
            num_frequencies=fope_m,
            min_freq=fope_min,
            max_freq=fope_max,
            use_log=fope_use_log,
        )
        # —— 直传
        self.fope_m = fope_m
        self.fope_min = fope_min
        self.fope_max = fope_max
        self.fope_use_log = fope_use_log

        # 空间干路（最后一帧）
        self.fno = FNO(n_modes=n_modes, hidden_channels=hidden_channels,
                       in_channels=3, out_channels=hidden_channels)
        self.enc_fno = nn.Conv2d(hidden_channels, d_model, kernel_size=1)

        # 历史帧轻编码
        self.raw_enc = nn.Sequential(
            nn.Conv2d(3, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, d_model, kernel_size=1),
        )

        # Δt 调制器（共享 dt MLP）
        self.dt_mod = DeltaTModulator(
            d_model=d_model, dt_embed_dim=64,
            fope_m=self.fope_m, fope_min=self.fope_min,
            fope_max=self.fope_max, fope_use_log=self.fope_use_log
        )

        # 金字塔：64->32->16->8（D->2D->4D），全矢量化实现
        self.temb = PatchEmbed2D(in_ch=d_model, embed_dim=d_model, patch=2)
        self.mer1 = PatchMerging2D(in_dim=d_model)
        self.mer2 = PatchMerging2D(in_dim=d_model*2)

        # ⭐ GRU 前后 1×1 投影：4D ↔ C_small
        self.pre_gru_proj  = nn.Conv2d(d_model*4, gru_c_small, kernel_size=1)   # 4D -> C_small
        self.post_gru_proj = nn.Conv2d(gru_c_small, d_model*4, kernel_size=1)   # C_small -> 4D

        # 低分辨率 GRU（在 8×8，通道=C_small）
        self.gru_small = ConvGRU2D_DeltaT(channels=gru_c_small, dt_embed_dim=64)

        # 逐级上采样回 64×64, C=D
        self.exp1 = PatchExpand2D(in_dim=d_model*4, out_dim=d_model*2)  # 8->16 : 4D->2D
        self.exp2 = PatchExpand2D(in_dim=d_model*2, out_dim=d_model)    # 16->32: 2D->D
        self.up_final = nn.Sequential(                                  # 32->64
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(d_model, d_model, kernel_size=1)
        )

        # STF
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
        # —— 一层 CT-MHA-Lite（做在高分辨 64x64 上，解码前）
        self.ct_mha = CTMHALite(dim=d_model, n_heads=4, dt_dim=64)


        # ψ(Δt)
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
        hist_xy: [B, W, 3, H, W]  (W=window_size, 最后一帧是当前 t)
        dt     : [B, 1]
        """
        B, Wn, C, H, W = hist_xy.shape
        device = hist_xy.device
        self._ensure_stf(H, W, device)

        # A) 最后一帧走 FNO
        x_last = hist_xy[:, -1, ...]                      # [B,3,H,W]
        z_last = self.enc_fno(self.fno(x_last))           # [B,D,H,W]

        # B) 历史帧轻编码（矢量化）
        if Wn > 1:
            x_hist = hist_xy[:, :-1, ...]                 # [B,W-1,3,H,W]
            x_flat = x_hist.reshape(B*(Wn-1), C, H, W)
            z_hist = self.raw_enc(x_flat).reshape(B, Wn-1, self.d_model, H, W)
            X_seq_hr = torch.cat([z_hist, z_last.unsqueeze(1)], dim=1)   # [B,W,D,H,W]
        else:
            X_seq_hr = z_last.unsqueeze(1)                                # [B,1,D,H,W]

        # C) 金字塔降到 8×8（全矢量化：把时间维并到 batch）
        BW, D = B*Wn, self.d_model
        x = X_seq_hr.reshape(BW, D, H, W)           # [B*W,D,H,W]
        x = self.temb(x)                            # -> [B*W,D,32,32]
        x = self.mer1(x)                            # -> [B*W,2D,16,16]
        x = self.mer2(x)                            # -> [B*W,4D, 8, 8]
        X_seq_small = x.reshape(B, Wn, 4*D, 8, 8)   # [B,W,4D,8,8]

        # D) Δt 嵌入（向量）
        dt_emb = self.dt_mod.embed_dt(dt)           # [B,E]

        # E) ⭐ GRU 前降维：4D -> C_small（矢量化时间维）
        B_, W_, C4, h, w = X_seq_small.shape
        xs = X_seq_small.reshape(B_*W_, C4, h, w)                 # [B*W,4D,8,8]
        xs = self.pre_gru_proj(xs)                                # [B*W,Cs,8,8]
        X_seq_small_reduced = xs.reshape(B_, W_, self.gru_c_small, h, w)  # [B,W,Cs,8,8]

        # F) 低分辨 GRU 递推（在 C_small 上）
        H_dt_small = self.gru_small(X_seq_small_reduced, dt_emb)  # [B,Cs,8,8]

        # G) 升回 4D
        H_dt_small = self.post_gru_proj(H_dt_small)               # [B,4D,8,8]

        # H) 上采样回 64×64, C=D
        h_ = self.exp1(H_dt_small)                                # [B,2D,16,16]
        h_ = self.exp2(h_)                                        # [B, D,32,32]
        H_dt = self.up_final(h_)                                  # [B, D,64,64]

        # I) Δt 调制 + STF 融合
        Z_dt   = self.dt_mod(H_dt, dt)                            # [B,D,64,64]
        X_fused= self.stf(H_dt, Z_dt, dt)                         # [B,D,64,64]
        dt_vec = self.dt_mod.embed_dt(dt)             # [B, E=64]
        X_fused = X_fused + self.ct_mha(X_fused, dt_vec)
                

        # J) 解码 + ψ(Δt)
        h = self.dec(X_fused)                                     # [B,hidden,64,64]
        residual = self.out(h)                                    # [B,1,64,64]
        psi = self.psi(torch.log(dt.clamp_min(1e-6))).view(B,1,1,1)

        u_next = hist_xy[:, -1, 0:1, ...] + psi * residual
        return u_next
