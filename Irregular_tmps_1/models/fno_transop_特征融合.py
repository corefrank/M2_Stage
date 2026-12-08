# models/dt_transop.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from neuralop.models import FNO  # 你现有工程已在用

# ------------------------------------------------------------
# 小工具：频率半径网格，用于频谱门控（归一化到 [0,1]）
# ------------------------------------------------------------
def make_r_grid(H: int, W: int, device: torch.device):
    ky = torch.fft.fftfreq(H, d=1.0).to(device).view(H, 1)   # [H,1]
    kx = torch.fft.fftfreq(W, d=1.0).to(device).view(1, W)   # [1,W]
    r = torch.sqrt(kx**2 + ky**2)                            # [H,W]
    r = r / (r.max() + 1e-8)
    return r[None, None, ...]                                 # [1,1,H,W]

# ------------------------------------------------------------
# Δt 调制器：把标量 Δt 编码为通道级调制（FiLM + Channel-Attn）
# ------------------------------------------------------------
class DeltaTModulator(nn.Module):
    """
    输入:  X_space [B, D, H, W], dt [B,1]
    输出:  Z_dt    [B, D, H, W]  (时间调制后的特征)
    机制:  dt -> embedding -> 生成 per-channel 的 scale / shift，
          再做一次轻量的 channel-attention（SE风格）。
    """
    def __init__(self, d_model: int, dt_embed_dim: int = 64):
        super().__init__()
        self.dt_mlp = nn.Sequential(
            nn.Linear(1, dt_embed_dim), nn.SiLU(),
            nn.Linear(dt_embed_dim, dt_embed_dim), nn.SiLU(),
        )
        self.film = nn.Conv2d(d_model + dt_embed_dim, 2 * d_model, kernel_size=1)
        # 轻量 channel-attention（Squeeze-Excitation）
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),                   # -> [B,D,1,1]
            nn.Conv2d(d_model, d_model // 4, 1), nn.SiLU(),
            nn.Conv2d(d_model // 4, d_model, 1), nn.Sigmoid()
        )

    def forward(self, X_space: torch.Tensor, dt: torch.Tensor):
        B, D, H, W = X_space.shape
        # dt 编码（建议传 log(dt) 进来；若没处理，这里内部自行 log）
        dt_in  = torch.log(dt.clamp_min(1e-6))        # [B,1]
        dt_emb = self.dt_mlp(dt_in).view(B, -1, 1, 1) # [B,E,1,1]
        dt_emb = dt_emb.expand(-1, -1, H, W)          # match spatial

        film_in = torch.cat([X_space, dt_emb], dim=1) # [B,D+E,H,W]
        scale, shift = torch.chunk(self.film(film_in), 2, dim=1)  # [B,D,H,W]×2
        X = (1.0 + torch.tanh(scale)) * X_space + shift           # FiLM

        # Channel attention
        w = self.se(X)                                  # [B,D,1,1]
        Z_dt = X * w
        return Z_dt

# ------------------------------------------------------------
# 轻量 Dual-Attention（空间 + 通道）用于融合前后稳定
# ------------------------------------------------------------
class SpatialAttention(nn.Module):
    # 基于通道统计生成空间注意力
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding)
    def forward(self, x: torch.Tensor):
        # x: [B,D,H,W]
        avg_out = torch.mean(x, dim=1, keepdim=True)           # [B,1,H,W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)         # [B,1,H,W]
        x_cat = torch.cat([avg_out, max_out], dim=1)           # [B,2,H,W]
        att = torch.sigmoid(self.conv(x_cat))                  # [B,1,H,W]
        return att

class ChannelAttention(nn.Module):
    # SE风格的通道注意力
    def __init__(self, channels: int, ratio: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // ratio, 1), nn.SiLU(),
            nn.Conv2d(channels // ratio, channels, 1), nn.Sigmoid()
        )
    def forward(self, x: torch.Tensor):
        return self.net(x)  # [B,D,1,1]

# ------------------------------------------------------------
# 可选的（更强但更重）Cross-Attention（在低分辨patch上做）
# ------------------------------------------------------------
class PatchCrossAttention(nn.Module):
    """
    在降采样后的 tokens 上做 cross-attention: Q=X_space, K/V=Z_dt
    为节省显存，先做 avg pool (patch_size)，注意力输出再上采样回原分辨率。
    """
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
        # Xs, Zt: [B, D, H, W]
        B, D, H, W = Xs.shape
        p = self.patch
        Hp, Wp = H // p, W // p
        # 平均池化到 patch tokens
        Xp = F.adaptive_avg_pool2d(Xs, (Hp, Wp))  # [B,D,Hp,Wp]
        Zp = F.adaptive_avg_pool2d(Zt, (Hp, Wp))  # [B,D,Hp,Wp]
        # 展成 [B, N, D]
        N = Hp * Wp
        Xtok = Xp.view(B, D, N).transpose(1, 2)   # [B,N,D]
        Ztok = Zp.view(B, D, N).transpose(1, 2)   # [B,N,D]

        q = self.q(Xtok).view(B, N, self.h, self.dk).transpose(1, 2)  # [B,h,N,dk]
        k = self.k(Ztok).view(B, N, self.h, self.dk).transpose(1, 2)  # [B,h,N,dk]
        v = self.v(Ztok).view(B, N, self.h, self.dk).transpose(1, 2)  # [B,h,N,dk]
        att = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dk)  # [B,h,N,N]
        att = torch.softmax(att, dim=-1)
        out = torch.matmul(att, v)                                      # [B,h,N,dk]
        out = out.transpose(1, 2).contiguous().view(B, N, D)            # [B,N,D]
        out = self.o(out)                                               # [B,N,D]
        # 回到 [B,D,H,W]
        out = out.transpose(1, 2).contiguous().view(B, D, Hp, Wp)
        out_up = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
        return out_up  # [B,D,H,W]

# ------------------------------------------------------------
# STF 融合层：Δt 条件化的 频谱门控 + Dual-Attn (+ 可选 Cross-Attn)
# ------------------------------------------------------------
class STFusion(nn.Module):
    """
    输入:
      X_space: [B, D, H, W]
      Z_dt   : [B, D, H, W]  (来自 Δt 调制器)
      dt     : [B, 1]
    输出:
      X_fused: [B, D, H, W]
    组成:
      1) Δt → 低/高频软门控 (频谱分层)
      2) Dual-Attention: 通道/空间注意力（轻量）
      3) (可选) Patch Cross-Attention (Xs←Zt)
    """
    def __init__(self, d_model: int, H: int, W: int, dt_embed_dim: int = 64,
                 use_cross_attn: bool = False, n_heads: int = 4, patch_size: int = 4):
        super().__init__()
        self.D, self.H, self.W = d_model, H, W
        self.register_buffer("r_grid", make_r_grid(H, W, device=torch.device("cpu")), persistent=False)

        self.dt_mlp = nn.Sequential(
            nn.Linear(1, dt_embed_dim), nn.SiLU(),
            nn.Linear(dt_embed_dim, dt_embed_dim), nn.SiLU(),
        )
        # Δt -> (tau, eps) & (g_low, g_high)
        self.dt_to_thresh = nn.Linear(dt_embed_dim, 2)
        self.dt_to_gains  = nn.Linear(dt_embed_dim, 2)

        # Dual-Attention
        self.chan_attn = ChannelAttention(d_model, ratio=4)
        self.spa_attn  = SpatialAttention(kernel_size=7)

        # 可选 Cross-Attn（在 4x4 patch 上）
        self.use_cross = use_cross_attn
        if use_cross_attn:
            self.xattn = PatchCrossAttention(d_model, n_heads=n_heads, patch_size=patch_size)

        # 融合后的 1x1 refine
        self.refine = nn.Sequential(
            nn.Conv2d(d_model, d_model, 1), nn.SiLU(),
            nn.Conv2d(d_model, d_model, 1)
        )

    def forward(self, X_space: torch.Tensor, Z_dt: torch.Tensor, dt: torch.Tensor):
        """
        频谱门控: 根据 Δt 学到 (tau, eps, g_low, g_high)
        """
        B, D, H, W = X_space.shape
        device = X_space.device
        if self.r_grid.device != device or self.r_grid.shape[-2:] != (H, W):
            # 确保 r_grid 在正确设备和大小
            r = make_r_grid(H, W, device)
            self.r_grid = r

        dt_in  = torch.log(dt.clamp_min(1e-6))              # [B,1]
        dt_emb = self.dt_mlp(dt_in)                         # [B,E]
        tau_eps = self.dt_to_thresh(dt_emb)                 # [B,2]
        gains   = self.dt_to_gains(dt_emb)                  # [B,2]

        tau = tau_eps[:, :1].tanh() * 0.9 + 0.05            # (0.05, 0.95)
        eps = tau_eps[:, 1:2].sigmoid() * 0.2 + 0.05        # (0.05, 0.25)
        g_low  = gains[:, :1].sigmoid() * 1.5               # (0,1.5)
        g_high = gains[:, 1:2].sigmoid() * 1.0              # (0,1.0)

        r = self.r_grid.to(device)                          # [1,1,H,W]
        M_low  = torch.sigmoid((tau.view(B,1,1,1) - r) / (eps.view(B,1,1,1)))
        M_high = 1.0 - M_low

        # 频谱软门控（在特征图上逐元素近似）
        Xg = g_low.view(B,1,1,1) * M_low * X_space + g_high.view(B,1,1,1) * M_high * X_space

        # Dual-Attention（通道 + 空间）
        c_w = self.chan_attn(Xg)          # [B,D,1,1]
        s_w = self.spa_attn(Z_dt)         # [B,1,H,W]
        Xd  = Xg * c_w
        Zd  = Z_dt * s_w

        # 可选 Cross-Attn（在降采样tokens上做，输出再上采样）
        if self.use_cross:
            Zx = self.xattn(Xd, Zd)       # [B,D,H,W]
        else:
            # 无 cross 时，简单 1x1 混合
            Zx = Xd + Zd

        X_fused = self.refine(Zx) + X_space  # 残差稳定
        return X_fused

# ------------------------------------------------------------
# 主模型：FNO 干路 + Δt 调制器 + STF 融合 + ψ(Δt) 残差步进
# ------------------------------------------------------------
class DTTransOp(nn.Module):
    """
    输入:
      hist_xy: [B, W, 3, H, W]  (我们仅用最后一帧 u_t；X,Y 可来自最后帧的通道)
      dt     : [B, 1]
    输出:
      u_{t+Δt}: [B, 1, H, W]
    """
    def __init__(self,
                 n_modes=(16,16),
                 hidden_channels=64,
                 d_model=128,
                 use_cross_attn=False,
                 t_heads=4,
                 patch_size=4):
        super().__init__()
        self.d_model = d_model

        # 空间干路：FNO + 1x1
        self.fno = FNO(n_modes=n_modes, hidden_channels=hidden_channels,
                       in_channels=3, out_channels=hidden_channels)
        self.enc = nn.Conv2d(hidden_channels, d_model, kernel_size=1)

        # Δt 调制器（替代“时间序列 Transformer”）
        self.dt_mod = DeltaTModulator(d_model=d_model, dt_embed_dim=64)

        # STF 融合（频谱门控 + Dual-Attn + 可选 Cross-Attn）
        # H/W 在 forward 首次运行时根据输入动态创建 r_grid（已在 STF 内处理）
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

        # ψ(Δt) 残差步进（初始化让 ψ≈1）
        self.psi = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 1))
        with torch.no_grad():
            self.psi[-1].weight.zero_()
            self.psi[-1].bias.fill_(1.0)

    def _ensure_stf(self, H, W, device):
        if self.stf is None:
            self.stf = STFusion(
                d_model=self.d_model, H=H, W=W, dt_embed_dim=64,
                use_cross_attn=self.use_cross, n_heads=self.t_heads, patch_size=self.patch
            ).to(device)

    def forward(self, hist_xy: torch.Tensor, dt: torch.Tensor):
        """
        hist_xy: [B, W, 3, H, W]  — 仅用最后一帧做一步推进（去掉“时间序列记忆”）
        dt     : [B, 1]
        """
        B, Wn, C, H, W = hist_xy.shape
        device = hist_xy.device
        self._ensure_stf(H, W, device)

        # 取最后一帧 (u_t, X, Y)
        x_last = hist_xy[:, -1, ...]                 # [B,3,H,W]

        # 空间特征
        f = self.fno(x_last)                         # [B,hidden,H,W]
        X_space = self.enc(f)                        # [B,D,H,W]

        # Δt 调制后的时间特征（不是序列记忆，而是生成调制）
        Z_dt = self.dt_mod(X_space, dt)              # [B,D,H,W]

        # STF 融合（Δt 条件化的谱-时融合）
        X_fused = self.stf(X_space, Z_dt, dt)        # [B,D,H,W]

        # 解码 → 残差
        h = self.dec(X_fused)                        # [B,hidden,H,W]
        residual = self.out(h)                       # [B,1,H,W]

        # ψ(Δt) 一步残差步进
        psi = self.psi(torch.log(dt.clamp_min(1e-6))).view(B,1,1,1)
        u_t = x_last[:, 0:1, ...]                    # 取最后帧的 u_t
        u_next = u_t + psi * residual
        return u_next
