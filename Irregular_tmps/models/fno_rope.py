# dt_phase_fno.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from neuralop.models import FNO

# ---------- 工具：频率半径/扇区（只需要半径即可） ----------
def make_radial_bins(H, W, bins, device):
    # 归一化的半径 r in [0,1]
    ky = torch.fft.fftfreq(H, d=1.0).to(device).view(H, 1)
    kx = torch.fft.rfftfreq(W, d=1.0).to(device).view(1, W//2 + 1)  # rfft2 的列数
    r = torch.sqrt(kx**2 + ky**2)
    r = r / (r.max() + 1e-8)  # [H, W//2+1]
    # 离散到 bins
    edges = torch.linspace(0.0, 1.0 + 1e-6, bins + 1, device=device)
    bin_id = torch.bucketize(r, edges) - 1  # [H, W//2+1] ∈ [0, bins-1]
    bin_id = bin_id.clamp(0, bins - 1)
    return r, bin_id

# ---------- 可学习的 Δt-谱乘子（幅度衰减 + 相位旋转） ----------
class SpectralDTMultiplier2D(nn.Module):
    """
    学习 ν(r) 与 ω(r) 的分桶参数（对半径 r 分桶），
    然后构造：W(k, dt) = exp( - nu(r) * dt ) * exp( i * omega(r) * dt )
    可通过 enable_* 开关控制是否使用幅度/相位两部分。
    """
    def __init__(self, H, W, bins=16, enable_amplitude=True, enable_phase=True):
        super().__init__()
        self.H, self.W = H, W
        self.bins = bins
        self.enable_amplitude = enable_amplitude
        self.enable_phase = enable_phase

        # 原始可学习参数（对每个半径 bin）
        # raw_nu 经过 softplus 保证 >= 0，避免发散；omega 可正可负
        self.raw_nu   = nn.Parameter(torch.zeros(bins))     # 初始化为 0（无衰减）
        self.raw_omg  = nn.Parameter(torch.zeros(bins))     # 初始化为 0（无相位旋转）

        self.r = None
        self.bin_id = None

    @torch.no_grad()
    def _ensure_grids(self, device):
        if (self.r is None) or (self.r.device != device):
            r, bin_id = make_radial_bins(self.H, self.W, self.bins, device)
            self.register_buffer("r", r, persistent=False)
            self.register_buffer("bin_id", bin_id, persistent=False)

    def forward(self, u_t: torch.Tensor, dt: torch.Tensor):
        """
        u_t: [B, 1, H, W]  实值场
        dt : [B, 1] 或 [B, 1, 1, 1]
        返回 u_lin: [B, 1, H, W]  经过 Δt-aware 频域传播后的线性部分
        """
        B, C, H, W = u_t.shape
        assert C == 1, "只对 u 通道做谱传播，请传入 [B,1,H,W]"

        self._ensure_grids(u_t.device)

        # rFFT2 -> 复谱 [B, 1, H, W//2+1]
        U = torch.fft.rfft2(u_t, norm="ortho")  # complex64/128

        # 取各 bin 对应的参数
        nu   = F.softplus(self.raw_nu)[self.bin_id]   # [H, W//2+1]
        omega= self.raw_omg[self.bin_id]              # [H, W//2+1]

        # 广播到 batch
        if dt.dim() == 2:   # [B,1] -> [B,1,1,1]
            dt = dt.view(B, 1, 1, 1)
        elif dt.dim() == 4: # [B,1,1,1]
            pass
        else:
            raise ValueError("dt shape should be [B,1] or [B,1,1,1]")

        # 乘子构造：W = exp(-nu*dt) * exp(i*omega*dt)
        # 先做实部/虚部
        if self.enable_amplitude:
            mag = torch.exp(-nu.unsqueeze(0).unsqueeze(1) * dt)  # [B,1,H,W//2+1]
        else:
            mag = torch.ones((B,1,self.H,self.W//2+1), device=u_t.device, dtype=U.real.dtype)

        if self.enable_phase:
            phase = omega.unsqueeze(0).unsqueeze(1) * dt
            W_real = mag * torch.cos(phase)
            W_imag = mag * torch.sin(phase)
            W = torch.complex(W_real, W_imag)  # [B,1,H,W//2+1]
        else:
            # 只保留幅度衰减（或完全为 1）
            W = torch.complex(mag, torch.zeros_like(mag))

        # 频域乘上乘子
        U_prop = U * W

        # iFFT 回时域
        u_lin = torch.fft.irfft2(U_prop, s=(H, W), norm="ortho").real  # [B,1,H,W]
        return u_lin


# ---------- 包装 FNO：前置 Δt-aware 频域传播，再交给原 FNO ----------
class DTPhaseFNO(nn.Module):
    """
    用法：
        base_fno = FNO(n_modes=(16,16), hidden_channels=64, in_channels=3, out_channels=1)
        model = DTPhaseFNO(base_fno, H=64, W=64,
                           enable_amplitude=True, enable_phase=True,
                           combine_mode='replace')  # or 'residual'
        y = model(x, dt)

    x: [B, 3, H, W]，其中 3 = [u, X, Y]
    dt: [B,1] or [B,1,1,1]
    """
    def __init__(self,
                 base_fno: FNO,
                 H: int,
                 W: int,
                 bins: int = 16,
                 enable_amplitude: bool = True,
                 enable_phase: bool = True,
                 combine_mode: str = "replace"):
        super().__init__()
        assert isinstance(base_fno, FNO)
        assert combine_mode in ["replace", "residual"]

        self.base_fno = base_fno
        self.combine_mode = combine_mode

        self.spec_prop = SpectralDTMultiplier2D(
            H=H, W=W, bins=bins,
            enable_amplitude=enable_amplitude,
            enable_phase=enable_phase
        )

    def forward(self, x: torch.Tensor, dt: torch.Tensor):
        """
        x : [B, 3, H, W]  (u, X, Y)
        dt: [B,1] or [B,1,1,1]
        """
        u = x[:, :1]      # [B,1,H,W]
        xy = x[:, 1:3]    # [B,2,H,W]

        # 1) Δt-aware 线性谱传播 (amplitude decay + phase rotation)
        u_lin = self.spec_prop(u, dt)  # [B,1,H,W]

        if self.combine_mode == "replace":
            # 用 u_lin 替换 u_t，作为 FNO 的输入（保持你的监督目标不变）
            x_in = torch.cat([u_lin, xy], dim=1)   # [B,3,H,W]
            y = self.base_fno(x_in)               # 预测 u_{t+Δt}
            return y

        else:  # 'residual'：FNO 预测对 u_lin 的残差修正
            x_in = torch.cat([u_lin, xy], dim=1)
            res = self.base_fno(x_in)             # 预测 residual
            return u_lin + res
