# models/fno_gru_minimal.py
import torch
import torch.nn as nn
from neuralop.models import FNO


class ConvGRU2D(nn.Module):
    """
    最小版 2D ConvGRU（无 Δt 条件化、无额外门控）
    channels: GRU 隐状态通道数（建议先用 d_model 一致）
    """
    def __init__(self, channels: int):
        super().__init__()
        self.C = channels
        self.conv_x = nn.Conv2d(channels, 3 * channels, kernel_size=3, padding=1)
        self.conv_h = nn.Conv2d(channels, 3 * channels, kernel_size=3, padding=1)

    def _cell(self, x, h):
        gx = self.conv_x(x)
        gh = self.conv_h(h)
        i_r, i_z, i_n = torch.chunk(gx, 3, dim=1)
        h_r, h_z, h_n = torch.chunk(gh, 3, dim=1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        h_new = (1 - z) * n + z * h
        return h_new

    def forward(self, X_seq):  # X_seq: [B, W, C, H, W]
        B, Wn, C, H, W = X_seq.shape
        assert C == self.C
        h = torch.zeros(B, C, H, W, device=X_seq.device, dtype=X_seq.dtype)
        for t in range(Wn):
            h = self._cell(X_seq[:, t], h)
        return h  # [B,C,H,W]


class DTTransOp(nn.Module):
    """
    最小实现：FNO（逐帧编码） + ConvGRU2D（时间聚合） + 1×1 解码
    - 无 Swin / 无 FoPE / 无 FiLM / 无 STF / 无 psi
    - forward(hist_xy, dt) 中的 dt 会被忽略（为后续扩展预留接口）
    参数：
      n_modes, hidden_channels: FNO 的配置
      d_model: 编码后的通道数（也是 GRU 的通道数）
      c_small: 若不为 None，则在 GRU 前后做 1×1 降/升维（如 128）；默认 None=不用降维（最稳）
    """
    def __init__(self,
                 n_modes=(16, 16),
                 hidden_channels=64,
                 d_model=128,
                 c_small: int = None):
        super().__init__()
        self.d_model = d_model
        self.c_small = c_small  # None 表示不用降维（推荐起步）

        # FNO：空间编码（逐帧）
        self.fno = FNO(n_modes=n_modes, hidden_channels=hidden_channels,
                       in_channels=3, out_channels=hidden_channels)
        self.enc = nn.Conv2d(hidden_channels, d_model, kernel_size=1)

        # 历史中每帧的“轻编码”（和最后一帧同路，确保分布一致）
        # 最简单：直接用同一条 FNO+enc；若想更快可把历史帧改成 1×1，但起步建议保持一致最稳

        # GRU（可选降维）
        if c_small is None:
            self.pre_gru = nn.Identity()
            self.post_gru = nn.Identity()
            gru_channels = d_model
        else:
            self.pre_gru = nn.Conv2d(d_model, c_small, kernel_size=1)
            self.post_gru = nn.Conv2d(c_small, d_model, kernel_size=1)
            gru_channels = c_small

        self.gru = ConvGRU2D(channels=gru_channels)

        # 解码到单通道 u
        self.dec = nn.Sequential(
            nn.Conv2d(d_model, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1)
        )

        # —— 初始化：尽量“温和”，便于 Δt=1 稳定收敛
        for m in self.dec:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1.0)
                nn.init.zeros_(m.bias)

    def encode_frame(self, x3):  # x3: [B,3,H,W]
        f = self.fno(x3)         # [B,hidden,H,W]
        z = self.enc(f)          # [B,D,H,W]
        return z

    def forward(self, hist_xy: torch.Tensor, dt: torch.Tensor = None):
        """
        hist_xy: [B, W, 3, H, W]  (最后一帧为当前 t)
        dt     : [B, 1]  (本最小版不使用，仅保留接口)
        """
        B, Wn, C, H, W = hist_xy.shape

        # 逐帧编码（与“最后一帧”一致的 FNO 路，保证分布一致）
        feats = []
        for t in range(Wn):
            z_t = self.encode_frame(hist_xy[:, t, ...])  # [B,D,H,W]
            feats.append(z_t)
        X_seq = torch.stack(feats, dim=1)                 # [B,W,D,H,W]

        # （可选）在 GRU 前降维
        if self.c_small is None:
            X_seq_in = X_seq
        else:
            B_, W_, D_, H_, W__ = X_seq.shape
            X_flat = X_seq.reshape(B_*W_, D_, H_, W__)
            X_flat = self.pre_gru(X_flat)                 # [B*W,Cs,H,W]
            X_seq_in = X_flat.reshape(B_, W_, self.c_small, H_, W__)

        # 时间聚合
        H_t = self.gru(X_seq_in)                          # [B,Cg,H,W], Cg = D or Cs

        # （可选）升回 d_model
        if self.c_small is not None:
            H_t = self.post_gru(H_t)                      # [B,D,H,W]

        # 解码成残差/直接值（这里直接预测下一步 u；如要做残差，加上 u_t 即可）
        out = self.dec(H_t)                               # [B,1,H,W]
        return out
