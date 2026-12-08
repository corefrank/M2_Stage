# models/fno_pyramid_gru.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from neuralop.models import FNO


# ---------- Swin风格：仅“分辨率金字塔”（无窗口注意力） ----------
class PatchEmbed2D(nn.Module):
    # [B,C,H,W] -> [B,D,H/2,W/2]
    def __init__(self, in_ch: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=2, stride=2, padding=0)
        self.norm = nn.InstanceNorm2d(embed_dim, affine=True)
    def forward(self, x):
        return self.norm(self.proj(x))

class PatchMerging2D(nn.Module):
    # [B,C,H,W] -> [B,2C,H/2,W/2]
    def __init__(self, in_dim: int):
        super().__init__()
        self.reduction = nn.Conv2d(in_dim*4, in_dim*2, kernel_size=1)
        self.norm = nn.InstanceNorm2d(in_dim*4, affine=True)
    def forward(self, x):
        B,C,H,W = x.shape
        assert H % 2 == 0 and W % 2 == 0
        x0 = x[:, :, 0::2, 0::2]
        x1 = x[:, :, 0::2, 1::2]
        x2 = x[:, :, 1::2, 0::2]
        x3 = x[:, :, 1::2, 1::2]
        x_cat = torch.cat([x0,x1,x2,x3], dim=1)    # [B,4C,H/2,W/2]
        x_cat = self.norm(x_cat)
        return self.reduction(x_cat)               # [B,2C,H/2,W/2]

class PatchExpand2D(nn.Module):
    # [B,C,H,W] -> [B,out_dim,2H,2W]
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(in_dim, out_dim*4, kernel_size=1)
        self.shuffle = nn.PixelShuffle(2)
        self.norm = nn.InstanceNorm2d(out_dim, affine=True)
    def forward(self, x):
        x = self.proj(x)          # [B,4*out_dim,H,W]
        x = self.shuffle(x)       # [B,out_dim,2H,2W]
        return self.norm(x)


# ---------- 2D ConvGRU（无 Δt 条件化） ----------
class ConvGRU2D(nn.Module):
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
        return (1 - z) * n + z * h
    def forward(self, X_seq):   # [B,W,C,H,W]
        B, Wn, C, H, W = X_seq.shape
        h = torch.zeros(B, C, H, W, device=X_seq.device, dtype=X_seq.dtype)
        for t in range(Wn):
            h = self._cell(X_seq[:, t], h)
        return h


# ---------- 主模型 ----------
class DTTransOp(nn.Module):
    """
    FNO(最后一帧) + [可选]金字塔下采样 -> 低分辨GRU(c_small) -> 上采样回64 -> 残差输出
    - 无 Δt 条件化 / 无窗口注意力 / 无 STF，先把速度与稳定性打牢
    - residual 输出: u_{t+Δt} = u_t + dec(H_t)
    """
    def __init__(self,
                 n_modes=(16,16),
                 hidden_channels=64,
                 d_model=128,
                 use_pyramid: bool = True,   # 是否启用金字塔
                 c_small: int = 128,         #  GRU工作通道
                 down_to: int = 16           # 最低分辨：16或8
                 ):
        super().__init__()
        assert down_to in (16, 8)
        self.d_model = d_model
        self.use_pyramid = use_pyramid
        self.c_small = c_small
        self.down_to = down_to

        # FNO 编最后一帧
        self.fno = FNO(n_modes=n_modes, hidden_channels=hidden_channels,
                       in_channels=3, out_channels=hidden_channels)
        self.enc = nn.Conv2d(hidden_channels, d_model, kernel_size=1)

        # 历史帧轻编码（与最后一帧分布对齐；为省算力用 1x1 代替 FNO）
        self.hist_enc = nn.Sequential(
            nn.Conv2d(3, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, d_model, kernel_size=1),
        )

        # 金字塔（64->32->16 或 ->8），完全矢量化处理时间维
        if use_pyramid:
            self.emb = PatchEmbed2D(d_model, d_model)     # 64->32
            self.mer1 = PatchMerging2D(d_model)           # 32->16 (通道 D->2D)
            if down_to == 8:
                self.mer2 = PatchMerging2D(d_model*2)     # 16->8 (2D->4D)
                in_ch_gru = d_model*4
            else:
                self.mer2 = None
                in_ch_gru = d_model*2
        else:
            self.emb = self.mer1 = self.mer2 = None
            in_ch_gru = d_model

        # GRU 前后 1×1 投影（控制通道到 c_small）
        self.pre_gru  = nn.Conv2d(in_ch_gru, c_small, kernel_size=1)
        self.post_gru = nn.Conv2d(c_small, d_model, kernel_size=1)
        self.gru = ConvGRU2D(channels=c_small)

        # 上采样回 64×64, 通道= D
        if use_pyramid:
            if down_to == 8:
                self.exp1 = PatchExpand2D(d_model, d_model//2)  # 8->16:  D   -> D/2
                self.exp2 = PatchExpand2D(d_model//2, d_model//4) # 16->32: D/2 -> D/4
                self.up_final = nn.Sequential(                   # 32->64
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                    nn.Conv2d(d_model//4, d_model, kernel_size=1),
                    nn.InstanceNorm2d(d_model, affine=True)
                )
            else:  # down_to==16
                self.exp1 = PatchExpand2D(d_model, d_model//2)   # 16->32
                self.up_final = nn.Sequential(                   # 32->64
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                    nn.Conv2d(d_model//2, d_model, kernel_size=1),
                    nn.InstanceNorm2d(d_model, affine=True)
                )
        else:
            self.exp1 = self.exp2 = self.up_final = nn.Identity()

        # 解码到残差；初始化成“温和”
        self.dec = nn.Sequential(
            nn.Conv2d(d_model, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1)
        )
        for m in self.dec:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1.0)
                nn.init.zeros_(m.bias)

    def encode_last(self, x_last3):   # [B,3,64,64]
        return self.enc(self.fno(x_last3))  # [B,D,64,64]

    def encode_hist(self, x3):        # [B,3,64,64]
        return self.hist_enc(x3)      # [B,D,64,64]

    def forward(self, hist_xy: torch.Tensor, dt: torch.Tensor=None):
        """
        hist_xy: [B, W, 3, 64, 64]  (最后一帧为当前 t；dt 在此最简版中未使用)
        """
        B, Wn, C, H, W = hist_xy.shape

        # A) 最后一帧走 FNO，得到 z_last
        z_last = self.encode_last(hist_xy[:, -1, ...])      # [B,D,64,64]

        # B) 历史帧轻编码 + 与 z_last 合并成时序特征
        if Wn > 1:
            x_hist = hist_xy[:, :-1, ...]                   # [B,W-1,3,64,64]
            x_flat = x_hist.reshape(B*(Wn-1), 3, H, W)
            z_hist = self.encode_hist(x_flat).reshape(B, Wn-1, self.d_model, H, W)
            X_seq = torch.cat([z_hist, z_last.unsqueeze(1)], dim=1)  # [B,W,D,64,64]
        else:
            X_seq = z_last.unsqueeze(1)                                   # [B,1,D,64,64]

        # C) 金字塔降采样（矢量化时间维）
        BW = B * Wn
        x = X_seq.reshape(BW, self.d_model, H, W)             # [B*W,D,64,64]
        if self.use_pyramid:
            x = self.emb(x)                                   # -> [B*W,D,32,32]
            x = self.mer1(x)                                  # -> [B*W,2D,16,16]
            if self.down_to == 8:
                x = self.mer2(x)                              # -> [B*W,4D,8,8]
        x_small = x.reshape(B, Wn, x.shape[1], x.shape[2], x.shape[3])  # [B,W,Cs,h,w]

        # D) GRU 前 1×1 降到 c_small；时间聚合
        B_, W_, C_, h, w = x_small.shape
        xs = x_small.reshape(B_*W_, C_, h, w)
        xs = self.pre_gru(xs)                                 # [B*W,c_small,h,w]
        X_seq_small = xs.reshape(B_, W_, self.c_small, h, w)  # [B,W,c_small,h,w]
        H_t_small = self.gru(X_seq_small)                     # [B,c_small,h,w]

        # E) 升回 d_model 并上采样至 64×64
        H_t = self.post_gru(H_t_small)                        # [B,D,h,w]
        if self.use_pyramid:
            if self.down_to == 8:
                H_t = self.exp1(H_t)                          # 8->16
                H_t = self.exp2(H_t)                          # 16->32
                H_t = self.up_final(H_t)                      # 32->64, D
            else:  # 16
                H_t = self.exp1(H_t)                          # 16->32
                H_t = self.up_final(H_t)                      # 32->64, D

        # F) 残差输出：u_{t+Δt} = u_t + dec(H_t)
        residual = self.dec(H_t)                               # [B,1,64,64]
        u_t = hist_xy[:, -1, 0:1, ...]
        return u_t + residual
