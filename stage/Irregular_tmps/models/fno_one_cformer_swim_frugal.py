# models/fno_pyramid_ctmha.py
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


# ---------- 连续时间注意力（Lite）：替换 GRU ----------
class CTMHAlite2D(nn.Module):
    """
    连续时间多头注意力（简化版）
    输入:
      X_seq_small: [B, W, C, h, w]   低分辨时序特征
      dt_seq:      [B, W]            每帧相对“当前帧(最后一帧)”的时间差(>=0)，最后一项应为 0
    输出:
      H_t_small:   [B, C, h, w]      聚合后表示，对应当前帧
    做法:
      - 只对“当前帧(最后一帧)”的 N=h*w 个 query 做注意力
      - key/value 覆盖所有历史+当前帧的空间token
      - 在 logits 上加入 -alpha * Δt_key 惩罚；对 V 乘 e^{-lambda * Δt_key} 衰减
    """
    def __init__(self, channels: int, n_heads: int = 4):
        super().__init__()
        assert channels % n_heads == 0
        self.h = n_heads
        self.dk = channels // n_heads
        self.q = nn.Linear(channels, channels)
        self.k = nn.Linear(channels, channels)
        self.v = nn.Linear(channels, channels)
        self.o = nn.Linear(channels, channels)
        # 连续时间偏置/衰减系数（小初值 = 近恒等）
        self.alpha = nn.Parameter(torch.tensor(0.05))
        self.lmbda = nn.Parameter(torch.tensor(0.05))

    def forward(self, X_seq_small: torch.Tensor, dt_seq: torch.Tensor) -> torch.Tensor:
        # X_seq_small: [B,W,C,h,w], dt_seq: [B,W] (最后一项应为0)
        B, W, C, h, w = X_seq_small.shape
        N = h * w
        # 组织 token: 先 [B, W, N, C]
        X = X_seq_small.permute(0,1,3,4,2).contiguous().view(B, W, N, C)
        # 取全部 K/V 的 tokens: [B, T, C], T = W*N
        X_tok = X.reshape(B, W*N, C)

        # Query 仅取“最后一帧”的 N 个 tokens
        Q_last = X[:, -1, :, :].contiguous().view(B, N, C)         # [B, N, C]
        Q = self.q(Q_last).view(B, N, self.h, self.dk).transpose(1, 2)  # [B,h,N,dk]

        K = self.k(X_tok).view(B, W*N, self.h, self.dk).transpose(1, 2)  # [B,h,T,dk]
        V = self.v(X_tok).view(B, W*N, self.h, self.dk).transpose(1, 2)  # [B,h,T,dk]

        # 注意力 logits（仅对最后一帧的 N 个 query）
        logits = torch.matmul(Q, K.transpose(-1, -2)) / (self.dk ** 0.5)  # [B,h,N,T]

        # 为每个 key token 准备 Δt_key: [B, T]
        # frame id for each token in [0..W-1], repeated N times
        t_id = torch.arange(W, device=X.device).view(W, 1).repeat(1, N).reshape(-1)  # [T]
        t_id = t_id.unsqueeze(0).expand(B, -1)                                       # [B,T]
        # dt_keys: [B,T]（每个key token相对当前帧的时间差）
        dt_keys = dt_seq.gather(1, t_id)  # [B,T]，要求 dt_seq[:,-1] == 0
        # 连续时间惩罚 & 衰减
        logits = logits - self.alpha * dt_keys.unsqueeze(1).unsqueeze(1)  # [B,h,N,T]
        
        decay = torch.exp(- self.lmbda * dt_keys.unsqueeze(1).unsqueeze(-1))   # [B,1,T,1]
        V = V * decay          

        att = torch.softmax(logits, dim=-1)         # [B,h,N,T]
        out = torch.matmul(att, V)                  # [B,h,N,dk]
        out = out.transpose(1, 2).contiguous().view(B, N, C)   # [B,N,C]
        out = self.o(out).view(B, N, C)

        # 回到 [B,C,h,w]
        out = out.view(B, h, w, C).permute(0, 3, 1, 2).contiguous()
        return out  # [B,C,h,w]


# ---------- 主模型：FNO(最后一帧) + 金字塔 -> CT-MHA-Lite -> 上采样 -> 残差 ----------
class DTTransOp(nn.Module):
    """
    FNO(最后一帧) + [可选]金字塔下采样 -> CT-MHA-Lite(连续时间注意力, c_small维) ->
    上采样回64 -> 残差输出: u_{t+Δt} = u_t + dec(H_t)
    """
    def __init__(self,
                 n_modes=(16,16),
                 hidden_channels=64,
                 d_model=128,
                 use_pyramid: bool = True,    # 是否启用金字塔
                 c_small: int = 128,          # 注意力工作通道
                 down_to: int = 16,           # 最低分辨：16或8
                 heads: int = 4               # 注意力头数
                 ):
        super().__init__()
        assert down_to in (16, 8)
        self.d_model = d_model
        self.use_pyramid = use_pyramid
        self.c_small = c_small
        self.down_to = down_to
        self.heads = heads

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
                in_ch_temporal = d_model*4
            else:
                self.mer2 = None
                in_ch_temporal = d_model*2
        else:
            self.emb = self.mer1 = self.mer2 = None
            in_ch_temporal = d_model

        # 注意力前后 1×1 投影（控制通道到 c_small）
        self.pre_temporal  = nn.Conv2d(in_ch_temporal, c_small, kernel_size=1)
        self.post_temporal = nn.Conv2d(c_small, d_model, kernel_size=1)

        # 连续时间注意力（Lite）
        self.temporal = CTMHAlite2D(channels=c_small, n_heads=heads)

        # 上采样回 64×64, 通道= D
        if use_pyramid:
            if down_to == 8:
                self.exp1 = PatchExpand2D(d_model, d_model//2)   # 8->16
                self.exp2 = PatchExpand2D(d_model//2, d_model//4)# 16->32
                self.up_final = nn.Sequential(                   # 32->64
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                    nn.Conv2d(d_model//4, d_model, kernel_size=1),
                    nn.InstanceNorm2d(d_model, affine=True)
                )
            else:  # 16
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

    @staticmethod
    def _build_dt_seq_equal_spacing(B: int, W: int, device):
        """
        生成等间隔时间差序列 dt_seq: [B,W]
        约定：最后一帧为 0，越往前 Δt 越大（例如 [3,2,1,0]）
        """
        base = torch.arange(W-1, -1, -1, device=device).float()  # [W], ex: W=4 -> [3,2,1,0]
        return base.unsqueeze(0).repeat(B, 1)  # [B,W]

    def forward(self, hist_xy: torch.Tensor, dt: torch.Tensor=None):
        """
        hist_xy: [B, W, 3, 64, 64]  (最后一帧为当前 t)
        dt     : [B, 1]  (本版本仅用于生成目标Δt的标签，时序注意力使用窗口内相对帧距;
                          若你有真实不规则时间戳，可在此替换 dt_seq 构造)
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

        # D) 注意力前 1×1 降到 c_small；构造 dt_seq（等间隔或替换为真实时间戳差）
        B_, W_, C_, h, w = x_small.shape
        xs = x_small.reshape(B_*W_, C_, h, w)
        xs = self.pre_temporal(xs)                            # [B*W,c_small,h,w]
        X_seq_small = xs.reshape(B_, W_, self.c_small, h, w)  # [B,W,c_small,h,w]

        # 若你有真实的帧时间戳 times: [B,W]（最后一帧时间 = t），可以这样构造：
        # dt_seq = (times[:, -1:].expand(-1,W) - times).abs()
        # 下面默认等间隔（窗口步长=1）：[W-1, ..., 1, 0]
        dt_seq = self._build_dt_seq_equal_spacing(B, Wn, device=hist_xy.device)  # [B,W]

        # E) 连续时间注意力（只聚合成“当前帧”的表示）
        H_t_small = self.temporal(X_seq_small, dt_seq)        # [B,c_small,h,w]

        # F) 升回 d_model 并上采样至 64×64
        H_t = self.post_temporal(H_t_small)                   # [B,D,h,w]
        if self.use_pyramid:
            if self.down_to == 8:
                H_t = self.exp1(H_t)                          # 8->16
                H_t = self.exp2(H_t)                          # 16->32
                H_t = self.up_final(H_t)                      # 32->64, D
            else:  # 16
                H_t = self.exp1(H_t)                          # 16->32
                H_t = self.up_final(H_t)                      # 32->64, D

        # G) 残差输出：u_{t+Δt} = u_t + dec(H_t)
        residual = self.dec(H_t)                               # [B,1,64,64]
        u_t = hist_xy[:, -1, 0:1, ...]
        return u_t + residual
