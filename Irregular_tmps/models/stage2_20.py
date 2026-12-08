# stage2_spatial_downsample.py
from typing import Optional, Tuple, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

# 你的 ContiFormer（保持与你工程里一致的实现）
from models.contiformer import ContiFormer
# FNO（neuraloperator）
from neuralop.models import FNO


# -------------------------
#  抗混叠平均池化（可选）
# -------------------------
class AntiAliasPool(nn.Module):
    """
    轻量抗混叠池化：先做一个可学习/固定的低通滤波，再 AvgPool。
    默认用固定的 3x3 高斯核；也可设置 learnable=True 让核可学习。
    """
    def __init__(self, channels: int, stride: int, learnable: bool = False):
        super().__init__()
        self.stride = stride
        # 3x3 近似高斯核
        kernel = torch.tensor([[1., 2., 1.],
                               [2., 4., 2.],
                               [1., 2., 1.]]) / 16.0
        weight = kernel.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)  # depthwise
        self.blur = nn.Conv2d(
            channels, channels, kernel_size=3, stride=1, padding=1,
            groups=channels, bias=False
        )
        with torch.no_grad():
            self.blur.weight.copy_(weight)
        self.blur.weight.requires_grad_(learnable)
        self.avg = nn.AvgPool2d(kernel_size=stride, stride=stride)

    def forward(self, x):
        # x: [B, C, H, W]
        x = self.blur(x)
        x = self.avg(x)
        return x


# -------------------------
#  空间聚合模块
# -------------------------
class SpatialAggregator(nn.Module):
    """
    两种聚合模式：
      - mode="avg": 抗混叠 + AvgPool(stride=P)
      - mode="patch": Conv2d(stride=P, kernel=P) 作为 Patch-Embed（ViT 风格）
    输入:  z_t [B, C, H, W]
    输出:  z_t_ds [B, C', H', W']   （默认 C' == C；如需升维，可设置 out_channels）
    """
    def __init__(self,
                 in_channels: int,
                 out_channels: Optional[int] = None,
                 stride: int = 4,
                 mode: Literal["avg", "patch"] = "avg",
                 antialias: bool = True):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        self.mode = mode
        self.stride = stride

        if mode == "avg":
            self.pre = AntiAliasPool(in_channels, stride, learnable=False) if antialias else None
            # 不改变通道数
            self.post = None
            self.out_channels = in_channels
        elif mode == "patch":
            # ViT 风格：把每个 P×P patch 映到 out_channels
            self.proj = nn.Conv2d(in_channels, out_channels,
                                  kernel_size=stride, stride=stride, padding=0)
            self.out_channels = out_channels
        else:
            raise ValueError(f"Unknown aggregation mode: {mode}")

    def forward(self, z):
        B, C, H, W = z.shape
        assert H % self.stride == 0 and W % self.stride == 0, \
            f"Input size ({H},{W}) must be divisible by stride={self.stride}"
        if self.mode == "avg":
            if self.pre is not None:
                z = self.pre(z)                     # [B,C,H',W']
            else:
                z = F.avg_pool2d(z, self.stride)   # [B,C,H',W']
            return z
        else:
            return self.proj(z)                    # [B,C',H',W']


class UpsampleDecoder(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 96, out_channels: int = 1):
        super().__init__()
        self.up = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, out_channels, 3, padding=1),
        )

    def forward(self, z_lowres, size_hw):
        z = F.interpolate(z_lowres, size=size_hw, mode="bilinear", align_corners=False)
        z = self.up(z)                # 两个 3x3 提升表达
        z = self.refine(z)            # 再细化一次
        return z


# -------------------------
#  Stage-2 模型（空间聚合）
# -------------------------
class FNOContiFormerStage2_Spatial(nn.Module):
    """
    输入:
        x_seq: [B, T, C_in, H, W]  (例如 [u, x, y])
        t_seq: [B, T]              (建议做过归一化到[0,1])
    输出:
        u_pred: [B, T, 1, H, W]    (全序列重建)
    说明:
        - 逐帧过 FNO 得到空间 latent
        - 空间降采样/聚合 (stride=P) → [B, C_latent', H', W']
        - 把每个 (h',w') 位置当作一个 token，沿时间维送入 ContiFormer
        - 输出再还原到 [B,T,C_latent',H',W']，上采样并解码到 [B,T,1,H,W]
    """
    def __init__(self,
                 H: int, W: int,
                 C_in: int = 3,
                 C_latent: int = 64,
                 # FNO
                 fno_n_modes: Tuple[int, int] = (16, 16),
                 fno_hidden: int = 64,
                 # 聚合
                 agg_stride: int = 4,
                 agg_mode: Literal["avg", "patch"] = "avg",
                 agg_out_channels: Optional[int] = None,   # None 表示保持 C_latent
                 agg_antialias: bool = True,
                 # ContiFormer
                 conti_d_model: int = 64,
                 conti_d_inner: int = 256,
                 conti_n_layers: int = 4,
                 conti_n_head: int = 4,
                 conti_d_k: Optional[int] = None,
                 conti_d_v: Optional[int] = None,
                 conti_dropout: float = 0.1,
                 actfn_ode: str = "softplus",
                 layer_type_ode: str = "concat",
                 zero_init_ode: bool = True,
                 atol_ode: float = 1e-6,
                 rtol_ode: float = 1e-6,
                 method_ode: str = "rk4",
                 linear_type_ode: str = "inside",
                 regularize: bool = False,
                 approximate_method: str = "linear",
                 nlinspace: int = 3,
                 interpolate_ode: str = "linear",
                 itol_ode: float = 1e-2,
                 add_pe: bool = False,
                 normalize_before: bool = True,
                 max_length: int = 200,
                 # 解码
                 dec_hidden: int = 64,
                 # 训练策略
                 freeze_fno: bool = True):
        super().__init__()

        self.H, self.W = H, W
        self.P = agg_stride

        # ---------- 1) FNO 空间编码 ----------
        self.fno = FNO(
            n_modes=fno_n_modes,
            hidden_channels=fno_hidden,
            in_channels=C_in,
            out_channels=C_latent
        )
        if freeze_fno:
            for p in self.fno.parameters():
                p.requires_grad = False

        # ---------- 2) 空间聚合 ----------
        self.aggregator = SpatialAggregator(
            in_channels=C_latent,
            out_channels=agg_out_channels,
            stride=agg_stride,
            mode=agg_mode,
            antialias=agg_antialias
        )
        self.C_latent_out = self.aggregator.out_channels  # C'
        # 下采样后的空间尺寸
        assert H % agg_stride == 0 and W % agg_stride == 0
        self.Hd, self.Wd = H // agg_stride, W // agg_stride
        self.Ntokens = self.Hd * self.Wd

        # ---------- 3) ContiFormer 时间建模 ----------
        # 输入 token 维度 = C'，ContiFormer 的 d_model 可不同，前后做线性投影
        if conti_d_k is None:
            conti_d_k = conti_d_model // conti_n_head
        if conti_d_v is None:
            conti_d_v = conti_d_model // conti_n_head
        assert conti_d_model == conti_n_head * conti_d_k
        assert conti_d_model == conti_n_head * conti_d_v

        self.in_proj  = nn.Linear(self.C_latent_out, conti_d_model)
        self.conti    = ContiFormer(
            input_size=conti_d_model,   # 与实现对齐：若需要也可传 None 再自行投影
            d_model=conti_d_model,
            d_inner=conti_d_inner,
            n_layers=conti_n_layers,
            n_head=conti_n_head,
            d_k=conti_d_k,
            d_v=conti_d_v,
            dropout=conti_dropout,
            actfn_ode=actfn_ode,
            layer_type_ode=layer_type_ode,
            zero_init_ode=zero_init_ode,
            atol_ode=atol_ode,
            rtol_ode=rtol_ode,
            method_ode=method_ode,
            linear_type_ode=linear_type_ode,
            regularize=regularize,
            approximate_method=approximate_method,
            nlinspace=nlinspace,
            interpolate_ode=interpolate_ode,
            itol_ode=itol_ode,
            add_pe=add_pe,
            normalize_before=normalize_before,
            max_length=max_length,
        )
        self.out_proj = nn.Linear(conti_d_model, self.C_latent_out)

        # ---------- 4) 上采样解码 ----------
        self.decoder = UpsampleDecoder(in_channels=self.C_latent_out,
                                       hidden=dec_hidden, out_channels=1)

    # 可选：加载 Stage-1 FNO 权重
    def load_fno_checkpoint(self, path: str, key: Optional[str] = None, strict: bool = False):
        ckpt = torch.load(path, map_location="cpu")
        state = None
        if key is None:
            for k in ["model_state_dict", "backbone", "state_dict"]:
                if k in ckpt:
                    state = ckpt[k]
                    break
        else:
            state = ckpt[key]
        if state is None:
            state = ckpt
        missing, unexpected = self.fno.load_state_dict(state, strict=strict)
        if isinstance(missing, list) and len(missing) > 0:
            print(f"[FNO load] missing: {missing[:6]}{'...' if len(missing)>6 else ''}")
        if isinstance(unexpected, list) and len(unexpected) > 0:
            print(f"[FNO load] unexpected: {unexpected[:6]}{'...' if len(unexpected)>6 else ''}")

    # 可选：解冻 FNO（或只解冻末端层）
    def unfreeze_fno(self, last_only: bool = False):
        if not last_only:
            for p in self.fno.parameters():
                p.requires_grad = True
        else:
            for name, p in self.fno.named_parameters():
                if any(k in name for k in ["projection", "proj", "out", "conv"]):
                    p.requires_grad = True

    def forward(self, x_seq: torch.Tensor, t_seq: torch.Tensor) -> torch.Tensor:
        """
        x_seq: [B, T, C_in, H, W]
        t_seq: [B, T]               （建议已归一化到 [0,1]）
        return:
            u_pred: [B, T, 1, H, W] （全序列重建）
        """
        B, T, C_in, H, W = x_seq.shape
        assert H == self.H and W == self.W

        # (1) FNO 空间编码（向量化版本，无 for 循环）
        # x_seq: [B, T, C_in, H, W]
        B, T, C_in, H, W = x_seq.shape

        x_bt = x_seq.reshape(B * T, C_in, H, W)          # [B*T, C_in, H, W]
        z_bt = self.fno(x_bt)                            # [B*T, C_latent, H, W]
        z_bt = self.aggregator(z_bt)                     # [B*T, C', H', W']

        # 还原时间维
        z_seq = z_bt.view(B, T, self.C_latent_out, self.Hd, self.Wd)   # [B, T, C', H', W']


        # (3) 组装时间序列 token：每个 (h',w') 一条时间曲线
        B, T, C_, Hd, Wd = z_seq.shape
        z_seq = z_seq.permute(0, 3, 4, 1, 2).contiguous()         # [B, H', W', T, C']
        z_seq = z_seq.view(B, self.Ntokens, T, C_)                # [B, N', T, C']
        X = z_seq.view(B * self.Ntokens, T, C_)                   # [B*N', T, C']

        # (4) 时间建模（ContiFormer）
        X = self.in_proj(X)                                       # [B*N', T, d_model]
        t = t_seq.repeat_interleave(self.Ntokens, dim=0).contiguous()  # [B*N', T]
        H_seq, _ = self.conti(X, t)                               # [B*N', T, d_model]
        H_seq = self.out_proj(H_seq)                              # [B*N', T, C']

        # (5) 还原空间网格、逐帧上采样 + 解码
        H_seq = H_seq.view(B, self.Ntokens, T, C_).permute(0, 2, 3, 1)  # [B, T, C', N']
        H_seq = H_seq.view(B, T, C_, self.Hd, self.Wd)                  # [B, T, C', H', W']

        # 上采样解码到物理场
        H_seq = H_seq.reshape(B * T, C_, self.Hd, self.Wd)              # [B*T, C', H', W']
        u_hat = self.decoder(H_seq, size_hw=(self.H, self.W))           # [B*T, 1, H, W]
        u_hat = u_hat.view(B, T, 1, self.H, self.W)                     # [B, T, 1, H, W]
        return u_hat
