# fno_lsm_contiformer_residual.py
# Full pipeline: FNO → LSM → ContiFormer → Residual(add) → LSM Decoder (Physical Head)
# 保留并透传你 contiformer.py 的全部初始化参数

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ========= 你的依赖（按工程路径调整） =========
from neuralop.models import FNO                                # FNO 基础模型
from models.contiformer import ContiFormer                          # 你的 ContiFormer（与上传文件一致）
from models.LSM_2D import DoubleConv, Down, Up, OutConv, NeuralSpectralBlock2d  # LSM 基元

import math

class LSMEncoder(nn.Module):
    """
    Input : [B, T, C_in,  H,  W]
    Output: [B, T, C_lat, H', W']  (H' = H/down_factor)
    """
    def __init__(self, c_in: int, c_latent: int,
                 down_factor: int = 4,
                 spec_patch_size: int = 4):
        super().__init__()
        assert down_factor >= 1 and (down_factor & (down_factor - 1) == 0), \
            "down_factor 必须是 2 的幂（1/2/4/8/...）"
        self.down_factor = down_factor
        self.spec_patch_size = spec_patch_size

        self.enc_block1 = DoubleConv(c_in, 64)

        # 动态堆叠 Down：次数 = log2(down_factor)
        n_down = int(math.log2(down_factor))
        downs = []
        cin = 64
        for i in range(n_down):
            cout = 128 if i == 0 else min(256, cin * 2)
            downs.append(Down(cin, cout))
            cin = cout
        # 最终映射到 c_latent（若没有 down 也要映射）
        self.downs = nn.ModuleList(downs)
        self.to_latent = nn.Conv2d(cin, c_latent, kernel_size=1, bias=True)

        if isinstance(spec_patch_size, int):
            spec_patch_size = [spec_patch_size, spec_patch_size]

        self.spec_block = NeuralSpectralBlock2d(
            width=c_latent,
            num_basis=c_latent,           # 或者 2*c_latent 更强
            patch_size=spec_patch_size,   # e.g. [4,4]
            num_token=4
        )


    def forward(self, z_fno: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = z_fno.shape
        x = z_fno.reshape(B * T, C, H, W)
        x = self.enc_block1(x)

        for down in self.downs:
            x = down(x)

        x = self.to_latent(x)  # [B*T, c_latent, H', W']
        # 在进入 spec_block 之前，不知道 H'，但确保能整除 patch_size
        Hp, Wp = x.shape[-2:]
        assert (Hp % self.spec_patch_size == 0) and (Wp % self.spec_patch_size == 0), \
            f"H'×W' = {Hp}×{Wp} 必须能被 patch_size={self.spec_patch_size} 整除"
        x = self.spec_block(x)  # [B*T, c_latent, H', W']

        x = x.view(B, T, x.shape[1], x.shape[2], x.shape[3])
        return x


# -------------------------
# LSM Decoder（对称上采样，支持可控 down_factor）
# -------------------------
class LSMDecoder(nn.Module):
    """
    Input : [B, T, C_lat, H', W']
    Output: [B, T, C_out, H,  W]  (H = H' * down_factor)
    """
    def __init__(self, c_latent: int, c_out: int = 1,
                 down_factor: int = 4):
        super().__init__()
        assert down_factor >= 1 and (down_factor & (down_factor - 1) == 0), \
            "down_factor 必须是 2 的幂（1/2/4/8/...）"
        self.down_factor = down_factor

        # 动态堆叠 Up：次数 = log2(down_factor)
        n_up = int(math.log2(down_factor))
        ups = []
        cin = c_latent
        # 对称地把通道降到 64
        for i in range(n_up):
            cout = 128 if i == 0 else max(64, cin // 2)
            ups.append(Up(cin, cout))
            cin = cout
        self.ups = nn.ModuleList(ups)

        self.outc = OutConv(cin, 64)
        self.fc1  = nn.Conv2d(64, 32, 1)
        self.fc2  = nn.Conv2d(32, c_out, 1)

    def forward(self, z_lat: torch.Tensor, out_hw: Tuple[int, int]) -> torch.Tensor:
        B, T, C, Hs, Ws = z_lat.shape   # Hs=H/down_factor
        x = z_lat.reshape(B * T, C, Hs, Ws)
        for up in self.ups:
            x = up(x)                   # 逐步 ×2 上采样
        x = self.outc(x)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)

        H, W = out_hw
        if x.shape[-2:] != (H, W):
            x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        x = x.view(B, T, -1, H, W)
        return x
class SimpleUp(nn.Module):
    """单输入上采样模块，用于非 U-Net 结构"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.up(x)
        x = self.conv(x)
        return self.act(x)
class LSMDecoder(nn.Module):
    def __init__(self, c_latent: int, c_out: int = 1, down_factor: int = 4):
        super().__init__()
        assert down_factor >= 1 and (down_factor & (down_factor - 1) == 0)
        self.down_factor = down_factor

        n_up = int(math.log2(down_factor))
        ups = []
        cin = c_latent
        for i in range(n_up):
            cout = 128 if i == 0 else max(64, cin // 2)
            ups.append(SimpleUp(cin, cout))  # ✅ 替换 Up → SimpleUp
            cin = cout
        self.ups = nn.ModuleList(ups)

        self.outc = OutConv(cin, 64)
        self.fc1 = nn.Conv2d(64, 32, 1)
        self.fc2 = nn.Conv2d(32, c_out, 1)

    def forward(self, z_lat: torch.Tensor, out_hw: Tuple[int, int]) -> torch.Tensor:
        B, T, C, Hs, Ws = z_lat.shape
        x = z_lat.reshape(B * T, C, Hs, Ws)
        for up in self.ups:
            x = up(x)  # ✅ 现在只需要一个输入
        x = self.outc(x)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)

        H, W = out_hw
        if x.shape[-2:] != (H, W):
            x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        x = x.view(B, T, -1, H, W)
        return x

    
class FNO_LSM_ContiFormer(nn.Module):
    """
    x_seq: [B, T, C_in, H, W]
    t_seq: [B, T]   （与你的 ContiFormer 一致；若 None 将内部生成 linspace）
    return: y_pred [B, T, C_out, H, W]
    """
    def __init__(
        self,
        # 空间尺寸
        H: int = 64, W: int = 64,
        # IO 通道
        C_in: int = 3, C_out: int = 1,
        # ---------- FNO ----------
        fno_n_modes: Tuple[int, int] = (16, 16),
        fno_hidden: int = 64,
        freeze_fno: bool = False,
        # ---------- LSM ----------
        lsm_latent: int = 64,
        lsm_down_factor: int = 4,
        lsm_spec_patch_size: int = 4,
        # ---------- ContiFormer（完整保留你源码全部参数） ----------
        # （注意：d_k, d_v * n_head 必须等于 d_model）
        conti_input_size: Optional[int] = None,   # 若不为 None 会内部线性投影；通常我们自己 in_proj 就行
        conti_d_model: int = 256,
        conti_d_inner: int = 1024,
        conti_n_layers: int = 4,
        conti_n_head: int = 4,
        conti_d_k: int = 64,
        conti_d_v: int = 64,
        conti_dropout: float = 0.1,
        actfn_ode: str = "softplus",
        layer_type_ode: str = "concat",
        zero_init_ode: bool = True,
        atol_ode: float = 1e-6,
        rtol_ode: float = 1e-6,
        method_ode: str = "rk4",
        linear_type_ode: str = "inside",
        regularize: bool = False,
        approximate_method: str = "last",   # 你的默认
        nlinspace: int = 3,
        interpolate_ode: str = "linear",
        itol_ode: float = 1e-2,
        add_pe: bool = False,
        normalize_before: bool = False,
        max_length: int = 100,
    ):
        super().__init__()
        self.H, self.W = H, W
        self.C_in, self.C_out = C_in, C_out

        # 1) FNO（逐帧空间编码）
        self.fno = FNO(
            n_modes=fno_n_modes,
            hidden_channels=fno_hidden,
            in_channels=C_in,
            out_channels=fno_hidden,  # 中间通道；随后交给 LSM encoder
        )
        if freeze_fno:
            for p in self.fno.parameters():
                p.requires_grad = False

        # 2) LSM Encoder（将 FNO 的空间特征变为潜空间；尺寸 H/4,W/4）
        self.lsm_enc = LSMEncoder(
            c_in=fno_hidden, c_latent=lsm_latent,
            down_factor=lsm_down_factor,
            spec_patch_size=lsm_spec_patch_size
        )

        # 3) ContiFormer（在潜空间做时间建模）
        #    我们按你的 contiformer.py 参数完整构造；输入给它的是 [B*Ntokens, T, d_model]
        #    如果 conti_input_size 不为 None，将在内部做线性投影；否则我们自己 in/out proj。
        #    这里保持最灵活：外侧也做一层投影，确保通道对齐。
        assert conti_d_model == conti_n_head * conti_d_k == conti_n_head * conti_d_v, \
            "conti_d_model 必须等于 n_head * d_k 且等于 n_head * d_v"
        self.to_conti = nn.Linear(lsm_latent, conti_d_model) if conti_input_size is None else nn.Identity()
        self.conti = ContiFormer(
            input_size=conti_input_size,   # 若为 None，则 ContiFormer 内部不做线性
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
        self.from_conti = nn.Linear(conti_d_model, lsm_latent)

        # 4) LSM Decoder（含 Physical Projection Head）
        self.lsm_dec = LSMDecoder(
            c_latent=lsm_latent,
            c_out=C_out,
            down_factor=lsm_down_factor
        )

    # -------- 可选工具：加载/解冻 FNO ----------
    def load_fno_checkpoint(self, path: str, key: Optional[str] = None, strict: bool = False):
        ckpt = torch.load(path, map_location="cpu")
        state = None
        if key is None:
            for k in ["model_state_dict", "backbone", "state_dict"]:
                if k in ckpt:
                    state = ckpt[k]; break
        else:
            state = ckpt.get(key, None)
        if state is None:
            state = ckpt
        missing = self.fno.load_state_dict(state, strict=strict)
        if isinstance(missing, tuple):
            print("[FNO load] missing/unexpected:", missing)

    def unfreeze_fno(self, last_only: bool = False):
        if not last_only:
            for p in self.fno.parameters():
                p.requires_grad = True
        else:
            for name, p in self.fno.named_parameters():
                if any(k in name for k in ["projection", "proj", "out", "conv"]):
                    p.requires_grad = True

    # ----------------- 前向 -----------------
    def forward(self, x_seq: torch.Tensor, t_seq: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x_seq: [B,T,C_in,H,W]
        t_seq: [B,T] or None  (None 时 ContiFormer 内部会生成 linspace)
        return: y_pred [B,T,C_out,H,W]
        """
        B, T, C, H, W = x_seq.shape
        assert (H, W) == (self.H, self.W), f"expect {(self.H,self.W)}, got {(H,W)}"

        # (1) FNO：合并时间维，逐帧空间编码
        x_bt = x_seq.view(B * T, C, H, W)            # [B*T,C,H,W]
        z_bt = self.fno(x_bt)                        # [B*T,fno_hidden,H,W]

        # (2) LSM Encoder：进入潜空间（向量化）
        z_lsm = self.lsm_enc(z_bt.view(B, T, -1, H, W))   # [B,T,lsm_latent,H/4,W/4]
        B, T, C_lat, H4, W4 = z_lsm.shape
        Ntok = H4 * W4

        # 组装为 token：每个 (h',w') 是一条时间曲线
        z_tok = z_lsm.permute(0, 3, 4, 1, 2).contiguous().view(B * Ntok, T, C_lat)  # [B*N,T,C_lat]

        # (3) ContiFormer：时间建模（保持你源码所有参数/行为）
        h_in = self.to_conti(z_tok)                       # [B*N,T,d_model]  或 Identity
        tt = t_seq.repeat_interleave(Ntok, dim=0)
        h_out, _ = self.conti(h_in, tt)                   # [B*N,T,d_model]
        h_out = self.from_conti(h_out)                    # [B*N,T,lsm_latent]

        # 还原回 [B,T,C_lat,H',W']
        z_time = h_out.view(B, Ntok, T, C_lat).permute(0, 2, 3, 1).contiguous().view(B, T, C_lat, H4, W4)

        # (4) Residual Add（在 LSM 潜空间）：z_fused = z_time + z_lsm
        z_fused = z_time + z_lsm                          # [B,T,C_lat,H/4,W/4]

        # (5) LSM Decoder（Latent→Coord + Physical Projection）
        y_pred = self.lsm_dec(z_fused, out_hw=(H, W))     # [B,T,C_out,H,W]
        return y_pred
