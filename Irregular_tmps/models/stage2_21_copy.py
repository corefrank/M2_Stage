# stage2_21.py
# FNO → LSM Encoder (Down×N + Spectral Block + skip) → ContiFormer → Residual → LSM Decoder (Up×N + skip)
# 完全使用 LSM_2D.Up（双输入上采样）

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from neuralop.models import FNO
from models.contiformer import ContiFormer
from models.LSM_2D_copy import DoubleConv, Down, Up, OutConv, NeuralSpectralBlock2d


# ======================================================
# ✅ LSM Encoder with skip connections
# ======================================================
class LSMEncoder(nn.Module):
    """
    Input : [B, T, C_in, H, W]
    Output: latent [B, T, C_lat, H', W'], skips [list of tensors]
    """
    def __init__(self, c_in: int, c_latent: int,
                 down_factor: int = 4,
                 spec_patch_size: int = 4):
        super().__init__()
        assert down_factor >= 1 and (down_factor & (down_factor - 1) == 0)
        self.down_factor = down_factor
        self.spec_patch_size = spec_patch_size

        self.enc_block1 = DoubleConv(c_in, 64)

        # 动态堆叠 Down 层
        n_down = int(math.log2(down_factor))
        downs = []
        cin = 64
        for i in range(n_down):
            cout = 128 if i == 0 else min(256, cin * 2)
            downs.append(Down(cin, cout))
            cin = cout
        self.downs = nn.ModuleList(downs)

        self.to_latent = nn.Conv2d(cin, c_latent, 1)

        if isinstance(spec_patch_size, int):
            spec_patch_size = [spec_patch_size, spec_patch_size]
        self.spec_block = NeuralSpectralBlock2d(
            width=c_latent,
            num_basis=c_latent,
            patch_size=spec_patch_size,
            num_token=4
        )

    def forward(self, z_fno):
        B, T, C, H, W = z_fno.shape
        x = z_fno.reshape(B * T, C, H, W)

        skips = []
        x = self.enc_block1(x)
        skips.append(x)
        for down in self.downs:
            x = down(x)
            skips.append(x)

        x = self.to_latent(x)
        Hp, Wp = x.shape[-2:]
        assert (Hp % self.spec_patch_size == 0) and (Wp % self.spec_patch_size == 0), \
            f"H'×W'={Hp}×{Wp} 必须能被 patch_size={self.spec_patch_size} 整除"

        x = self.spec_block(x)
        x = x.view(B, T, x.shape[1], x.shape[2], x.shape[3])
        return x, skips[1:]


class LSMDecoder(nn.Module):
    def __init__(self, c_latent: int, c_out: int = 1, down_factor: int = 4):
        super().__init__()
        assert down_factor >= 1 and (down_factor & (down_factor - 1) == 0)
        self.down_factor = down_factor

        n_up = int(math.log2(down_factor))
        self.n_up = n_up

        self.ups = nn.ModuleList()  # 动态创建 Up 层
        self.outc = None  # 延后初始化
        self.fc1 = None
        self.fc2 = None

    def build_decoder(self, skips, c_latent, c_out):
        """根据 skip 的通道自动构造 Up 层，仅在第一次 forward 时调用"""
        n_up = self.n_up
        ups = []
        cin = c_latent

        # 跳过 enc_block1 的 skip
        valid_skips = skips[1:]
        skip_chs = [s.shape[1] for s in valid_skips]  # e.g. [128, 256]
        skip_chs = skip_chs[::-1]                     # 深→浅, e.g. [256, 128]

        for i in range(n_up):
            skip_ch = skip_chs[i] if i < len(skip_chs) else 0
            cout = 128 if i == 0 else max(64, cin // 2)
            ups.append(Up(cin + skip_ch, cout))
            cin = cout

        self.ups = nn.ModuleList(ups)
        self.outc = OutConv(cin, 64)
        self.fc1 = nn.Conv2d(64, 32, 1)
        self.fc2 = nn.Conv2d(32, c_out, 1)

    def forward(self, z_lat, skips, out_hw):
        if not hasattr(self, "outc") or self.outc is None:
        
            self.build_decoder(skips, z_lat.shape[2], 1)
            self.to(z_lat.device)

        B, T, C, Hs, Ws = z_lat.shape
        x = z_lat.reshape(B * T, C, Hs, Ws)

        valid_skips = skips[1:]  # 跳过 enc_block1 skip
        for i, up in enumerate(self.ups):
            skip_idx = -(i + 1)
            x_skip = valid_skips[skip_idx] if abs(skip_idx) <= len(valid_skips) else None
            x = up(x, x_skip)

        x = self.outc(x)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)

        H, W = out_hw
        if x.shape[-2:] != (H, W):
            x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        x = x.view(B, T, -1, H, W)
        return x


# ======================================================
# ✅ Main Model: FNO + LSM + ContiFormer + Residual
# ======================================================
class FNO_LSM_ContiFormer(nn.Module):
    def __init__(self,
                 H=64, W=64,
                 C_in=3, C_out=1,
                 fno_n_modes=(16, 16),
                 fno_hidden=64,
                 freeze_fno=False,
                 lsm_latent=64,
                 lsm_down_factor=4,
                 lsm_spec_patch_size=4,
                 conti_input_size=None,
                 conti_d_model=256,
                 conti_d_inner=1024,
                 conti_n_layers=4,
                 conti_n_head=4,
                 conti_d_k=64,
                 conti_d_v=64,
                 conti_dropout=0.1,
                 actfn_ode="softplus",
                 layer_type_ode="concat",
                 zero_init_ode=True,
                 atol_ode=1e-6,
                 rtol_ode=1e-6,
                 method_ode="rk4",
                 linear_type_ode="inside",
                 regularize=False,
                 approximate_method="last",
                 nlinspace=3,
                 interpolate_ode="linear",
                 itol_ode=1e-2,
                 add_pe=False,
                 normalize_before=False,
                 max_length=100):
        super().__init__()
        self.H, self.W = H, W

        # 1️⃣ FNO encoder
        self.fno = FNO(
            n_modes=fno_n_modes,
            hidden_channels=fno_hidden,
            in_channels=C_in,
            out_channels=fno_hidden
        )
        if freeze_fno:
            for p in self.fno.parameters():
                p.requires_grad = False

        # 2️⃣ LSM encoder
        self.lsm_enc = LSMEncoder(fno_hidden, lsm_latent,
                                  down_factor=lsm_down_factor,
                                  spec_patch_size=lsm_spec_patch_size)

        # 3️⃣ ContiFormer
        assert conti_d_model == conti_n_head * conti_d_k == conti_n_head * conti_d_v
        self.to_conti = nn.Linear(lsm_latent, conti_d_model)
        self.conti = ContiFormer(
            input_size=conti_input_size,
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

        # 4️⃣ LSM decoder
        self.lsm_dec = LSMDecoder(lsm_latent, C_out, down_factor=lsm_down_factor)

    def forward(self, x_seq, t_seq=None):
        B, T, C, H, W = x_seq.shape
        device = x_seq.device

        # (1) FNO encode
        z_bt = self.fno(x_seq.view(B * T, C, H, W))

        # (2) LSM encode with skip
        z_lsm, skips = self.lsm_enc(z_bt.view(B, T, -1, H, W))
        B, T, C_lat, Hs, Ws = z_lsm.shape
        Ntok = Hs * Ws

        # (3) Temporal modeling
        z_tok = z_lsm.permute(0, 3, 4, 1, 2).reshape(B * Ntok, T, C_lat)
        h_in = self.to_conti(z_tok)
        tt = t_seq.repeat_interleave(Ntok, dim=0).to(z_tok.device) if t_seq is not None else None
        h_out, _ = self.conti(h_in, tt)
        h_out = self.from_conti(h_out)
        z_time = h_out.view(B, Ntok, T, C_lat).permute(0, 2, 3, 1).reshape(B, T, C_lat, Hs, Ws)

        # (4) Residual (latent fusion)
        z_fused = z_time + z_lsm

        # (5) Decode (with skip)
        y_pred = self.lsm_dec(z_fused, skips, out_hw=(H, W))
        return y_pred
