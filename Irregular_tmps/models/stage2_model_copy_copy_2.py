# stage2_model.py
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# 你的 ContiFormer（按你贴的实现）
from models.contiformer import ContiFormer

# FNO（neuraloperator）
from neuralop.models import FNO


# ---------- 频域打包/还原 ----------
def pack_lowfreq_tokens(Z_fft: torch.Tensor, K: int, complex_as_ri: bool = True):
    B, T, C, H, W = Z_fft.shape
    assert K <= H and K <= W

    # 低频切片后先确保连续
    Z_low = Z_fft[..., :K, :K].contiguous()      # [B, T, C, K, K]

    Np = K * K
    # ↓↓↓ 用 reshape 代替 view
    Z_low = Z_low.reshape(B, T, C, Np)           # [B, T, C, N']
    Z_low = Z_low.permute(0, 3, 1, 2).contiguous()  # [B, N', T, C]

    if complex_as_ri:
        Zr, Zi = Z_low.real, Z_low.imag
        tokens = torch.cat([Zr, Zi], dim=-1)     # [B, N', T, 2C]
    else:
        tokens = Z_low.real                      # [B, N', T, C]

    B, Np, T, Cp = tokens.shape
    tokens = tokens.reshape(B * Np, T, Cp)       # [B*N', T, C']
    return tokens, Np

def unpack_lowfreq_tokens(tokens: torch.Tensor,
                          B: int, T: int, C_latent: int, H: int, W: int,
                          K: int, Np: int, complex_as_ri: bool = True):

    # [B*N', T, C'] → [B, N', T, C'] → [B, T, C', N']
    tokens = tokens.reshape(B, Np, T, -1).permute(0, 2, 3, 1).contiguous()  # [B, T, C', N']

    if complex_as_ri:
        assert tokens.shape[2] % 2 == 0
        Cp = tokens.shape[2] // 2
        Zr, Zi = tokens[:, :, :Cp, :], tokens[:, :, Cp:, :]
        Z_low = torch.complex(Zr, Zi)                                      # [B, T, C_latent, N']
    else:
        Z_low = torch.complex(tokens, torch.zeros_like(tokens))            # [B, T, C_latent, N']

    Z_low = Z_low.reshape(B, T, C_latent, K, K)                             # [B, T, C, K, K]

    Z_full = torch.zeros(B, T, C_latent, H, W, dtype=torch.complex64, device=Z_low.device)
    Z_full[..., :K, :K] = Z_low
    return Z_full


# ---------- Stage-2 模型 ----------
class FNOContiFormerStage2(nn.Module):
    """
    输入:
        x_seq: [B, T, C_in, H, W]   (e.g., [u, x, y])
        t_seq: [B, T]
    输出:
        u_pred: [B, T, 1, H, W]
    """
    def __init__(self,
                 H: int, W: int,
                 C_in: int = 3,
                 C_latent: int = 64,
                 K: int = 8,
                 # FNO
                 fno_n_modes: Tuple[int, int] = (16, 16),
                 fno_hidden: int = 64,
                 # ContiFormer（必须满足 d_model = n_head * d_k = n_head * d_v）
                 conti_input_from_complex_ri: bool = True,   # True: 输入包含实虚两部分
                 conti_d_model: int = 64,
                 conti_n_head: int = 4,
                 conti_d_k: Optional[int] = None,            # 若为 None 自动设为 conti_d_model // conti_n_head
                 conti_d_v: Optional[int] = None,            # 同上
                 conti_d_inner: int = 256,
                 conti_n_layers: int = 4,
                 conti_dropout: float = 0.1,
                 # ODE 相关（用默认即可，如你代码所示）
                 actfn_ode: str = "softplus",
                 layer_type_ode: str = "concat",
                 zero_init_ode: bool = True,
                 atol_ode: float = 1e-6,
                 rtol_ode: float = 1e-6,
                 method_ode: str = "rk4",
                 linear_type_ode: str = "inside",
                 regularize: bool = False,
                 approximate_method: str = "last",
                 nlinspace: int = 3,
                 interpolate_ode: str = "linear",
                 itol_ode: float = 1e-2,
                 add_pe: bool = False,
                 normalize_before: bool = False,
                 max_length: int = 100,
                 # 训练策略
                 freeze_fno: bool = True):
        super().__init__()

        self.H, self.W = H, W
        self.C_in = C_in
        self.C_latent = C_latent
        self.K = K
        self.complex_as_ri = conti_input_from_complex_ri

        # ---------- 1) FNO 空间编码 ----------
        self.fno = FNO(
            n_modes=fno_n_modes,
            hidden_channels=fno_hidden,
            in_channels=C_in,
            out_channels=C_latent,     # 作为空间 latent
        )
        if freeze_fno:
            for p in self.fno.parameters():
                p.requires_grad = False

        # ---------- 2) ContiFormer 时间建模 ----------
        # 输入通道（token 的特征维）
        conti_input_size = C_latent * (2 if self.complex_as_ri else 1)
        # 约束 d_model / n_head / d_k / d_v
        if conti_d_k is None:
            conti_d_k = conti_d_model // conti_n_head
        if conti_d_v is None:
            conti_d_v = conti_d_model // conti_n_head
        assert conti_d_model == conti_n_head * conti_d_k
        assert conti_d_model == conti_n_head * conti_d_v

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

        # ---------- 3) 解码头 ----------
        self.decoder = nn.Sequential(
            nn.Conv2d(C_latent, C_latent, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(C_latent, 1, kernel_size=3, padding=1)
        )

    # 加载 Stage-1 FNO 权重（可部分加载）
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

    def unfreeze_fno(self, last_only: bool = True):
        if not last_only:
            for p in self.fno.parameters(): p.requires_grad = True
            return
        for name, p in self.fno.named_parameters():
            if any(k in name for k in ["proj", "out", "conv", "layers."]):
                p.requires_grad = True

    def forward(self, x_seq: torch.Tensor, t_seq: torch.Tensor) -> torch.Tensor:
        """
        x_seq: [B, T, C_in, H, W]
        t_seq: [B, T]
        return:
            u_pred: [B, T, 1, H, W]
        """
        B, T, C_in, H, W = x_seq.shape
        assert H == self.H and W == self.W

        # —— (1) FNO 空间编码（逐帧）——
        z_list = []
        for t in range(T):
            z_t = self.fno(x_seq[:, t, ...])    # [B, C_latent, H, W]
            z_list.append(z_t)
        z_seq = torch.stack(z_list, dim=1)      # [B, T, C_latent, H, W]

        # —— (2) FFT → 低频 K×K → token 化 —— 
        Z_fft = torch.fft.fft2(z_seq, norm='ortho')                   # [B,T,C,H,W], complex
        tokens, Np = pack_lowfreq_tokens(Z_fft, K=self.K, complex_as_ri=self.complex_as_ri)  # [B*N',T,C']
        t_rep = t_seq.repeat_interleave(Np, dim=0)                    # [B*N',T]

        # —— (3) ContiFormer 时间建模 —— 
        #   你的 ContiFormer.forward 返回 (enc_output, enc_output[:, -1, :])
        tokens_out, _ = self.conti(tokens, t_rep)                     # [B*N',T,d_model]
        #   注意：enc_output 的维度是 d_model（不是 input_size）
        #   我们需要把 d_model 投回到 input_size（即 C'）再还原频谱
        #   但这版 ContiFormer 的输出等于 d_model；若 d_model != C'，需要一个投影回 C'。
        d_model = tokens_out.shape[-1]
        C_prime = self.C_latent * (2 if self.complex_as_ri else 1)
        if d_model != C_prime:
            proj_back = getattr(self, "_proj_back", None)
            if proj_back is None or getattr(self, "_proj_back_dim", None) != (d_model, C_prime):
                # 按需创建一次，可缓存
                self._proj_back = nn.Linear(d_model, C_prime).to(tokens_out.device)
                self._proj_back_dim = (d_model, C_prime)
            tokens_out = self._proj_back(tokens_out)                  # [B*N',T,C']

        # —— (4) 频域还原 + iFFT 回空间 —— 
        Z_full = unpack_lowfreq_tokens(tokens_out, B=B, T=T, C_latent=self.C_latent,
                                       H=H, W=W, K=self.K, Np=Np, complex_as_ri=self.complex_as_ri)
        z_rec = torch.fft.ifft2(Z_full, norm='ortho').real            # [B,T,C_latent,H,W]

        # —— (5) 解码到物理场 —— 
        u = self.decoder(z_rec.reshape(B*T, self.C_latent, H, W))      # [B*T,1,H,W]
        u = u.reshape(B, T, 1, H, W)
        u = u.reshape(B, T, 1, H, W)
        return u
