# stage2_model.py
from typing import Optional, Tuple, Dict
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# 你的 ContiFormer
from models.contiformer import ContiFormer
# FNO（neuraloperator）
from neuralop.models import FNO


# ---------- 实用工具 ----------
def _sync():
    # 为了更准确的计时：GPU上需先同步
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def _tic():
    _sync()
    return time.perf_counter()

def _toc(t0: float) -> float:
    _sync()
    return time.perf_counter() - t0


# ---------- 频域打包/还原 ----------
def pack_lowfreq_tokens(Z_fft: torch.Tensor, K: int, complex_as_ri: bool = True):
    """
    Z_fft: [B, T, C, H, W] (complex)
    return:
      tokens: [B*Np, T, C']  , Np=K*K, C' = C*(2 if complex_as_ri else 1)
      Np: int
    """
    B, T, C, H, W = Z_fft.shape
    assert K <= H and K <= W

    Z_low = Z_fft[..., :K, :K].contiguous()             # [B,T,C,K,K]
    Np = K * K
    Z_low = Z_low.reshape(B, T, C, Np)                  # [B,T,C,Np]
    Z_low = Z_low.permute(0, 3, 1, 2).contiguous()      # [B,Np,T,C]

    if complex_as_ri:
        Zr, Zi = Z_low.real, Z_low.imag                 # [B,Np,T,C]
        tokens = torch.cat([Zr, Zi], dim=-1)            # [B,Np,T,2C]
    else:
        tokens = Z_low.real                             # [B,Np,T,C]

    B, Np, T, Cp = tokens.shape
    tokens = tokens.reshape(B * Np, T, Cp)              # [B*Np,T,C']
    return tokens, Np


def unpack_lowfreq_tokens(tokens: torch.Tensor,
                          B: int, T: int, C_latent: int, H: int, W: int,
                          K: int, Np: int, complex_as_ri: bool = True):
    """
    tokens: [B*Np, T, C']
    return:
      Z_full: [B, T, C_latent, H, W] (complex)
    """
    tokens = tokens.reshape(B, Np, T, -1).permute(0, 2, 3, 1).contiguous()   # [B,T,C',Np]

    if complex_as_ri:
        assert tokens.shape[2] % 2 == 0
        Cp = tokens.shape[2] // 2
        Zr, Zi = tokens[:, :, :Cp, :], tokens[:, :, Cp:, :]
        Z_low = torch.complex(Zr, Zi)                                        # [B,T,C_latent,Np]
    else:
        Z_low = torch.complex(tokens, torch.zeros_like(tokens))              # [B,T,C_latent,Np]

    Z_low = Z_low.reshape(B, T, C_latent, K, K)                               # [B,T,C,K,K]

    Z_full = torch.zeros(B, T, C_latent, H, W, dtype=torch.complex64,
                         device=Z_low.device)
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
                 # ContiFormer（满足 d_model = n_head * d_k = n_head * d_v）
                 conti_input_from_complex_ri: bool = True,
                 conti_d_model: int = 128,
                 conti_n_head: int = 4,
                 conti_d_k: Optional[int] = None,
                 conti_d_v: Optional[int] = None,
                 conti_d_inner: int = 256,
                 conti_n_layers: int = 2,
                 conti_dropout: float = 0.1,
                 # ODE / 积分 相关
                 actfn_ode: str = "softplus",
                 layer_type_ode: str = "concat",
                 zero_init_ode: bool = True,
                 atol_ode: float = 1e-6,
                 rtol_ode: float = 1e-6,
                 method_ode: str = "rk4",
                 linear_type_ode: str = "inside",
                 regularize: bool = False,
                 approximate_method: str = "last",
                 nlinspace: int = 1,
                 interpolate_ode: str = "linear",
                 itol_ode: float = 1e-2,
                 add_pe: bool = False,
                 normalize_before: bool = True,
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
        conti_input_size = C_latent * (2 if self.complex_as_ri else 1)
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

        # 若 d_model 与频域 token 维度不一致，需要一个投影回 C'
        self._proj_back: Optional[nn.Linear] = None
        self._proj_back_dim: Optional[Tuple[int, int]] = None

        # ---------- 3) 解码头 ----------
        self.decoder = nn.Sequential(
            nn.Conv2d(C_latent, C_latent, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(C_latent, 1, kernel_size=3, padding=1)
        )

    # 加载 Stage-1 FNO 权重（建议传 key="backbone"）
    def load_fno_checkpoint(self, path: str, key: Optional[str] = None, strict: bool = True):
        ckpt = torch.load(path, map_location="cpu")
        if key is not None and key in ckpt:
            state = ckpt[key]
        else:
            # 回退：尝试从完整模型里抽取 fno.* 前缀的键
            state_raw = ckpt.get("model_state_dict", ckpt)
            state = {k.replace("fno.", "", 1): v for k, v in state_raw.items()
                     if isinstance(k, str) and k.startswith("fno.")}
        missing, unexpected = self.fno.load_state_dict(state, strict=False)
        print(f"[load_fno_checkpoint] missing={len(missing)} unexpected={len(unexpected)}")
        if len(missing) == 0 and len(unexpected) == 0 and strict:
            self.fno.load_state_dict(state, strict=True)
            print("  ✅ Fully matched (strict=True).")

    def unfreeze_fno(self, last_only: bool = True):
        if not last_only:
            for p in self.fno.parameters():
                p.requires_grad = True
            return
        for name, p in self.fno.named_parameters():
            if any(k in name for k in ["projection", "lifting", "convs", "fno_blocks"]):
                p.requires_grad = True

    def forward(self, x_seq: torch.Tensor, t_seq: torch.Tensor, return_timings: bool = False):
        """
        x_seq: [B, T, C_in, H, W]
        t_seq: [B, T]
        return:
            u_pred: [B, T, 1, H, W]
            (可选) timings: Dict[str, float]
        """
        timings: Dict[str, float] = {}
        B, T, C_in, H, W = x_seq.shape
        assert H == self.H and W == self.W

        # —— (1) FNO 空间编码 —— (一次性批量处理所有时间帧)
        t0 = _tic()
        x_bt = x_seq.reshape(B * T, C_in, H, W)                 # [B*T,C,H,W]
        z_bt = self.fno(x_bt)                                   # [B*T,C_latent,H,W]
        z_seq = z_bt.reshape(B, T, self.C_latent, H, W)         # [B,T,C_latent,H,W]
        timings["fno_encode"] = _toc(t0)

        # —— (2) FFT → 低频 K×K → token 化 ——
        t0 = _tic()
        Z_fft = torch.fft.fft2(z_seq, norm='ortho')             # [B,T,C,H,W] complex
        tokens, Np = pack_lowfreq_tokens(Z_fft, K=self.K,
                                         complex_as_ri=self.complex_as_ri)   # [B*Np,T,C']
        t_rep = t_seq.repeat_interleave(Np, dim=0)              # [B*Np,T]
        timings["fft_pack"] = _toc(t0)

        # —— (3) ContiFormer 时间建模 ——
        t0 = _tic()
        tokens_out, _ = self.conti(tokens, t_rep)               # [B*Np,T,d_model]
        d_model = tokens_out.shape[-1]
        C_prime = self.C_latent * (2 if self.complex_as_ri else 1)
        if d_model != C_prime:
            if (self._proj_back is None) or (self._proj_back_dim != (d_model, C_prime)):
                self._proj_back = nn.Linear(d_model, C_prime, bias=True).to(tokens_out.device)
                self._proj_back_dim = (d_model, C_prime)
            tokens_out = self._proj_back(tokens_out)            # [B*Np,T,C']
        timings["conti"] = _toc(t0)

        # —— (4) 频域还原 + iFFT 回空间 ——
        t0 = _tic()
        Z_full = unpack_lowfreq_tokens(tokens_out, B=B, T=T, C_latent=self.C_latent,
                                       H=H, W=W, K=self.K, Np=Np,
                                       complex_as_ri=self.complex_as_ri)     # complex
        z_rec = torch.fft.ifft2(Z_full, norm='ortho').real       # [B,T,C_latent,H,W]
        timings["unpack_ifft"] = _toc(t0)

        # —— (5) 解码到物理场 ——
        t0 = _tic()
        u = self.decoder(z_rec.reshape(B * T, self.C_latent, H, W))  # [B*T,1,H,W]
        u = u.reshape(B, T, 1, H, W)
        timings["decode"] = _toc(t0)

        if return_timings:
            return u, timings
        return u
