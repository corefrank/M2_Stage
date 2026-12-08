# fno_contiformer.py  ——  无“历史窗”的整序列版本（对齐 FNO+RNN 思路）
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torchcde

from neuralop.models import FNO
# 依赖你的 ContiFormer 代码（与之前一致）
from physiopro.network.contiformer import AttrDict, EncoderLayer


class FNOContiFormer(nn.Module):
    """
    FNO + ContiFormer（连续时间 Transformer）无历史窗整序列版：
    - 输入整条样本的全时序：x_seq: [B, T, 3, H, W]，t_seq: [B, T]
    - 先对每个时间帧用 FNO 做空间算子，得到 [B, T, 1, H, W]
    - 每帧 flatten 为长度 H*W 的向量（与 FNO+RNN 论文保持一致）
    - 线性映射到 d_model，并叠加基于真实时间戳的正弦余弦时间编码
    - 用 torchcde 把离散序列变成连续曲线，送入 ContiFormer 层
    - 在 query_ts（若不给就用 t_seq）上评估，线性反投影回 [1, H, W]
    - 输出 [B, T_out(或T), 1, H, W]

    Args
    ----
    in_channels:         输入通道数，固定为 3（[u, X, Y]）
    out_channels_fno:    FNO 每帧输出通道（默认 1），随后会被 flatten
    n_modes:             FNO 频域模式数
    hidden_channels:     FNO 隐藏通道
    d_model:             ContiFormer 宽度
    n_heads:             注意力头数
    ffw_dim:             前馈层宽度
    dropout:             Dropout
    ode_*:               连续时间模块（ContiFormer）内部的 ODE 求解器配置
    device:              放置设备
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels_fno: int = 1,
        n_modes: Tuple[int, int] = (16, 16),
        hidden_channels: int = 64,
        d_model: int = 128,
        n_heads: int = 4,
        ffw_dim: int = 4 * 128,
        dropout: float = 0.0,
        ode_atol: float = 1e-1,
        ode_rtol: float = 1e-1,
        ode_method: str = "rk4",
        actfn_ode: str = "tanh",
        layer_type_ode: str = "concat",
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.device = device
        self.d_model = d_model

        # 1) 空间算子：逐帧 FNO
        self.fno = FNO(
            n_modes=n_modes,
            hidden_channels=hidden_channels,
            in_channels=in_channels,
            out_channels=out_channels_fno,  # 每帧先产出 1 通道特征图，再 flatten
        )

        # 2) 连续时间 Transformer（ContiFormer 的单层编码器；可堆叠多层）
        args_ode = AttrDict({
            'use_ode': True, 'actfn': actfn_ode, 'layer_type': layer_type_ode,
            'zero_init': True,
            'atol': ode_atol, 'rtol': ode_rtol, 'method': ode_method,
            'regularize': False,
            'approximate_method': 'bilinear',
            'nlinspace': 1,
            'linear_type': 'before',
            'interpolate': 'linear',
            'itol': 1e-2
        })
        if d_model % n_heads != 0:
            raise ValueError(f"d_model({d_model}) 必须能被 n_heads({n_heads}) 整除。"
                            "请调整 d_model 或 n_heads（例如 d_model=128, n_heads=4/8）。")
        d_head = d_model // n_heads  # = d_k = d_v

        self.encoder = EncoderLayer(
            d_model,        # d_model
            ffw_dim,        # d_inner (FFN hidden)
            n_heads,        # n_head
            d_head,         # d_k  (per-head key/query dim)
            d_head,         # d_v  (per-head value dim)
            args=args_ode,
            dropout=dropout
        )
        
        # 正弦余弦的时间位置编码（与标准 Transformer 一致，但输入是真实时间）
        position_vec = [math.pow(10000.0, 2.0 * (i // 2) / d_model) for i in range(d_model)]
        self.register_buffer("position_vec", torch.tensor(position_vec), persistent=False)

        # 线性 in/out 在第一次前向得到 H、W 后再懒构建
        self._heads_built = False
        self._cached_hw = None
        self.lin_in = None     # Linear(H*W -> d_model)
        self.lin_out = None    # Linear(d_model -> H*W)

    # ---------------------------
    # 工具：时间编码（Sin/Cos on real timestamps）
    # ---------------------------
    def _temporal_enc(self, t: torch.Tensor) -> torch.Tensor:
        """
        t: [B, T] 实数时间戳
        return: [B, T, d_model] 正弦/余弦时间编码
        """
        result = t.unsqueeze(-1) / self.position_vec.to(t.device)
        result[..., 0::2] = torch.sin(result[..., 0::2])
        result[..., 1::2] = torch.cos(result[..., 1::2])
        return result

    def _build_heads_if_needed(self, H: int, W: int):
        if self._heads_built and self._cached_hw == (H, W):
            return
        flat_dim = H * W
        cur_device = next(self.parameters()).device

        self.lin_in  = nn.Linear(flat_dim, self.d_model, device=cur_device)
        self.lin_out = nn.Linear(self.d_model, flat_dim, device=cur_device)

        self._heads_built = True
        self._cached_hw = (H, W)

    # ---------------------------
    # 前向：整条序列
    # ---------------------------
    def forward(
        self,
        x_seq: torch.Tensor,          # [B, T, 3, H, W]  （整条样本全时序）
        t_seq: torch.Tensor,          # [B, T]           （对应的实时间戳，可不等间隔）
        query_ts: Optional[torch.Tensor] = None,  # [B, T_out] 若为 None，则 T_out = T（在输入时刻上输出）
    ) -> torch.Tensor:
        """
        返回：pred_seq: [B, T_out(或T), 1, H, W]
        """
        device = x_seq.device
        B, T, C, H, Wsp = x_seq.shape
        self._build_heads_if_needed(H, Wsp)

        # 1) 逐帧 FNO（空间算子）
        x_flat = x_seq.reshape(B * T, C, H, Wsp)      # [B*T, 3, H, W]
        y_flat = self.fno(x_flat)                     # [B*T, 1, H, W]
        y_seq  = y_flat.view(B, T, 1, H, Wsp)         # [B, T, 1, H, W]

        # 2) flatten（完全对齐 FNO+RNN 论文的 post-processing）
        seq_flat = y_seq.squeeze(2).reshape(B, T, -1) # [B, T, H*W]

        # 3) 线性映射到 d_model，并叠加时间编码
        feats = self.lin_in(seq_flat)                 # [B, T, d_model]
        feats = feats + self._temporal_enc(t_seq)     # [B, T, d_model]

        # 4) 连续时间插值（把离散序列 -> 可微连续曲线）
        #    ContiFormer 在连续时间上做注意力/演化；我们需要在查询时刻上评估。
        #    如果不给 query_ts，就在 t_seq 原时间点上输出（长度不变）。
        if query_ts is None:
            query_ts = t_seq                          # [B, T]
        # torchcde 的 LinearInterpolation 逐样本构建；容易理解、实现稳妥。
        preds_list = []
        for b in range(B):
            # 构造单样本（T, d_model）的线性插值曲线
            Xcde = torchcde.LinearInterpolation(feats[b], t=t_seq[b])
            # 在所需的查询时间上评估（可以与原 t_seq 相同或完全不同）
            eval_times = query_ts[b].float()          # [T_out]
            # evaluate 返回 [T_out, d_model]
            z_eval = Xcde.evaluate(eval_times)        # 连续时间上的隐表示
            # 过 ContiFormer 编码层（需要 batch 维；这里把单样本变成 batch=1）
            z_inp = z_eval.unsqueeze(0)               # [1, T_out, d_model]
            mask  = torch.zeros(1, z_inp.size(1), 1, device=device).bool()
            out, _ = self.encoder(z_inp, eval_times.unsqueeze(0), mask=mask)  # [1, T_out, d_model]
            # 线性反投影回平面向量，再 reshape 成 [1, H, W]
            flat_pred = self.lin_out(out.squeeze(0))  # [T_out, H*W]
            pred_b = flat_pred.view(-1, 1, H, Wsp)    # [T_out, 1, H, W]
            preds_list.append(pred_b)

        # 拼回 batch
        pred_seq = torch.stack(preds_list, dim=0)     # [B, T_out, 1, H, W]
        return pred_seq
