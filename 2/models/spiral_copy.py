# models/conti_module.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from physiopro.network.contiformer import AttrDict, EncoderLayer

import torchcde
class ContiFormer(nn.Module):
    """
    干净模块版 ContiFormer：
    - 无 argparse / CLI
    - 明确的 __init__ 超参
    - forward(samples, orig_ts) 接口与 spiral.py 的用法等价：
        * samples: [B, L_in, obs_dim+1]，最后一列是时间戳 t0
        * orig_ts: [L_out] 或 [B, L_out] 查询时间网格
        * return:  pred_x [B, L_out, obs_dim], None
    """
    def __init__(
        self,
        obs_dim: int,                 # 输入/输出的观测维度（= 你 FNO 投影得到的 obs_dim）
        device: torch.device,         # 放置设备
        d_model: int = 128,           # 时间注意力通道宽度（lin_in -> d_model -> lin_out）
        n_heads: int = 4,             # 注意力头数
        n_layers: int = 4,            # 连续注意力层数（由 EncoderLayer 控制）
        dropout: float = 0.0,         # dropout
        atol: float = 0.1,            # ODE solver 绝对误差
        rtol: float = 0.1,            # ODE solver 相对误差
        method: str = 'rk4',          # ODE solver 方法
        batch_size: int = 64 ,         #（仅供内部 buffer/兼容使用）
        use_padding: bool = False,
    ):
        super().__init__()

        # ODE / 连续注意力的配置（与原 spiral.py 中默认一致）
        args_ode = {
            'use_ode': True,
            'actfn': 'tanh',
            'layer_type': 'concat',
            'zero_init': True,
            'atol': atol,
            'rtol': rtol,
            'method': method,
            'regularize': False,
            'approximate_method': 'bilinear',
            'nlinspace': 1,
            'linear_type': 'before',
            'interpolate': 'linear',
            'itol': 1e-2
        }
        self.args_ode = AttrDict(args_ode)

        self.obs_dim   = int(obs_dim)
        self.d_model   = int(d_model)
        self.n_heads   = int(n_heads)
        self.n_layers  = int(n_layers)
        self.dropout   = float(dropout)
        self.batch_size = int(batch_size)
        self.device     = device
        self.use_padding = bool(use_padding)

        # 输入/输出投影（obs_dim <-> d_model）
        self.lin_in  = nn.Linear(self.obs_dim, self.d_model)
        self.lin_out = nn.Linear(self.d_model, self.obs_dim)

        # 连续时间编码/注意力层
        # 注意：EncoderLayer 的构造签名可能因版本不同而有所差异，必要时在此处对齐
        # 下面这行与我们前面讨论一致：EncoderLayer(d_model, ff_hidden=64, n_heads, n_heads, n_layers, args, dropout)
        self.encoder = EncoderLayer(
            d_model=self.d_model,
            d_inner=64,
            n_head=self.n_heads,
            d_k=self.d_model // self.n_heads,
            d_v=self.d_model // self.n_heads,
            dropout=self.dropout,
            args=self.args_ode
        ).to(self.device)

        # 标准 Transformer 风格的 time 位置编码（将标量 t 映射到 d_model 维）
        self.register_buffer(
            "position_vec",
            torch.tensor([math.pow(10000.0, 2.0 * (i // 2) / self.d_model) for i in range(self.d_model)],
                         dtype=torch.float32),
            persistent=False
        )

        self.to(self.device)

    # ---------- helpers ----------
    def _temporal_posenc(self, t: torch.Tensor) -> torch.Tensor:
        """
        将时间标量（B,L）编码为（B,L,d_model）的正弦/余弦位置编码。
        t 的数值范围可以是物理时间或已归一化时间 [0,1]。
        """
        # t: [B,L] or [L]
        if t.dim() == 1:
            t = t.unsqueeze(0)  # [1,L]
        B, L = t.shape
        # [B,L,1] / [d_model] -> [B,L,d_model]
        div_term = self.position_vec.to(t.device).unsqueeze(0).unsqueeze(0)  # [1,1,d_model]
        tt = t.unsqueeze(-1) / div_term
        # 偶数维 sin，奇数维 cos（与常见实现相反也可以，只要一致即可）
        pe = torch.empty(B, L, self.d_model, device=t.device, dtype=torch.float32)
        pe[..., 0::2] = torch.sin(tt[..., 0::2])
        pe[..., 1::2] = torch.cos(tt[..., 1::2])
        return pe

    def _pad_for_boundary(self, feats: torch.Tensor, times: torch.Tensor, max_t: torch.Tensor):
        """
        在输入序列尾部拼接一帧（复制最后一帧），并把时间轴拼上 max_t，缓解边界插值外推带来的不稳定。
        feats: [B,L_in,D]
        times: [B,L_in] 或 [L_in]
        max_t: 标量，通常 = orig_ts.max()
        """
        if times.dim() == 1:
            times = times.unsqueeze(0).expand(feats.size(0), -1)   # [B,L_in]
        last_feat = feats[:, -1:]                                   # [B,1,D]
        last_time = max_t.view(1, 1).expand(feats.size(0), 1)       # [B,1]
        feats_pad = torch.cat([feats, last_feat], dim=1)            # [B,L_in+1,D]
        times_pad = torch.cat([times, last_time], dim=1)            # [B,L_in+1]
        return feats_pad, times_pad

    # ---------- forward ----------
    def forward(self, samples: torch.Tensor, orig_ts: torch.Tensor):
        """
        samples: [B, L_in, obs_dim+1], 最后一列为时间戳 t0
        orig_ts: [L_out] 或 [B, L_out]，查询时间网格（通常等分 [0,1]）
        return:  pred_x: [B, L_out, obs_dim], None
        """
        # 拆分观测与时间
        assert samples.dim() == 3 and samples.size(-1) == self.obs_dim + 1, \
            f"samples 形状应为 [B,L,{self.obs_dim+1}]，收到 {samples.shape}"
        x0 = samples[..., :-1]   # [B,L_in,obs_dim]
        t0 = samples[..., -1]    # [B,L_in] 或 [L_in]

        B, L_in, _ = x0.shape

        # 输入线性投影 + 时间位置编码
        h = self.lin_in(x0)                       # [B,L_in,d_model]
        pe = self._temporal_posenc(t0)            # [B,L_in,d_model]
        h = h + pe   # 简单相加（也可改为 concat + 线性）
                                     
        if self.use_padding:
            # ✅ 末端复制一帧：长度 K -> K+1；t 同步改为 linspace(0,1,K+1)
            h_cde = torch.cat([h, h[:, -1:, :]], dim=1)              # [B, L_in+1, d_model]
            t_cde = torch.linspace(0., 1., steps=L_in + 1, device=h.device)  # [L_in+1]
        else:
            # ✅ 不 padding：长度 K；t=linspace(0,1,K)
            h_cde = h
            t_cde = torch.linspace(0., 1., steps=L_in, device=h.device)      # [L_in]

        # 末端 padding（提升边界稳定性）
        # 确保 orig_ts 是 [B,L_out] 形式
        if orig_ts.dim() == 1:
            max_t = orig_ts.max()
        else:
            max_t = orig_ts.max(dim=1).values.mean()  # 近似取一个全局 max
        
        # 根据 use_padding 构造 CDE 输入
        if self.use_padding:
            h_cde = torch.cat([h, h[:, -1:, :]], dim=1)                 # [B, L_in+1, d_model]
            t_cde = torch.linspace(0., 1., steps=L_in + 1, device=h.device)  # [L_in+1]
        else:
            h_cde = h
            t_cde = torch.linspace(0., 1., steps=L_in, device=h.device)      # [L_in]

        # CDE 插值 + 在 orig_ts 上取样
        path   = torchcde.LinearInterpolation(h_cde, t=t_cde)
        h_eval = path.evaluate(orig_ts)   # 支持 [L] 或 [B,L]


        # 连续时间注意力编码（签名可能因版本不同而略有差异）
        # 最常见形式是 encoder(h_seq, t_seq) 或仅 encoder(h_seq)
        # 1) 若需要时间戳：传 orig_ts（扩成 [B,L_out]）
        if orig_ts.dim() == 1:
            t_for_enc = orig_ts.unsqueeze(0).expand(B, -1)     # [B,L_out]
        else:
            t_for_enc = orig_ts                                # [B,L_out]

        # >>> 若你的 EncoderLayer.forward 仅需 (h_eval)：
        # enc_out = self.encoder(h_eval)
        # >>> 若需要 (h_eval, t_for_enc)：
        try:
            enc = self.encoder(h_eval, t_for_enc)     # 有的实现吃时间戳
        except TypeError:
            enc = self.encoder(h_eval)                # 有的实现不吃

        enc_out = enc[0] if isinstance(enc, tuple) else enc             

        # 输出线性头，回到 obs_dim
        pred_x = self.lin_out(enc_out)                         # [B,L_out,obs_dim]
        return pred_x, None
