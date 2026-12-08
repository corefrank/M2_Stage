import torch
import torch.nn as nn
import torch.nn.functional as F
from neuralop.models import FNO

# =========================
# 2D Sine–Cosine FoPE for (x,y)
# =========================
class FoPE2D(nn.Module):
    """
    2D 正余弦位置编码：对 x,y 施加一组指数频带 [1,2,4,...] 的 sin/cos。
    返回 [C_pe, H, W]，其中 C_pe = 4 * num_freqs（x/y 各有 sin、cos）。
    """
    def __init__(self, num_freqs: int = 16):
        super().__init__()
        self.register_buffer(
            "freq_bands",
            2.0 ** torch.linspace(0, num_freqs - 1, num_freqs),
            persistent=False
        )
        self.num_freqs = num_freqs

    def forward(self, H: int, W: int, device=None, dtype=torch.float32):
        x = torch.linspace(-1, 1, W, device=device, dtype=dtype)
        y = torch.linspace(-1, 1, H, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")  # [H,W]
        xx = xx.unsqueeze(0)  # [1,H,W]
        yy = yy.unsqueeze(0)
        xs, xc, ys, yc = [], [], [], []
        for f in self.freq_bands.to(dtype=dtype):
            xs.append(torch.sin(f * xx))
            xc.append(torch.cos(f * xx))
            ys.append(torch.sin(f * yy))
            yc.append(torch.cos(f * yy))
        pe = torch.cat([*xs, *xc, *ys, *yc], dim=0)  # [4*num_freqs, H, W]
        return pe  # [C_pe, H, W]

# =========================
# Stage-2 的 FNO Encoder（复用 Stage-1 的 backbone）
# =========================
class FNOEncoder(nn.Module):
    """
    用 Stage-1 的 FNO(backbone) 作为空间特征提取器：
    in_channels -> latent_channels（空间域 latent）
    """
    def __init__(self, in_channels=3, latent_channels=64, n_modes=(16, 16)):
        super().__init__()
        self.backbone = FNO(
            n_modes=n_modes,
            hidden_channels=latent_channels,
            in_channels=in_channels,
            out_channels=latent_channels,   # 输出 latent
        )

    def forward(self, u_seq):
        """
        u_seq: [B, T, C_in, H, W]
        return: z_seq: [B, T, C_latent, H, W]
        """
        B, T, C, H, W = u_seq.shape
        outs = []
        # 独立逐帧提空间 latent（更直观；也可一次性合并 batch 处理）
        for t in range(T):
            outs.append(self.backbone(u_seq[:, t]))  # [B,C_latent,H,W]
        return torch.stack(outs, dim=1)

# =========================
# 时间建模：ContiFormer（时间注意力 + Δt 调制 + 残差）
# =========================
class TimeKernel(nn.Module):
    """
    Δt 核函数 g(Δt)：给注意力打分提供连续时间偏置/调制。
    这里用可学习 MLP(|Δt|) 输出一个标量 bias（可叠加到 QK^T 或作为门控）。
    """
    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, t_seq):
        """
        t_seq: [B, T] 真实时间序列
        return: bias_ij: [B, T, T]，每个 (i,j) 是 g(|t_i - t_j|)
        """
        B, T = t_seq.shape
        ti = t_seq.unsqueeze(-1)              # [B,T,1]
        tj = t_seq.unsqueeze(-2)              # [B,1,T]
        d = torch.abs(ti - tj).unsqueeze(-1)  # [B,T,T,1]
        bias = self.net(d).squeeze(-1)        # [B,T,T]
        return bias

class ContiFormerBlock(nn.Module):
    """
    时间维上的注意力块：
    - 对每个空间 token 独立地在时间维做注意力（把 [B, T, N, C] 视为 N 条独立的时间序列）
    - 注意力打分：QK^T/sqrt(d) + g(|Δt|)
    - 输出 Δz，再做 ẑ = z + Δt * Δz（残差 + Δt 缩放）
    """
    def __init__(self, dim, n_heads=8, mlp_ratio=2.0, dropout=0.1, use_time_bias=True):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        assert self.head_dim * n_heads == dim, "dim 必须能被 n_heads 整除"

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(mlp_ratio * dim)),
            nn.GELU(),
            nn.Linear(int(mlp_ratio * dim), dim)
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

        self.use_time_bias = use_time_bias
        if use_time_bias:
            self.time_kernel = TimeKernel(hidden=64)

    def _mh_attn_over_time(self, x, t_seq):
        """
        x:     [B, T, N, C]
        t_seq: [B, T]
        return Δz: [B, T, N, C]
        """
        B, T, N, C = x.shape
        # 把 N 个空间点拉成 batch 维，在时间维上做注意力： [B*N, T, C]
        x_bn = x.permute(0, 2, 1, 3).reshape(B * N, T, C)

        q = self.q(x_bn).reshape(B * N, T, self.n_heads, self.head_dim).transpose(1, 2)  # [BN,h,T,d]
        k = self.k(x_bn).reshape(B * N, T, self.n_heads, self.head_dim).transpose(1, 2)  # [BN,h,T,d]
        v = self.v(x_bn).reshape(B * N, T, self.n_heads, self.head_dim).transpose(1, 2)  # [BN,h,T,d]

        attn_scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # [BN,h,T,T]

        if self.use_time_bias:
            # 计算 g(|Δt|) 并加到所有 heads 上
            tb = self.time_kernel(t_seq)            # [B,T,T]
            tb = tb.unsqueeze(1).repeat(1, N, 1, 1) # [B,N,T,T]
            tb = tb.reshape(B * N, 1, T, T)         # [BN,1,T,T]
            attn_scores = attn_scores + tb          # 广播到 heads

        attn = attn_scores.softmax(dim=-1)
        out = attn @ v                               # [BN,h,T,d]
        out = out.transpose(1, 2).reshape(B * N, T, C)   # [BN,T,C]
        out = self.proj(out)                         # [BN,T,C]

        # 回到 [B, T, N, C]
        out = out.reshape(B, N, T, C).permute(0, 2, 1, 3)
        return out

    def forward(self, z_seq, t_seq, dt_seq=None):
        """
        z_seq: [B, T, N, C]  时间维上的空间 token
        t_seq: [B, T]        真实时间
        dt_seq: [B, T] 或 [B, T-1]  可选，用于 Δt 缩放（建议提供）
        """
        # pre-norm
        y = self.norm1(z_seq)
        delta = self._mh_attn_over_time(y, t_seq)  # Δz

        # Δt 缩放（物理一致），若未提供则当作 1
        if dt_seq is not None:
            if dt_seq.shape[-1] == z_seq.shape[1] - 1:
                # 补齐成 [B,T]，首位 0：当前步的更新为 0 or 用前一个 Δt
                pad0 = torch.zeros_like(dt_seq[..., :1])
                dt_full = torch.cat([pad0, dt_seq], dim=-1)  # [B,T]
            else:
                dt_full = dt_seq
            delta = delta * dt_full.unsqueeze(-1).unsqueeze(-1)  # [B,T,1,1]

        z = z_seq + self.drop(delta)
        z = z + self.drop(self.mlp(self.norm2(z)))
        return z  # [B, T, N, C]

# =========================
# Stage-2 总模型：FNOEncoder(冻结) + FoPE + ContiFormer + 1×1解码头
# =========================
class FNOContiFormerStage2(nn.Module):
    """
    阶段二总模型：
    - FNOEncoder: 复用 Stage-1 训练好的 backbone，默认冻结
    - FoPE2D: 2D 正余弦位置编码（flatten 前拼接）
    - ContiFormer: 时间注意力（每个空间像素一条时间序列）
    - Decoder: 1×1 卷积把 latent 投到物理量通道
    """
    def __init__(self,
                 in_channels=3,
                 out_channels=1,
                 latent_channels=64,
                 n_modes=(16, 16),
                 pe_freqs=16,
                 n_heads=8,
                 n_layers=2,
                 mlp_ratio=2.0,
                 dropout=0.1,
                 freeze_encoder=True):
        super().__init__()
        # 1) FNO 空间编码器（加载 Stage-1 backbone 权重；可冻结）
        self.encoder = FNOEncoder(in_channels, latent_channels, n_modes)

        # 2) FoPE + 1×1 投影回 latent 维度
        self.pe = FoPE2D(num_freqs=pe_freqs)
        self.pos_proj = nn.Conv2d(latent_channels + 4 * pe_freqs, latent_channels, kernel_size=1)

        # 3) 多层 ContiFormer
        blocks = []
        for _ in range(n_layers):
            blocks.append(ContiFormerBlock(dim=latent_channels,
                                           n_heads=n_heads,
                                           mlp_ratio=mlp_ratio,
                                           dropout=dropout,
                                           use_time_bias=True))
        self.conti = nn.ModuleList(blocks)

        # 4) 轻量解码器：1×1 Conv
        self.decoder = nn.Conv2d(latent_channels, out_channels, kernel_size=1)

        # 默认冻结 encoder（训练脚本也可以再显式设置一遍）
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

    @torch.no_grad()
    def load_backbone_state_dict(self, sd):
        """从 Stage-1 的 checkpoint 中加载 backbone（FNOEncoder）权重。"""
        # 这里的 sd 应该是不带 'backbone.' 前缀的 FNO state_dict
        self.encoder.backbone.load_state_dict(sd, strict=True)

    def forward(self, u_seq, t_seq, dt_seq=None):
        """
        u_seq:  [B, T, C_in, H, W]
        t_seq:  [B, T]         （真实时间，用于连续时间偏置）
        dt_seq: [B, T] 或 [B, T-1]（可选，用于 Δt 残差缩放）
        return:
            u_hat: [B, T, C_out, H, W]
        """
        # 1) 空间编码（冻结）
        z_seq = self.encoder(u_seq)   # [B,T,C,H,W]
        B, T, C, H, W = z_seq.shape

        # 2) 拼 FoPE，再投影回 latent 维度（flatten 前操作，保持位置对齐）
        pe = self.pe(H, W, device=z_seq.device, dtype=z_seq.dtype)     # [C_pe,H,W]
        pe = pe.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1, -1)     # [B,T,C_pe,H,W]
        z_seq = torch.cat([z_seq, pe], dim=2)                          # [B,T,C+C_pe,H,W]
        z_seq = self.pos_proj(z_seq.flatten(0,1)).view(B, T, C, H, W)

        # 3) flatten 成空间 token：每个像素一条时间序列
        # 先得到 [B, T, C, N]，再把通道 C 放到最后，得到 [B, T, N, C]
        z_tok = z_seq.flatten(3)                           # [B, T, C, N]
        z_tok = z_tok.permute(0, 1, 3, 2).contiguous()     # [B, T, N, C]

        # 4) 多层时间建模（含时间核/残差/Δt 缩放）
        for blk in self.conti:
            z_tok = blk(z_tok, t_seq, dt_seq)              # 形状保持 [B, T, N, C]

        # 5) 回到网格并解码
        # 把 [B, T, N, C] 还原成 [B, T, C, H, W]
        z_out = z_tok.permute(0, 1, 3, 2).contiguous()     # [B, T, C, N]
        z_out = z_out.view(B, T, C, H, W)                  # [B, T, C, H, W]

        u_hat = self.decoder(z_out.flatten(0, 1))          # [B*T, C_out, H, W]
        u_hat = u_hat.view(B, T, -1, H, W)                 # [B, T, C_out, H, W]

        return u_hat

    # --------- 观测/查询分离接口（训练器会调用这个） ---------
    def _make_xy_grid(self, H, W, device, dtype):
        xs = torch.linspace(0.0, 1.0, W, device=device, dtype=dtype)
        ys = torch.linspace(0.0, 1.0, H, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # [H,W]
        return xx, yy  # [H,W],[H,W]

    def _build_query_inputs(self, B, Tq, H, W, device, dtype):
        """
        为查询时刻构造输入通道 [u=0, X, Y]：
        - u 用 0（未知），X/Y 用固定网格
        形状: [B, Tq, 3, H, W]
        """
        X, Y = self._make_xy_grid(H, W, device, dtype)
        Xr = X.expand(B, Tq, H, W)
        Yr = Y.expand(B, Tq, H, W)
        Ur = torch.zeros(B, Tq, H, W, device=device, dtype=dtype)
        x_q = torch.stack([Ur, Xr, Yr], dim=2)  # [B,Tq,3,H,W]
        return x_q

    @torch.no_grad()
    def forward_query(self, x_obs, t_obs, t_query):
        """
        观测/查询分离接口：
          x_obs:   [B, T_obs, 3, H, W]  —— 观测时刻的输入（含 u、X、Y）
          t_obs:   [B, T_obs]
          t_query: [B, T_q]
        return:
          u_hat_q: [B, T_q, 1, H, W]

        做法：把 obs 和 query 合并成一条联合时间轴（query 位置的 u=0, 但 X/Y 存在），
              走 forward(u_seq, t_seq)，最后只提取 query 时刻的输出。
        """
        B, T_obs, C_in, H, W = x_obs.shape
        assert C_in == 3, "in_channels 必须为 3（[u, X, Y])"

        device, dtype = x_obs.device, x_obs.dtype
        T_q = t_query.shape[1]

        # 1) 构造 query 输入 [0, X, Y]
        x_q = self._build_query_inputs(B, T_q, H, W, device, dtype)  # [B,T_q,3,H,W]

        # 2) 合并 & 按时间排序（逐 batch）
        x_union = torch.cat([x_obs, x_q], dim=1)         # [B, T_obs+T_q, 3, H, W]
        t_union = torch.cat([t_obs, t_query], dim=1)     # [B, T_obs+T_q]

        t_sorted, idx = torch.sort(t_union, dim=1)       # [B, T_union]
        idx_x = idx.view(B, -1, 1, 1, 1).expand(-1, -1, C_in, H, W)
        x_sorted = torch.gather(x_union, dim=1, index=idx_x)  # [B, T_union, 3, H, W]

        # 3) 主前向：dt_seq=None（内部按 t_sorted 做时间偏置/缩放）
        u_hat_all = self.forward(x_sorted, t_sorted, dt_seq=None)  # [B, T_union, 1, H, W]

        # 4) 提取 query 时刻的输出
        is_query = torch.cat(
            [torch.zeros(B, T_obs, device=device, dtype=torch.bool),
             torch.ones( B, T_q,   device=device, dtype=torch.bool)],
            dim=1
        )
        is_query_sorted = torch.gather(is_query, 1, idx)  # [B, T_union] bool after sort

        out_list = []
        for b in range(B):
            sel = is_query_sorted[b]            # [T_union] bool
            u_b = u_hat_all[b][sel]             # [T_q, 1, H, W]
            out_list.append(u_b.unsqueeze(0))   # [1,T_q,1,H,W]
        u_hat_q = torch.cat(out_list, dim=0)    # [B,T_q,1,H,W]
        return u_hat_q
