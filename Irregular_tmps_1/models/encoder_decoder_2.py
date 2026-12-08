import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------- Utilities --------------------

class FourierFeatures(nn.Module):
    """
    Random Fourier features for coordinate blocks (e.g., x or t).
    coords: [B, N, C] --> [B, N, 2*F]
    """
    def __init__(self, coord_dim: int, num_frequencies: int = 16, sigma: float = 1.0):
        super().__init__()
        Bmat = torch.randn(coord_dim, num_frequencies) * sigma
        self.register_buffer("B", Bmat)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        proj = 2 * math.pi * coords @ self.B
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)  # [B, N, 2F]


# ---- RoPE (1D 空间) ----
def build_rope_sin_cos(x_pos: torch.Tensor, dim: int, base: float = 10000.0):
    """
    x_pos: [B, N, 1]  空间坐标（归一化到 [0,1] 或 [0,L] 都可 → 相对相位）
    返回: (cos, sin) 形状 [B, N, dim]，其中 dim 必须是偶数
    """
    assert dim % 2 == 0, "RoPE dim must be even."
    device = x_pos.device
    half = dim // 2
    idx = torch.arange(half, device=device).float()  # [half]
    # 经典 Transformer RoPE 频率
    freqs = (base ** (-2 * idx / dim)).view(1, 1, half)  # [1,1,half]
    ang = x_pos * freqs  # [B,N,half]
    return torch.cos(ang).repeat_interleave(2, dim=-1), torch.sin(ang).repeat_interleave(2, dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """
    x:   [B, N, H, Dh] or [B, N, D]，按最后一维成对旋转。
    cos/sin: [B, N, D]
    """
    # 按偶奇维分组旋转：(x_even, x_odd) → (x_even*cos - x_odd*sin, x_odd*cos + x_even*sin)
    x_even = x[..., 0::2]
    x_odd  = x[..., 1::2]
    cos_e = cos[..., 0::2]
    sin_o = sin[..., 1::2]
    out_even = x_even * cos_e - x_odd * sin_o
    out_odd  = x_odd * cos_e + x_even * sin_o
    # 交错回去
    out = torch.empty_like(x)
    out[..., 0::2] = out_even
    out[..., 1::2] = out_odd
    return out


# ---- 频域低通/中频/高频门控（写入端用） ----
class TriBandGate1D(nn.Module):
    """
    在写入端对 values 做 rFFT，分成低/中/高三段，乘以可学习标量权重（初始化偏向低通）。
    """
    def __init__(self, keep_ratio_low=0.25, keep_ratio_mid=0.50):
        super().__init__()
        self.keep_ratio_low = keep_ratio_low
        self.keep_ratio_mid = keep_ratio_mid
        # 三个带别的可学习权重（初始更偏向低频）
        self.alpha_low = nn.Parameter(torch.tensor(1.0))
        self.alpha_mid = nn.Parameter(torch.tensor(0.5))
        self.alpha_high = nn.Parameter(torch.tensor(0.1))

    def forward(self, values: torch.Tensor):
        """
        values: [B, N, Cin]
        """
        B, N, C = values.shape
        V = torch.fft.rfft(values.float(), dim=1)       # [B, Nf, Cin], Nf=N//2+1
        Nf = V.shape[1]
        k1 = int(Nf * self.keep_ratio_low)
        k2 = int(Nf * self.keep_ratio_mid)
        # 低/中/高三段乘不同系数
        if k1 > 0:
            V[:, :k1, :] *= self.alpha_low
        if k2 > k1:
            V[:, k1:k2, :] *= self.alpha_mid
        if k2 < Nf:
            V[:, k2:, :] *= self.alpha_high
        out = torch.fft.irfft(V, n=N, dim=1)
        return out.type_as(values)


# -------------------- Cross-Attn with RoPE --------------------

class CrossAttentionBlock(nn.Module):
    """
    自带 q/k/v 投影的 Cross-Attn，支持 RoPE（对 q/k 应用空间相位）。
    """
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1, use_rope: bool = False):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.dk = d_model // nhead
        self.use_rope = use_rope

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 4*d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4*d_model, d_model),
            nn.Dropout(dropout),
        )

    def _split_heads(self, x):
        # x: [B, N, D] -> [B, N, H, Dh]
        B, N, D = x.shape
        return x.view(B, N, self.nhead, self.dk)

    def _merge_heads(self, x):
        # x: [B, N, H, Dh] -> [B, N, D]
        B, N, H, Dh = x.shape
        return x.reshape(B, N, H*Dh)

    def forward(self, q_tokens: torch.Tensor, kv_tokens: torch.Tensor,
                x_pos_q: torch.Tensor = None, x_pos_kv: torch.Tensor = None):
        """
        q_tokens: [B, Q, D]
        kv_tokens: [B, N, D]
        x_pos_q/x_pos_kv: [B, Q, 1] / [B, N, 1]  （用于 RoPE 的空间坐标，已归一）
        """
        q = self.norm_q(q_tokens)
        kv = self.norm_kv(kv_tokens)

        Q = self._split_heads(self.q_proj(q))   # [B,Q,H,Dh]
        K = self._split_heads(self.k_proj(kv))  # [B,N,H,Dh]
        V = self._split_heads(self.v_proj(kv))  # [B,N,H,Dh]

        if self.use_rope and (x_pos_q is not None) and (x_pos_kv is not None):
            cos_q, sin_q = build_rope_sin_cos(x_pos_q, self.dk)
            cos_k, sin_k = build_rope_sin_cos(x_pos_kv, self.dk)
            Q = apply_rope(Q, cos_q.unsqueeze(2), sin_q.unsqueeze(2))  # broadcast 到 H 维
            K = apply_rope(K, cos_k.unsqueeze(2), sin_k.unsqueeze(2))

        # Scaled dot-product attention
        attn = torch.einsum("bqhd,bnhd->bqhn", Q, K) / math.sqrt(self.dk)  # [B,Q,H,N]
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.einsum("bqhn,bnhd->bqhd", attn, V)  # [B,Q,H,Dh]
        out = self._merge_heads(out)                    # [B,Q,D]
        out = self.out_proj(out)

        y = q_tokens + out
        y = y + self.ffn(y)
        return y


# ---- 一个轻量的 latent 自注意力块（写入后 refine） ----
class LatentSelfAttnBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1, num_layers=1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model, nhead, 4*d_model, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers)
    def forward(self, z):  # [B, M, D]
        return self.enc(z)


# -------------------- Perceiver-IO Encoder (Write) --------------------

class PerceiverIOEncoder(nn.Module):
    """
    写入流程：值+坐标编码 → 预编码 → 频域三带门控 → CrossAttn(Z,X) × L → latent self-attn refine
    Inputs:
      values:  [B, N, Cin]
      x:       [B, N, Cx]
      t:       (可选) [B, N, 1]
      context: (可选) [B, Cctx]
    Return:
      Z: [B, M, D]
    """
    def __init__(
        self,
        coord_dim_x: int,
        in_channels: int,
        d_model: int = 64,
        num_latents: int = 256,
        nhead: int = 4,
        num_write_layers: int = 1,
        fourier_x: int = 16,
        use_time_as_coord: bool = False,
        fourier_t: int = 8,
        dropout: float = 0.1,
        context_dim: int = 0,
        use_input_preencoder: bool = True,
        use_rope: bool = True,                 # 开启空间 RoPE
        latent_refine_layers: int = 1,         # latent 自注意力层数
    ):
        super().__init__()
        self.ff_x = FourierFeatures(coord_dim_x, num_frequencies=fourier_x, sigma=1.0)
        self.use_time_as_coord = use_time_as_coord
        if use_time_as_coord:
            self.ff_t = FourierFeatures(coord_dim=1, num_frequencies=fourier_t, sigma=1.0)

        token_in_dim = in_channels + 2 * fourier_x
        if use_time_as_coord:
            token_in_dim += 2 * fourier_t

        self.use_input_pre = use_input_preencoder
        if use_input_preencoder:
            self.input_pre = nn.Sequential(
                nn.Linear(token_in_dim, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
        else:
            self.input_proj = nn.Linear(token_in_dim, d_model)

        # 频域三带门控（低/中/高）
        self.band_gate = TriBandGate1D(keep_ratio_low=0.25, keep_ratio_mid=0.5)

        # Learnable latents
        self.num_latents = num_latents
        self.d_model = d_model
        self.Z0 = nn.Parameter(torch.randn(1, num_latents, d_model) / math.sqrt(d_model))

        # FiLM by context (e.g., Δt, ν)
        self.context_dim = context_dim
        if context_dim > 0:
            self.film = nn.Linear(context_dim, 2 * d_model)

        # Cross-attn write stack (支持 RoPE)
        self.write_layers = nn.ModuleList([
            CrossAttentionBlock(d_model=d_model, nhead=nhead, dropout=dropout, use_rope=use_rope)
            for _ in range(num_write_layers)
        ])
        # 写入后再做 latent refine
        self.latent_refine = LatentSelfAttnBlock(d_model, nhead, dropout=dropout,
                                                 num_layers=latent_refine_layers)

    def forward(self, values: torch.Tensor, x: torch.Tensor,
                t: torch.Tensor = None, context: torch.Tensor = None):
        """
        values:  [B, N, Cin]
        x:       [B, N, 1] 或 [B, N, Cx]；建议把 x 归一到 [0,1]
        """
        B, N, _ = values.shape
        fx = self.ff_x(x)                 # [B,N,2Fx]
        feats = [values, fx]
        if self.use_time_as_coord:
            assert t is not None, "t required when use_time_as_coord=True"
            ft = self.ff_t(t)
            feats.append(ft)
        tokens = torch.cat(feats, dim=-1) # [B, N, Cin + 2Fx (+2Ft)]

        # 预编码
        if self.use_input_pre:
            X = self.input_pre(tokens)    # [B,N,D]
        else:
            X = self.input_proj(tokens)   # [B,N,D]

        # 频域三带门控（写入前低通+保留中频）
        values_lp = self.band_gate(values)         # [B,N,Cin]
        # 用低通的 values 替代原始 values 的数值信息：把 X 的“values 部分”替换为低通后的 lift
        # 简便做法：追加一条 skip，让 X 融合低通值
        X = X + 0.5 * self.input_pre(torch.cat([values_lp, fx] + ([ft] if self.use_time_as_coord else []), dim=-1))

        # 初始化 latent
        Z = self.Z0.expand(B, self.num_latents, self.d_model)

        # FiLM
        if self.context_dim > 0:
            assert context is not None
            gb = self.film(context)              # [B,2D]
            gamma, beta = torch.chunk(gb, 2, dim=-1)
            Z = (1.0 + torch.tanh(gamma)).unsqueeze(1) * Z + beta.unsqueeze(1)

        # 写入（带 RoPE：用 x 做空间相位）
        x_pos = x[..., :1]  # [B,N,1]
        for layer in self.write_layers:
            # latent 本身没有几何位置，用均匀伪坐标 [0,1]（或可学习坐标）也可以
            z_pos = torch.linspace(0, 1, steps=Z.shape[1], device=Z.device).view(1, -1, 1).expand(B, -1, -1)
            Z = layer(Z, X, x_pos_q=z_pos, x_pos_kv=x_pos)

        # latent refine
        Z = self.latent_refine(Z)
        return Z


# -------------------- Perceiver-IO Decoder (Read, 残差式) --------------------

class PerceiverIODecoderST(nn.Module):
    """
    任意 (x*, t*) 查询；支持残差解码（u = u_base + s * residual）
    输入:
      Z:        [B, M, D]
      x_query:  [B, Q, Cx]  (建议归一 [0,1])
      t_query:  (可选) [B, Q, 1]
      u_base:   (可选) [B, Q, 1]  线性插值或上一帧 u_t(x_query)
    """
    def __init__(
        self,
        coord_dim_x: int,
        d_model: int = 64,
        nhead: int = 4,
        fourier_x: int = 16,
        use_time_as_coord: bool = False,
        fourier_t: int = 8,
        dropout: float = 0.1,
        query_mlp_layers: int = 1,
        out_channels: int = 1,
        use_rope: bool = True,
        residual_decode: bool = True,
        init_scale: float = 0.1,
    ):
        super().__init__()
        self.ff_x = FourierFeatures(coord_dim_x, num_frequencies=fourier_x, sigma=1.0)
        self.use_time_as_coord = use_time_as_coord
        if use_time_as_coord:
            self.ff_t = FourierFeatures(coord_dim=1, num_frequencies=fourier_t, sigma=1.0)

        q_in = 2 * fourier_x + (2 * fourier_t if use_time_as_coord else 0)
        mlp = [nn.Linear(q_in, d_model), nn.GELU()]
        for _ in range(query_mlp_layers - 1):
            mlp += [nn.Linear(d_model, d_model), nn.GELU()]
        self.query_lift = nn.Sequential(*mlp)

        self.read_block = CrossAttentionBlock(d_model=d_model, nhead=nhead, dropout=dropout, use_rope=use_rope)
        self.out_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, out_channels))

        self.residual_decode = residual_decode
        if residual_decode:
            self.res_scale = nn.Parameter(torch.tensor(init_scale))

    def forward(self, Z: torch.Tensor, x_query: torch.Tensor,
                t_query: torch.Tensor = None, u_base: torch.Tensor = None) -> torch.Tensor:
        fx = self.ff_x(x_query)
        feats = [fx]
        if self.use_time_as_coord:
            assert t_query is not None
            feats.append(self.ff_t(t_query))
        q_tokens = torch.cat(feats, dim=-1)      # [B,Q,q_in]
        q_tokens = self.query_lift(q_tokens)     # [B,Q,D]

        # RoPE：用 x_query 做相位，latent 用均匀伪坐标
        B, M, _ = Z.shape
        z_pos = torch.linspace(0, 1, steps=M, device=Z.device).view(1, -1, 1).expand(B, -1, -1)
        y = self.read_block(q_tokens, Z, x_pos_q=x_query[..., :1], x_pos_kv=z_pos)
        residual = self.out_head(y)              # [B,Q,1]

        if self.residual_decode and (u_base is not None):
            return u_base + self.res_scale * residual
        return residual
