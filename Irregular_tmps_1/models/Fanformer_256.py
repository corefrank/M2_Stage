import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- 1) FANLayer：将周期基显式注入特征 ----------
class FANLayer(nn.Module):
    """
    将输入特征映射为 [cos(p), sin(p), act(g)] 并在特征维拼接。
    其中 p、g 由线性变换得到；p 的维度占比由 p_ratio 控制。
    输出维度 = 2 * p_dim + g_dim = out_dim
    """
    def __init__(self, in_dim: int, out_dim: int, p_ratio: float = 0.25, activation: str = "none"):
        super().__init__()
        assert 0.0 < p_ratio < 1.0
        # 让 2*p_dim + g_dim = out_dim
        # 先取 p_dim = floor(p_ratio * out_dim / 2) * 1 (确保 2*p_dim 不超过 out_dim)
        p_dim = int(math.floor(p_ratio * out_dim / 2.0))
        p_dim = max(1, min(p_dim, out_dim // 2))
        g_dim = out_dim - 2 * p_dim
        self.p_dim, self.g_dim = p_dim, g_dim

        self.lin = nn.Linear(in_dim, p_dim + g_dim)  # 先映射到 [p, g]
        if activation == "gelu":
            self.act = nn.GELU()
        elif activation == "silu":
            self.act = nn.SiLU()
        else:
            self.act = nn.Identity()

    def forward(self, x):  # [B, N, Din]
        t = self.lin(x)    # [B, N, p_dim + g_dim]
        p, g = torch.split(t, [self.p_dim, self.g_dim], dim=-1)
        # 周期基
        c = torch.cos(p)
        s = torch.sin(p)
        g = self.act(g)
        # 拼接得到 FAN 特征
        out = torch.cat([c, s, g], dim=-1)  # [B, N, 2*p_dim + g_dim] = [B,N,out_dim]
        return out


# ---------- 2) FAN 投影器：用 FANLayer 代替 Q/K/V 的线性投影 ----------
class FANProjectionQKV(nn.Module):
    """
    先用 FANLayer 做特征增强，再用 3 个线性头生成 Q/K/V。
    这等价于论文/代码里的 use_ATF: True 时，用 FAN 取代 att_proj(Linear)。
    """
    def __init__(self, d_model: int, p_ratio: float = 0.25, fan_activation: str = "none"):
        super().__init__()
        # 输出到同维度 d_model，保持与标准注意力接口一致
        self.fan = FANLayer(d_model, d_model, p_ratio=p_ratio, activation=fan_activation)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):  # [B, N, D]
        f = self.fan(x)    # [B, N, D]
        q = self.q_proj(f)
        k = self.k_proj(f)
        v = self.v_proj(f)
        return q, k, v  # [B,N,D] × 3


# ---------- 3) FANEncoderLayer：自定义 EncoderLayer，替换 Q/K/V 投影 ----------
class FANEncoderLayer(nn.Module):
    """
    等价于 nn.TransformerEncoderLayer 的结构：
    Norm → (FAN投影后的多头注意力) → 残差 → Norm → FFN → 残差
    """
    def __init__(
        self,
        d_model: int,
        nhead: int = 4,
        dim_feedforward: int = None,
        dropout: float = 0.1,
        p_ratio: float = 0.25,         # FAN 周期基占比
        fan_activation: str = "none", # FAN g 分支激活: "none"/"gelu"/"silu"
        attn_dropout: float = 0.0
    ):
        super().__init__()
        if dim_feedforward is None:
            dim_feedforward = 4 * d_model

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # FAN 投影器 + 自实现多头注意力（用 PyTorch 的 scaled_dot_product_attention）
        self.fan_proj = FANProjectionQKV(d_model, p_ratio=p_ratio, fan_activation=fan_activation)
        self.nhead = nhead
        self.d_head = d_model // nhead
        assert d_model % nhead == 0, "d_model must be divisible by nhead"

        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = attn_dropout

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

    def _split_heads(self, x):
        # x: [B, N, D] → [B, nhead, N, d_head]
        B, N, D = x.shape
        x = x.view(B, N, self.nhead, self.d_head).transpose(1, 2)
        return x

    def _merge_heads(self, x):
        # x: [B, nhead, N, d_head] → [B, N, D]
        B, H, N, Dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, N, H * Dh)

    def forward(self, x, attn_mask=None):
        """
        x: [B, N, D]
        """
        # ------ Multi-Head Attention with FAN projection ------
        x_res = x
        x = self.norm1(x)

        # FAN 投影得到 Q/K/V
        q, k, v = self.fan_proj(x)          # [B,N,D] ×3
        q = self._split_heads(q)            # [B,H,N,Dh]
        k = self._split_heads(k)
        v = self._split_heads(v)

        # Scaled dot-product attention（PyTorch 内置实现数值更稳）
        # attn_mask 需要是 [N,N] 或 [B,H,N,N]；此处一般 None
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout,
            is_causal=False
        )                                      # [B,H,N,Dh]

        out = self._merge_heads(out)           # [B,N,D]
        out = self.out_proj(out)               # [B,N,D]
        x = x_res + self.dropout(out)          # 残差

        # ------ FFN ------
        x_res = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = x_res + self.dropout(x)
        return x


# ---------- 4) 替换你的 Transformer1D 的 Encoder ----------
class FANTransformerEncoder(nn.Module):
    """
    相当于 nn.TransformerEncoder 的轻量替代：堆叠多个 FANEncoderLayer
    """
    def __init__(self, layer: FANEncoderLayer, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([layer if i == 0 else
                                     FANEncoderLayer(
                                         d_model=layer.norm1.normalized_shape[0],
                                         nhead=layer.nhead,
                                         dim_feedforward=layer.ffn[0].out_features,
                                         dropout=layer.dropout.p,
                                         p_ratio=layer.fan_proj.fan.p_dim * 2 / (layer.fan_proj.fan.p_dim * 2 + layer.fan_proj.fan.g_dim),
                                         fan_activation="none",
                                         attn_dropout=layer.attn_dropout
                                     )
                                     for i in range(num_layers)])
    def forward(self, x):
        for blk in self.layers:
            x = blk(x)
        return x


class Transformer1D_FAN(nn.Module):
    """
    与你原来的 Transformer1D 等价的接口：
    输入:  x [B, N, input_dim]
    输出: out [B, N]
    内部把 nn.TransformerEncoderLayer 换成 FANEncoderLayer（Q/K/V 投影使用 FAN）
    """
    def __init__(self,
                 input_dim: int,
                 model_dim: int = 64,
                 num_heads: int = 4,
                 num_layers: int = 4,
                 dropout: float = 0.1,
                 p_ratio: float = 0.25,           # FAN 周期基占比
                 fan_activation: str = "none",   # "none"/"gelu"/"silu"
                 attn_dropout: float = 0.0):
        super().__init__()

        # 1) 输入线性投影到 d_model
        self.input_proj = nn.Linear(input_dim, model_dim)

        # 2) 空间位置编码（长度 256；你下采样后 N=256）
        pos_embed = torch.zeros(256, model_dim)
        position = torch.arange(0, 256, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, model_dim, 2).float() * (-math.log(10000.0) / model_dim))
        pos_embed[:, 0::2] = torch.sin(position * div_term[:model_dim // 2])
        if model_dim % 2 == 1:
            pos_embed[:, 1::2] = torch.cos(position * div_term[:model_dim // 2])
        else:
            pos_embed[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pos_embed', pos_embed.unsqueeze(0))  # [1, 256, model_dim]

        # 3) 用 FANEncoderLayer 堆叠 Encoder（论文版位点）
        layer = FANEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=4 * model_dim,
            dropout=dropout,
            p_ratio=p_ratio,
            fan_activation=fan_activation,
            attn_dropout=attn_dropout
        )
        self.encoder = FANTransformerEncoder(layer, num_layers=num_layers)

        # 4) 输出回标量
        self.output_proj = nn.Linear(model_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x:   [B, N, input_dim]   （这里 N=256）
        out: [B, N]
        """
        B, N, _ = x.shape
        x = self.input_proj(x) + self.pos_embed[:, :N, :]     # [B, N, d_model]
        x = self.encoder(x)                                   # [B, N, d_model]
        out = self.output_proj(x).squeeze(-1)                 # [B, N]
        return out

