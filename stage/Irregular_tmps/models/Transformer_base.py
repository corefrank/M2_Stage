import torch
import torch.nn as nn
import torch.nn.functional as F

# 若你的环境没有 nn.RMSNorm，请替换为自定义实现
RMSNorm = nn.RMSNorm


class SwiGLUFFN(nn.Module):
    """
    SwiGLU 前馈层:
      输入:  x ∈ R^{B×N×D}
      计算:  D → 2H → 分成 (A,B) 各 H;  SwiGLU(A,B)=A ⊗ SiLU(B);  H → D
    其中 H = dim_feedforward // 2，要求 dim_feedforward 为偶数
    """
    def __init__(self, d_model: int, dim_feedforward: int, dropout: float):
        super().__init__()
        # 确保能均分给 (A, B)
        assert dim_feedforward % 2 == 0, \
            f"dim_feedforward 必须为偶数，当前为 {dim_feedforward}"
        hidden = dim_feedforward // 2

        self.w_in   = nn.Linear(d_model, 2 * hidden)  # D → 2H
        self.w_out  = nn.Linear(hidden, d_model)      # H → D
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D]
        a, b = self.w_in(x).chunk(2, dim=-1)   # 各 [B, N, H]
        x = a * F.silu(b)                      # SwiGLU
        x = self.dropout(x)
        x = self.w_out(x)                      # [B, N, D]
        x = self.dropout(x)
        return x


class EncoderBlock(nn.Module):
    """
    Pre-Norm Transformer Encoder Block:
      x = x + SA(RMSNorm(x))
      x = x + FFN(RMSNorm(x))
    注意力用官方 nn.MultiheadAttention (batch_first=True)
    归一化用 nn.RMSNorm
    FFN 用自定义 SwiGLU
    """
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn  = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.ffn   = SwiGLUFFN(d_model, dim_feedforward, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-Attention 子层
        x_norm   = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + self.drop1(attn_out)

        # FFN 子层（SwiGLU）
        x_norm = self.norm2(x)
        x = x + self.ffn(x_norm)
        return x


class Transformer1D(nn.Module):
    """
    1D Transformer Encoder（RMSNorm + SwiGLU 版本）
    输入:  x ∈ R^{B×N×input_dim}
    输出:  y ∈ R^{B×N}  （每个点一个标量）
    """
    def __init__(
        self,
        input_dim: int,
        model_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 4,
        dim_ff_mult: int = 4,          # 新增：FFN 宽度倍数，dim_feedforward = dim_ff_mult * model_dim
        dropout: float = 0.1,
        max_len: int = 1024            # 位置编码支持的最大 N
    ):
        super().__init__()

        # 输入投影
        self.input_proj = nn.Linear(input_dim, model_dim)

        # 可学习绝对位置编码（如果 N 可能>max_len，记得调大或改成可插值/相对位置）
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, model_dim))

        # 堆叠编码层
        dim_feedforward = dim_ff_mult * model_dim
        self.layers = nn.ModuleList([
            EncoderBlock(model_dim, num_heads, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])

        # 输出头：每个位置回归 1 个标量
        self.output_proj = nn.Linear(model_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, N, input_dim]
        return: [B, N]
        """
        B, N, _ = x.shape
        # 投影 + 位置编码
        x = self.input_proj(x) + self.pos_embed[:, :N, :]   # [B, N, D]

        # Transformer 编码
        for layer in self.layers:
            x = layer(x)                                    # [B, N, D]

        # 输出到标量
        out = self.output_proj(x).squeeze(-1)               # [B, N]
        return out
