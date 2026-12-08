import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- (可直接复用你已有的) Tokenizer / Projector ----------
class GridTokenizer(nn.Module):
    def __init__(self, in_ch=1, dim=96, patch=8):
        super().__init__()
        self.patch = patch
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        self.norm = nn.LayerNorm(dim)
    def forward(self, x):  # x: [B,C,H,W]
        x = self.proj(x)   # [B,D,H',W']
        B,D,Hp,Wp = x.shape
        X = x.flatten(2).transpose(1,2)  # [B,N,D], N=Hp*Wp
        return self.norm(X), (Hp, Wp)

class GridProjector(nn.Module):
    def __init__(self, dim=96, out_ch=1, patch=8):
        super().__init__()
        self.patch = patch
        self.head  = nn.Linear(dim, patch*patch*out_ch)
    def forward(self, X, grid_hw, out_hw):
        B,N,D = X.shape
        Hp,Wp = grid_hw
        H,W   = out_hw
        x = self.head(X).view(B, Hp, Wp, self.patch, self.patch, -1)  # last=out_ch
        x = x.permute(0,5,1,3,2,4).contiguous().view(B, -1, Hp*self.patch, Wp*self.patch)
        return x[:, :, :H, :W]

class SinCos2DPositionalEncoding(nn.Module):
    """
    返回 [B, N, dim] 的 2D 正弦余弦位置编码；要求 dim 能被 4 整除。
    不用 Linear，避免维度不匹配。
    """
    def __init__(self, dim: int, temperature: float = 10000.0):
        super().__init__()
        assert dim % 4 == 0, "pos emb dim must be divisible by 4"
        self.dim = dim
        self.temperature = temperature

    def forward(self, B: int, Hp: int, Wp: int, device):
        # 网格坐标
        y, x = torch.meshgrid(
            torch.arange(Hp, device=device),
            torch.arange(Wp, device=device),
            indexing='ij'
        )  # [Hp, Wp]

        dim_each = self.dim // 4  # 分给 x-sin, x-cos, y-sin, y-cos
        div_term = self.temperature ** (torch.arange(dim_each, device=device).float() * 2.0 / dim_each)

        pos_x = (x[:, :, None].float() / div_term)[..., None]  # [Hp,Wp,dim_each,1]
        pos_y = (y[:, :, None].float() / div_term)[..., None]  # [Hp,Wp,dim_each,1]

        pos_x = torch.cat([pos_x.sin(), pos_x.cos()], dim=-1).flatten(-2)  # [Hp,Wp,2*dim_each]
        pos_y = torch.cat([pos_y.sin(), pos_y.cos()], dim=-1).flatten(-2)  # [Hp,Wp,2*dim_each]

        pe = torch.cat([pos_x, pos_y], dim=-1)  # [Hp,Wp,4*dim_each] = [Hp,Wp,dim]
        pe = pe.view(1, Hp*Wp, self.dim).repeat(B, 1, 1)  # [B,N,dim]
        return pe


# ---------- Global Transformer Blocks ----------
class GlobalAttnBlock(nn.Module):
    def __init__(self, dim, heads=8, ffn_mult=4.0, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(dim, heads, dropout=attn_drop, batch_first=True)
        self.drop1 = nn.Dropout(proj_drop)

        self.norm2 = nn.LayerNorm(dim)
        hid = int(ffn_mult * dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Dropout(proj_drop),
            nn.Linear(hid, dim),
            nn.Dropout(proj_drop),
        )

        self.res_scale = 1.0  # 也可设 0.5 与你保持一致

    def forward(self, X):
        # 全局 self-attention：O(N^2·D)
        Y, _ = self.attn(self.norm1(X), self.norm1(X), self.norm1(X))
        X = X + self.res_scale * self.drop1(Y)
        X = X + self.res_scale * self.ffn(self.norm2(X))
        return X

# ---------- Global Transformer Backbone ----------
class GlobalTransCore(nn.Module):
    """
    纯全局 self-attention 的基线。
    接口与 OpTCore 一致：forward(u) -> y
    """
    def __init__(self,
                 in_ch=1, out_ch=1,
                 dim=128, layers=6, heads=8,
                 patch=8, use_pos_emb=True,
                 ffn_mult=4.0, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.token = GridTokenizer(in_ch, dim, patch)
        self.blocks = nn.ModuleList([
            GlobalAttnBlock(dim, heads=heads, ffn_mult=ffn_mult,
                            attn_drop=attn_drop, proj_drop=proj_drop)
            for _ in range(layers)
        ])
        self.proj = GridProjector(dim, out_ch, patch)
        self.use_pos = use_pos_emb
        if use_pos_emb:
            self.pos_emb = SinCos2DPositionalEncoding(dim)

    def forward(self, u):  # u: [B,C_in,H,W]
        B,C,H,W = u.shape
        X, (Hp, Wp) = self.token(u)          # [B,N,D], N=Hp*Wp
        if self.use_pos:
            X = X + self.pos_emb(B, Hp, Wp, X.device)

        for blk in self.blocks:
            X = blk(X)                        # 全局 self-attn

        y = self.proj(X, (Hp, Wp), (H, W))    # [B,C_out,H,W]
        return y
