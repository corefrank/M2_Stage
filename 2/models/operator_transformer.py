import torch, torch.nn as nn, torch.nn.functional as F

# ---------- 1) Tokenizer / Projector ----------
class GridTokenizer(nn.Module):
    """Conv patch embedding → grid tokens on a fixed lattice."""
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
    """Tokens back to image using linear head → reshape to grid → upsample to original size."""
    def __init__(self, dim=96, out_ch=1, patch=8):
        super().__init__()
        self.patch = patch
        self.head  = nn.Linear(dim, patch*patch*out_ch)
    def forward(self, X, grid_hw, out_hw):
        B,N,D = X.shape
        Hp,Wp = grid_hw
        H,W   = out_hw
        x = self.head(X).view(B, Hp, Wp, self.patch, self.patch, -1)  # last = out_ch
        x = x.permute(0,5,1,3,2,4).contiguous().view(B, -1, Hp*self.patch, Wp*self.patch)
        return x[:, :, :H, :W]  # crop if not divisible

# ---------- 2) Local windows ----------
def make_local_windows(X, H, W, ws):
    # X: [B,N,D] with N=H*W
    B,N,D = X.shape
    Xg = X.view(B, H, W, D)
    gh, gw = H // ws, W // ws
    Xw = Xg[:, :gh*ws, :gw*ws].contiguous().view(B, gh, ws, gw, ws, D)
    Xw = Xw.permute(0,1,3,2,4,5).contiguous().view(B, gh*gw, ws*ws, D)  # [B,nw,Tw,D]
    return Xw, gh, gw

def reverse_local_windows(Xw, ws, gh, gw, H, W):
    B, nw, Tw, D = Xw.shape
    Xw = Xw.view(B, gh, gw, ws, ws, D).permute(0,1,3,2,4,5).contiguous()
    Xg = Xw.view(B, gh*ws, gw*ws, D)
    # pad back to H×W if needed
    pad_h, pad_w = H - Xg.size(1), W - Xg.size(2)
    if pad_h>0 or pad_w>0:
        Xg = F.pad(Xg, (0,0,0,pad_w,0,pad_h))  # pad W then H
    X = Xg.view(B, H*W, D)
    return X

# ---------- 3) Sparse global anchors ----------
class AnchorPool(nn.Module):
    """Downsample tokens to K anchors via average pooling on grid."""
    def __init__(self, in_hw_stride=4):
        super().__init__()
        self.stride = in_hw_stride
    def forward(self, X, H, W):
        # reshape to [B,D,H,W] then pool
        B,N,D = X.shape
        Xg = X.view(B, H, W, D).permute(0,3,1,2).contiguous()   # [B,D,H,W]
        Y = F.avg_pool2d(Xg, kernel_size=self.stride, stride=self.stride)  # [B,D,H',W']
        B,D,Hp,Wp = Y.shape
        A = Y.permute(0,2,3,1).contiguous().view(B, Hp*Wp, D)   # [B,K,D]
        return A  # K = (H/stride)*(W/stride)

# ---------- 4) Operator blocks ----------
class PreNormMHA(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mha  = nn.MultiheadAttention(dim, heads, batch_first=True)
    def forward(self, X, KV=None):
        Xn = self.norm(X)
        if KV is None:
            Y, _ = self.mha(Xn, Xn, Xn)          # self-attn
        else:
            K,V = KV, KV
            Y, _ = self.mha(Xn, K, V)            # cross-attn to anchors
        return X + 0.5 * Y                        # residual with scale 0.5

class FFN(nn.Module):
    def __init__(self, dim, mult=2.0):
        super().__init__()
        hid = int(mult*dim)
        self.norm = nn.LayerNorm(dim)
        self.fc1  = nn.Linear(dim, hid*2)  # SwiGLU
        self.fc2  = nn.Linear(hid, dim)
    def forward(self, X):
        Xn = self.norm(X)
        U,V = self.fc1(Xn).chunk(2, dim=-1)
        Y = F.silu(U) * V
        return X + 0.5 * self.fc2(Y)

class OpBlock(nn.Module):
    """Local window self-attn + sparse global cross-attn (anchors) + FFN."""
    def __init__(self, dim, heads=4, win=8, anchor_stride=4):
        super().__init__()
        self.win = win
        self.local = PreNormMHA(dim, heads)
        self.global_attn = PreNormMHA(dim, heads)
        self.anchors = AnchorPool(anchor_stride)
        self.ffn = FFN(dim, mult=2.0)

    def forward(self, X, H, W):
        # Local block-diagonal attention in windows
        Xw, gh, gw = make_local_windows(X, H, W, self.win)   # [B,nw,Tw,D]
        B,nw,Tw,D = Xw.shape
        Xw = Xw.view(B*nw, Tw, D)
        Xw = self.local(Xw)                                  # window self-attn
        Xw = Xw.view(B, nw, Tw, D)
        X  = reverse_local_windows(Xw, self.win, gh, gw, H, W)

        # Sparse global via anchors (cross-attn)
        A = self.anchors(X, H, W)                            # [B,K,D]
        X = self.global_attn(X, KV=A)

        # FFN
        X = self.ffn(X)
        return X

# ---------- 5) Backbone ----------
class OpTCore(nn.Module):
    """New Operator Transformer backbone (no Swin, no Δt)."""
    def __init__(self, in_ch=1, out_ch=1, dim=128, layers=6, heads=4, patch=8, win=8, anchor_stride=4):
        super().__init__()
        self.token = GridTokenizer(in_ch, dim, patch)
        self.blocks = nn.ModuleList([OpBlock(dim, heads, win, anchor_stride) for _ in range(layers)])
        self.proj   = GridProjector(dim, out_ch, patch)

    def forward(self, u):  # u: [B,C_in,H,W]
        B,C,H,W = u.shape
        X, (Hp, Wp) = self.token(u)
        for blk in self.blocks:
            X = blk(X, Hp, Wp)
        y = self.proj(X, (Hp, Wp), (H, W))  # [B,C_out,H,W]
        return y
