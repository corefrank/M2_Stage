import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft as fft

# ---------------------------
# FourierMix: lightweight global spectral residual
# ---------------------------

class FourierMix2D(nn.Module):
    """
    Add a global low-frequency residual in Fourier space.
    Operates on feature maps [B, C, H, W]. Keeps only n_modes=(hcut, wcut)
    from rfft2 spectrum, applies learnable *complex* scaling per (C, h, w),
    then inverse FFT and adds back (with learnable gain).
    """
    def __init__(self, channels: int, n_modes=(12, 12), init_scale: float = 1e-2):
        super().__init__()
        self.channels = channels
        self.hcut, self.wcut = n_modes
        # complex weights as (real, imag)
        self.weight = nn.Parameter(torch.zeros(channels, self.hcut, self.wcut, 2))
        nn.init.normal_(self.weight, mean=0.0, std=init_scale)
        # residual gain (learnable scalar) for stability & easy ablation
        self.gain = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        assert C == self.channels, f"FourierMix2D expected C={self.channels}, got {C}"
        # rfft2 output shape: [B, C, H, W//2+1] (complex)
        X = fft.rfft2(x, norm="ortho")
        # allocate zero spectrum and fill low-freq block
        Hf, Wf = X.shape[-2], X.shape[-1]
        hcut = min(self.hcut, Hf)
        wcut = min(self.wcut, Wf)
        # prepare complex weights
        w = torch.complex(self.weight[..., 0], self.weight[..., 1])  # [C, hcut, wcut]
        w = w[:C, :hcut, :wcut]
        # scale low-frequency coefficients
        # broadcast to batch: [B, C, hcut, wcut]
        X_low = X[:, :, :hcut, :wcut]
        X_low_mod = X_low * (1.0 + w)  # (1 + w) ~ identity + small complex correction
        # write back
        X = X.clone()
        X[:, :, :hcut, :wcut] = X_low_mod
        # inverse FFT
        x_ifft = fft.irfft2(X, s=(H, W), norm="ortho")
        # residual fusion with learnable gain
        return x + torch.tanh(self.gain) * x_ifft

# ---------------------------
# 基础组件
# ---------------------------

class PatchEmbed(nn.Module):
    """Conv patch embedding: [B,C,H,W] -> [B, HW/P^2, C_emb] & (H/P, W/P)"""
    def __init__(self, in_ch=3, embed_dim=96, patch_size=8):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size, padding=0)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x: [B,C,H,W] -> [B, embed_dim, H/P, W/P] -> [B, HW', C]
        x = self.proj(x)
        B, C, Hp, Wp = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, Np, C]
        x = self.norm(x)
        return x, Hp, Wp

class PatchMerging(nn.Module):
    """2x downsample: [B, H*W, C] -> [B, H/2*W/2, C_out]"""
    def __init__(self, dim, out_dim=None):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, out_dim or 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        assert N == H * W
        x = x.view(B, H, W, C)
        # 2x2 邻域拼接
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)  # [B, H/2, W/2, 4C]
        H2, W2 = H // 2, W // 2
        x = x.view(B, H2 * W2, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)  # [B, H2*W2, C_out]
        return x, H2, W2

def window_partition(x, window_size):
    # x: [B, H, W, C] -> [num_win*B, ws, ws, C]
    B, H, W, C = x.shape
    ws = window_size
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws, ws, C)
    return x

def window_reverse(windows, window_size, H, W):
    # windows: [num_win*B, ws, ws, C] -> [B, H, W, C]
    ws = window_size
    B = int(windows.shape[0] / (H // ws * W // ws))
    x = windows.view(B, H // ws, W // ws, ws, ws, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class WindowAttention(nn.Module):
    """Swin-style window attention with relative position bias."""
    def __init__(self, dim, window_size=4, num_heads=4, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.dim = dim
        self.ws = window_size
        self.heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # 相对位置偏置表
        coords_h = torch.arange(self.ws)
        coords_w = torch.arange(self.ws)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))  # [2, ws, ws]
        coords_flatten = torch.flatten(coords, 1)  # [2, ws*ws]
        rel_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # [2, N, N]
        rel_coords = rel_coords.permute(1, 2, 0).contiguous()  # [N, N, 2]
        rel_coords[:, :, 0] += self.ws - 1
        rel_coords[:, :, 1] += self.ws - 1
        rel_coords[:, :, 0] *= 2 * self.ws - 1
        relative_position_index = rel_coords.sum(-1)  # [N, N]
        self.register_buffer("relative_position_index", relative_position_index)

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * self.ws - 1) * (2 * self.ws - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None):
        # x: [num_win*B, ws*ws, C]
        Bn, N, C = x.shape
        qkv = self.qkv(x).reshape(Bn, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [Bn, heads, N, head_dim]

        attn = (q * self.scale) @ k.transpose(-2, -1)  # [Bn, heads, N, N]
        rel_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            N, N, -1
        )  # [N,N,heads]
        rel_bias = rel_bias.permute(2, 0, 1).unsqueeze(0)  # [1, heads, N, N]
        attn = attn + rel_bias

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(Bn // nw, nw, self.heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.heads, N, N)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(Bn, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class SwinBlock(nn.Module):
    """一个标准 Swin Block：普通窗口或 Shifted 窗口；mask 在 forward 懒计算"""
    def __init__(self, dim, input_resolution, num_heads, window_size=4, shift_size=0, mlp_ratio=4.0, drop=0.0, attn_drop=0.0):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.ws = window_size
        self.shift = shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size=window_size, num_heads=num_heads, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio, drop)

    @torch.no_grad()
    def _build_attn_mask(self, H, W, device):
        if self.shift == 0:
            return None
        ws = self.ws
        Hp = int(math.ceil(H / ws)) * ws
        Wp = int(math.ceil(W / ws)) * ws

        img_mask = torch.zeros((1, Hp, Wp, 1), device=device)  # [1, Hp, Wp, 1]
        cnt = 0
        for h in range(0, Hp, ws):
            for w in range(0, Wp, ws):
                img_mask[:, h:h+ws, w:w+ws, :] = cnt
                cnt += 1

        # shift
        mask = torch.roll(img_mask, shifts=(-self.shift, -self.shift), dims=(1, 2))
        mask_windows = window_partition(mask, ws)  # [num_win, ws, ws, 1]
        mask_windows = mask_windows.view(-1, ws*ws)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask  # [num_win, N, N]

    def forward(self, x, H, W):
        B, N, C = x.shape
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # 环形 padding（适配周期边界）
        pad_h = (self.ws - H % self.ws) % self.ws
        pad_w = (self.ws - W % self.ws) % self.ws
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h), mode='circular')
        Hp, Wp = x.shape[1], x.shape[2]

        # Shift
        if self.shift > 0:
            x = torch.roll(x, shifts=(-self.shift, -self.shift), dims=(1, 2))

        # 窗口划分
        x_windows = window_partition(x, self.ws)  # [num_win*B, ws, ws, C]
        x_windows = x_windows.view(-1, self.ws*self.ws, C)  # [*, Nw, C]

        # 构建 mask（forward 懒计算）
        attn_mask = self._build_attn_mask(H, W, x.device) if self.shift > 0 else None

        # Attention
        x_windows = self.attn(x_windows, mask=attn_mask)

        # 还原
        x_windows = x_windows.view(-1, self.ws, self.ws, C)
        x = window_reverse(x_windows, self.ws, Hp, Wp)

        # 逆 Shift
        if self.shift > 0:
            x = torch.roll(x, shifts=(self.shift, self.shift), dims=(1, 2))

        # 去掉 padding
        x = x[:, :H, :W, :].contiguous().view(B, H*W, C)

        # 残差
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x

# ---------------------------
# 编码器/解码器构件
# ---------------------------

class BasicLayer(nn.Module):
    """一层分辨率：一对 W-MSA / SW-MSA 交替的 Swin blocks"""
    def __init__(self, dim, input_resolution, depth, num_heads, window_size=4, mlp_ratio=4.0, drop=0.0, attn_drop=0.0):
        super().__init__()
        H, W = input_resolution if input_resolution is not None else (None, None)
        blocks = []
        for i in range(depth):
            shift = 0 if (i % 2 == 0) else window_size // 2
            blocks.append(
                SwinBlock(dim, (H, W), num_heads, window_size, shift, mlp_ratio, drop, attn_drop)
            )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, H, W):
        for blk in self.blocks:
            x = blk(x, H, W)
        return x

class PatchExpand(nn.Module):
    """上采样：把 token map 还原到更高分辨率（逆 PatchMerging）"""
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, 2 * 2 * dim_out, bias=False)  # 像素重排
        self.norm = nn.LayerNorm(dim_out)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = self.proj(x)  # [B,N,4*dim_out]
        x = x.view(B, H, W, 2, 2, -1)  # pixel shuffle
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()  # [B,dim_out,H,2,W,2]
        x = x.view(B, -1, H*2, W*2)  # [B,dim_out,H*2,W*2]
        # 展平回 token
        x = x.flatten(2).transpose(1, 2)  # [B, H'*W', dim_out]
        x = self.norm(x)
        return x, H*2, W*2

class PatchUnembed(nn.Module):
    """把 L0 token map 真正还原为像素网格 (PixelShuffle 思想)"""
    def __init__(self, dim_in, out_ch=1, patch_size=8):
        super().__init__()
        self.p = patch_size
        self.proj = nn.Linear(dim_in, out_ch * (patch_size ** 2), bias=False)

    def forward(self, x, Ht, Wt):  # x: [B, Ht*Wt, C]
        B, N, C = x.shape
        p = self.p
        x = self.proj(x)                           # [B, N, out_ch*p*p]
        x = x.view(B, Ht, Wt, -1, p, p)            # [B,Ht,Wt,out_ch,p,p]
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        x = x.view(B, -1, Ht * p, Wt * p)          # [B, out_ch, H, W]
        return x

class DecoderStage(nn.Module):
    """上采 + 跳连融合 + Swin 细化"""
    def __init__(self, dim_in, dim_skip, dim_out,
                 window_size=4, depth=1, num_heads=4, mlp_ratio=4.0):
        super().__init__()
        self.up = PatchExpand(dim_in, dim_out)          # 上采 (H,W)*2, C->dim_out
        self.fuse = nn.Linear(dim_out + dim_skip, dim_out)
        # 上采后 Swin 细化（可设 depth=1~2）
        self.refine = BasicLayer(dim_out, (None, None), depth=depth,
                                 num_heads=num_heads, window_size=window_size,
                                 mlp_ratio=mlp_ratio)

    def forward(self, x, H, W, skip, Hs, Ws):
        # x: [B, H*W, Cin] at low-res
        x, Hu, Wu = self.up(x, H, W)                 # -> [B, (2H*2W), Cout]
        # 融合同尺度 skip
        x = torch.cat([x, skip], dim=-1)             # concat token 通道维
        x = self.fuse(x)
        # Swin 细化
        x = self.refine(x, Hs, Ws)
        return x, Hs, Ws

# ---------------------------
# 主模型：Swin-style Multi-Scale Operator + FourierMix residuals
# ---------------------------

class SwinOperator2D(nn.Module):
    """
    Swin-style 多尺度算子 + 频域残差增强（FourierMix）
    输入:  [B, in_ch, H, W]
    输出:  [B, out_ch, H, W]
    """
    def __init__(
        self,
        in_ch=3, out_ch=1,
        embed_dim=96,
        depths=(2, 2, 4),         # L0, L1, L2
        num_heads=(3, 6, 12),
        window_sizes=(4, 4, 2),
        mlp_ratio=4.0,
        patch_size=8,
        fourier_modes=((12,12), (8,8), (4,4)),   # low-freq kept per encoder stage
        use_fourier=True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.use_fourier = use_fourier
        C0, C1, C2 = embed_dim, embed_dim*2, embed_dim*4

        # Stem
        self.patch_embed = PatchEmbed(in_ch, embed_dim, patch_size)
        self.pos_drop = nn.Identity()

        # Encoder levels
        self.layer0 = BasicLayer(C0, (None, None), depth=depths[0], num_heads=num_heads[0],
                                 window_size=window_sizes[0], mlp_ratio=mlp_ratio)
        self.merge0 = PatchMerging(C0, out_dim=C1)

        self.layer1 = BasicLayer(C1, (None, None), depth=depths[1], num_heads=num_heads[1],
                                 window_size=window_sizes[1], mlp_ratio=mlp_ratio)
        self.merge1 = PatchMerging(C1, out_dim=C2)

        self.layer2 = BasicLayer(C2, (None, None), depth=depths[2], num_heads=num_heads[2],
                                 window_size=window_sizes[2], mlp_ratio=mlp_ratio)

        # Fourier residual mixers (encoder stages)
        if use_fourier:
            self.fmix0 = FourierMix2D(C0, n_modes=fourier_modes[0])
            self.fmix1 = FourierMix2D(C1, n_modes=fourier_modes[1])
            self.fmix2 = FourierMix2D(C2, n_modes=fourier_modes[2])
        else:
            self.fmix0 = self.fmix1 = self.fmix2 = nn.Identity()

        # Decoder（对称式）
        self.dec1 = DecoderStage(dim_in=C2, dim_skip=C1, dim_out=C1,
                                 window_size=window_sizes[1], depth=1, num_heads=num_heads[1], mlp_ratio=mlp_ratio)
        self.dec0 = DecoderStage(dim_in=C1, dim_skip=C0, dim_out=C0,
                                 window_size=window_sizes[0], depth=1, num_heads=num_heads[0], mlp_ratio=mlp_ratio)
        self.unembed = PatchUnembed(dim_in=C0, out_ch=out_ch, patch_size=patch_size)

    @staticmethod
    def _tokens_to_map(x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        # [B, H*W, C] -> [B, C, H, W]
        B, N, C = x.shape
        return x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def _map_to_tokens(x: torch.Tensor) -> torch.Tensor:
        # [B, C, H, W] -> [B, H*W, C]
        B, C, H, W = x.shape
        return x.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)

    def forward(self, x):
        # x: [B,in_ch,H,W]，H,W 需为 patch_size 的整数倍
        B, C, H, W = x.shape
        assert H % self.patch_size == 0 and W % self.patch_size == 0, "H/W必须是patch_size的整数倍"

        # Stem
        x, H0, W0 = self.patch_embed(x)    # [B, H0*W0, C0] with H0=H/P, W0=W/P
        x = self.pos_drop(x)

        # L0
        x0 = self.layer0(x, H0, W0)        # [B, H0*W0, C0]
        if self.use_fourier:
            f0 = self._tokens_to_map(x0, H0, W0)            # [B,C0,H0,W0]
            f0 = self.fmix0(f0)
            x0 = self._map_to_tokens(f0)
        x1, H1, W1 = self.merge0(x0, H0, W0)  # [B, H1*W1, C1]

        # L1
        x1 = self.layer1(x1, H1, W1)       # [B, H1*W1, C1]
        if self.use_fourier:
            f1 = self._tokens_to_map(x1, H1, W1)
            f1 = self.fmix1(f1)
            x1 = self._map_to_tokens(f1)
        x2, H2, W2 = self.merge1(x1, H1, W1)  # [B, H2*W2, C2]

        # L2
        x2 = self.layer2(x2, H2, W2)       # [B, H2*W2, C2]
        if self.use_fourier:
            f2 = self._tokens_to_map(x2, H2, W2)
            f2 = self.fmix2(f2)
            x2 = self._map_to_tokens(f2)

        # Decoder：逐级上采 + 跳连 + 细化
        y1, H1u, W1u = self.dec1(x2, H2, W2, skip=x1, Hs=H1, Ws=W1)   # -> L1 分辨率
        y0, H0u, W0u = self.dec0(y1, H1, W1, skip=x0, Hs=H0, Ws=W0)   # -> L0 分辨率

        # 真·像素重建（不靠插值）
        y = self.unembed(y0, H0, W0)  # [B, out_ch, H, W]
        return y
