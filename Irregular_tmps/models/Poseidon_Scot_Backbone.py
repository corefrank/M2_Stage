"""
Poseidon / ScOT backbone (faithful, ready-to-train)

Dependencies:
  - torch >= 2.1
  - transformers >= 4.35 (uses Swinv2Attention utilities)

Key features:
  • SwinV2-style hierarchical encoder + mirrored decoder (UNet-like)
  • Conditional LayerNorm(time) for temporal conditioning
  • Optional ConvNeXt/ResNet residual skip blocks (time-conditioned)
  • Frequency-domain up/down sampling for resolution alignment
  • Patch (de)tokenization via Conv2d / ConvTranspose2d
  • Built-in L1/L2 loss and optional channel-sliced normalized loss

Usage (example):
  from poseidon_scot_backbone import ScOT, ScOTConfig
  cfg = ScOTConfig(image_size=64, patch_size=4, num_channels=3, num_out_channels=1,
                   embed_dim=96, depths=[2,2,6,2], num_heads=[3,6,12,24],
                   use_conditioning=True, learn_residual=False)
  model = ScOT(cfg)
  B, C, H, W = 4, 3, 64, 64
  x = torch.randn(B, C, H, W)
  t = torch.tensor([1.0]*B)  # conditioning scalar (e.g., Δt or absolute time)
  out = model(pixel_values=x, time=t)
  y = out.output                             # [B, num_out_channels, H, W]
  loss = model(pixel_values=x, time=t, labels=torch.randn(B, 1, H, W)).loss
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union
import collections
import math

import torch
from torch import nn
from transformers import PretrainedConfig
from transformers.models.swinv2.modeling_swinv2 import (
    Swinv2Attention,
    Swinv2DropPath,
    Swinv2Intermediate,
    Swinv2Output,
    window_partition,
    window_reverse,
)
from transformers import Swinv2PreTrainedModel
from transformers.utils import ModelOutput


# -------------------------------
# Outputs & Config
# -------------------------------
@dataclass
class ScOTOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    output: torch.FloatTensor = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    reshaped_hidden_states: Optional[Tuple[torch.FloatTensor]] = None


class ScOTConfig(PretrainedConfig):
    model_type = "swinv2"
    attribute_map = {"num_attention_heads": "num_heads", "num_hidden_layers": "num_layers"}

    def __init__(
        self,
        image_size=224,
        patch_size=4,
        num_channels=3,
        num_out_channels=1,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        skip_connections=[True, True, True],  # number or bool per stage-1 (for 4-stage encoder)
        window_size=7,  #default 7 
        mlp_ratio=4.0,
        qkv_bias=True,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        drop_path_rate=0.1,
        hidden_act="gelu",
        use_absolute_embeddings=False,
        initializer_range=0.02,
        layer_norm_eps=1e-5,
        p=2,  # loss: 1 for L1, 2 for L2
        channel_slice_list_normalized_loss=None,
        residual_model="convnext",  # "convnext" or "resnet"
        use_conditioning=False,
        learn_residual=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.num_out_channels = num_out_channels
        self.embed_dim = embed_dim
        self.depths = depths
        self.num_layers = len(depths)
        self.num_heads = num_heads
        self.skip_connections = skip_connections
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.drop_path_rate = drop_path_rate
        self.hidden_act = hidden_act
        self.use_absolute_embeddings = use_absolute_embeddings
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.p = p
        self.channel_slice_list_normalized_loss = channel_slice_list_normalized_loss
        self.residual_model = residual_model
        self.use_conditioning = use_conditioning
        self.learn_residual = learn_residual if use_conditioning else False
        # channel dim after last encoder stage
        self.hidden_size = int(embed_dim * 2 ** (len(depths) - 1))
        # pretrained swinv2 window sizes (kept for API compatibility)
        self.pretrained_window_sizes = (0, 0, 0, 0)


# -------------------------------
# Norms (standard & conditional)
# -------------------------------
class LayerNorm(nn.LayerNorm):
    def forward(self, x, time=None):
        return super().forward(x)


class ConditionalLayerNorm(nn.Module):
    """Time-conditioned LayerNorm: γ(t), β(t) are learned from a scalar time."""
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Linear(1, dim)
        self.bias = nn.Linear(1, dim)

    def forward(self, x, time: Optional[torch.Tensor]):
        # x: [B, L, C] or [B, H, W, C]
        mean = x.mean(dim=-1, keepdim=True)
        var = (x * x).mean(dim=-1, keepdim=True) - mean * mean
        x = (x - mean) / (var + self.eps).sqrt()
        if time is None:
            return x
        time = time.reshape(-1, 1).type_as(x)
        w = self.weight(time).unsqueeze(1)
        b = self.bias(time).unsqueeze(1)
        if x.dim() == 4:  # [B,H,W,C]
            w = w.unsqueeze(1)
            b = b.unsqueeze(1)
        return w * x + b


# -------------------------------
# Residual Skip Blocks (ConvNeXt/ResNet)
# -------------------------------
class ConvNeXtBlock(nn.Module):
    def __init__(self, config: ScOTConfig, dim: int, drop_path: float = 0.0, layer_scale_init_value: float = 1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        layer_norm = ConditionalLayerNorm if config.use_conditioning else LayerNorm
        self.norm = layer_norm(dim, eps=config.layer_norm_eps)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones(dim)) if layer_scale_init_value > 0 else None
        )
        self.drop_path = Swinv2DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x, time=None):
        B, L, C = x.shape
        S = int(math.floor(L ** 0.5))
        residual = x
        x = x.reshape(B, S, S, C).permute(0, 3, 1, 2)  # B,C,H,W
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)                      # B,H,W,C
        x = self.norm(x, time)
        x = self.pwconv2(self.act(self.pwconv1(x)))
        if self.gamma is not None:
            x = self.gamma * x
        x = x.reshape(B, L, C)
        return residual + self.drop_path(x)


class ResNetBlock(nn.Module):
    def __init__(self, config: ScOTConfig, dim: int):
        super().__init__()
        k = 3; p = (k - 1) // 2
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=k, stride=1, padding=p)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=k, stride=1, padding=p)
        self.bn1 = nn.BatchNorm2d(dim)
        self.bn2 = nn.BatchNorm2d(dim)

    def forward(self, x, time=None):
        B, L, C = x.shape
        S = int(math.floor(L ** 0.5))
        residual = x
        x = x.reshape(B, S, S, C).permute(0, 3, 1, 2)
        x = torch.nn.functional.leaky_relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = x.permute(0, 2, 3, 1).reshape(B, L, C)
        return residual + x


# -------------------------------
# Patch Embedding / Recovery
# -------------------------------
class ScOTPatchEmbeddings(nn.Module):
    def __init__(self, config: ScOTConfig):
        super().__init__()
        img, patch = config.image_size, config.patch_size
        C, D = config.num_channels, config.embed_dim
        img = (img, img) if not isinstance(img, collections.abc.Iterable) else img
        patch = (patch, patch) if not isinstance(patch, collections.abc.Iterable) else patch
        self.image_size = img
        self.patch_size = patch
        self.num_channels = C
        self.grid_size = (img[0] // patch[0], img[1] // patch[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.projection = nn.Conv2d(C, D, kernel_size=patch, stride=patch)

    def maybe_pad(self, x, H, W):
        if W % self.patch_size[1] != 0:
            x = nn.functional.pad(x, (0, self.patch_size[1] - W % self.patch_size[1]))
        if H % self.patch_size[0] != 0:
            x = nn.functional.pad(x, (0, 0, 0, self.patch_size[0] - H % self.patch_size[0]))
        return x

    def forward(self, pixel_values: torch.FloatTensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        _, C, H, W = pixel_values.shape
        if C != self.num_channels:
            raise ValueError("Channel mismatch between input and config.num_channels")
        x = self.maybe_pad(pixel_values, H, W)
        x = self.projection(x)  # [B,D,H/P,W/P]
        _, D, Hp, Wp = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B,N,D]
        return x, (Hp, Wp)


class ScOTEmbeddings(nn.Module):
    def __init__(self, config: ScOTConfig, use_mask_token: bool = False):
        super().__init__()
        self.patch_embeddings = ScOTPatchEmbeddings(config)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim)) if use_mask_token else None
        self.position_embeddings = (
            nn.Parameter(torch.zeros(1, self.patch_embeddings.num_patches, config.embed_dim))
            if config.use_absolute_embeddings else None
        )
        layer_norm = ConditionalLayerNorm if config.use_conditioning else LayerNorm
        self.norm = layer_norm(config.embed_dim)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(
        self,
        pixel_values: torch.FloatTensor,
        bool_masked_pos: Optional[torch.BoolTensor] = None,
        time: Optional[torch.FloatTensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        x, out_dims = self.patch_embeddings(pixel_values)
        x = self.norm(x, time)
        B, N, D = x.size()
        if bool_masked_pos is not None and self.mask_token is not None:
            mask_tokens = self.mask_token.expand(B, N, -1)
            mask = bool_masked_pos.unsqueeze(-1).type_as(mask_tokens)
            x = x * (1.0 - mask) + mask_tokens * mask
        if self.position_embeddings is not None:
            x = x + self.position_embeddings
        return self.dropout(x), out_dims


# -------------------------------
# Core Swin Block (with caching & dynamic window)
# -------------------------------
class ScOTLayer(nn.Module):
    def __init__(
        self,
        config: ScOTConfig,
        dim: int,
        input_resolution: Tuple[int, int],
        num_heads: int,
        drop_path: float = 0.0,
        shift_size: int = 0,
        pretrained_window_size: int = 0,
    ):
        super().__init__()
        self.config = config
        self.shift_size = shift_size
        self.window_size = config.window_size
        self.input_resolution = input_resolution
        self._set_shift_and_window_size(input_resolution)

        self.attention = Swinv2Attention(
            config=config,
            dim=dim,
            num_heads=num_heads,
            window_size=self.window_size,
            pretrained_window_size=(pretrained_window_size, pretrained_window_size),
        )
        layer_norm = ConditionalLayerNorm if config.use_conditioning else LayerNorm
        self.layernorm_before = layer_norm(dim, eps=config.layer_norm_eps)
        self.drop_path = Swinv2DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.intermediate = Swinv2Intermediate(config, dim)
        self.output = Swinv2Output(config, dim)
        self.layernorm_after = layer_norm(dim, eps=config.layer_norm_eps)

        self._attn_mask_cache = {}
        self._pad_cache = {}

    def _set_shift_and_window_size(self, input_resolution: Tuple[int, int]):
        ws = self.window_size if isinstance(self.window_size, collections.abc.Iterable) else (self.window_size, self.window_size)
        ss = self.shift_size if isinstance(self.shift_size, collections.abc.Iterable) else (self.shift_size, self.shift_size)
        H = int(input_resolution[0] if not torch.is_tensor(input_resolution[0]) else input_resolution[0].item())
        self.window_size = H if H <= ws[0] else ws[0]
        self.shift_size = 0 if H <= self.window_size else ss[0]

    def _get_attn_mask(self, H, W, dtype):
        key = (H, W, self.shift_size, self.window_size, dtype)
        if key in self._attn_mask_cache:
            return self._attn_mask_cache[key]
        if self.shift_size > 0:
            img_mask = torch.zeros((1, H, W, 1), dtype=dtype)
            hs = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
            ws = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
            cnt = 0
            for h in hs:
                for w in ws:
                    img_mask[:, h, w, :] = cnt; cnt += 1
            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, 0.0)
        else:
            attn_mask = None
        self._attn_mask_cache[key] = attn_mask
        return attn_mask

    def _maybe_pad(self, x, H, W):
        key = (H, W, self.window_size)
        if key in self._pad_cache:
            pv = self._pad_cache[key]
            if pv[3] > 0 or pv[5] > 0:
                x = nn.functional.pad(x, pv)
            return x, pv
        pr = (self.window_size - W % self.window_size) % self.window_size
        pb = (self.window_size - H % self.window_size) % self.window_size
        pv = (0, 0, 0, pr, 0, pb)
        self._pad_cache[key] = pv
        if pr > 0 or pb > 0:
            x = nn.functional.pad(x, pv)
        return x, pv

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_dimensions: Tuple[int, int],
        time: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        output_attentions: bool = False,
        always_partition: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not always_partition:
            self._set_shift_and_window_size(input_dimensions)
        H, W = input_dimensions
        B, L, C = hidden_states.size()
        shortcut = hidden_states

        x = hidden_states.view(B, H, W, C)
        x, padv = self._maybe_pad(x, H, W)
        _, Hp, Wp, _ = x.shape

        if self.shift_size > 0:
            x_shifted = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            x_shifted = x

        x_windows = window_partition(x_shifted, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        attn_mask = self._get_attn_mask(Hp, Wp, dtype=x.dtype)
        if attn_mask is not None:
            attn_mask = attn_mask.to(x_windows.device)

        attn_out = self.attention(x_windows, attn_mask, head_mask, output_attentions=output_attentions)
        attn = attn_out[1] if output_attentions else None
        x = attn_out[0]
        x = x.view(-1, self.window_size, self.window_size, C)
        x = window_reverse(x, self.window_size, Hp, Wp)

        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        if padv[3] > 0 or padv[5] > 0:
            x = x[:, :H, :W, :].contiguous()

        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(self.layernorm_before(x, time))

        residual = x
        x = self.output(self.intermediate(x))
        x = residual + self.drop_path(self.layernorm_after(x, time))

        return (x, attn) if output_attentions else (x,)


# -------------------------------
# Down/Up sampling between stages
# -------------------------------
class ScOTPatchMerging(nn.Module):
    def __init__(self, input_resolution: Tuple[int, int], dim: int, norm_layer=LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(2 * dim)

    def maybe_pad(self, x, H, W):
        if (H % 2 == 1) or (W % 2 == 1):
            x = nn.functional.pad(x, (0, 0, 0, W % 2, 0, H % 2))
        return x

    def forward(self, x: torch.Tensor, input_dimensions: Tuple[int, int], time: Optional[torch.Tensor]):
        H, W = input_dimensions
        B, L, C = x.shape
        x = x.view(B, H, W, C)
        x = self.maybe_pad(x, H, W)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1).view(B, -1, 4 * C)
        x = self.reduction(x)
        x = self.norm(x, time)
        return x


class ScOTPatchUnmerging(nn.Module):
    def __init__(self, input_resolution: Tuple[int, int], dim: int, norm_layer=LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.upsample = nn.Linear(dim, 2 * dim, bias=False)
        self.mixup = nn.Linear(dim // 2, dim // 2, bias=False)
        self.norm = norm_layer(dim // 2)

    def maybe_crop(self, x, H, W):
        Hi, Wi = x.shape[1], x.shape[2]
        if Hi > H: x = x[:, :H, :, :]
        if Wi > W: x = x[:, :, :W, :]
        return x

    def forward(self, x: torch.Tensor, output_dimensions: Tuple[int, int], time: Optional[torch.Tensor]):
        Ho, Wo = output_dimensions
        B, L, C = x.shape
        S = int(math.floor(L ** 0.5))
        x = self.upsample(x)  # [B,L,2C]
        x = x.reshape(B, S, S, 2, 2, C // 2).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(B, 2 * S, 2 * S, C // 2)
        x = self.maybe_crop(x, Ho, Wo)
        x = x.reshape(B, -1, C // 2)
        x = self.norm(x, time)
        return self.mixup(x)


# -------------------------------
# Encoder & Decoder Stages
# -------------------------------
class ScOTEncodeStage(nn.Module):
    def __init__(self, config: ScOTConfig, dim: int, input_resolution: Tuple[int, int], depth: int, num_heads: int, drop_path: List[float], downsample, pretrained_window_size=0):
        super().__init__()
        ws = config.window_size if isinstance(config.window_size, collections.abc.Iterable) else (config.window_size, config.window_size)
        self.blocks = nn.ModuleList([
            ScOTLayer(
                config=config,
                dim=dim,
                input_resolution=input_resolution,
                num_heads=num_heads,
                shift_size=(0 if (i % 2 == 0) else ws[0] // 2),
                drop_path=drop_path[i],
                pretrained_window_size=pretrained_window_size,
            ) for i in range(depth)
        ])
        layer_norm = ConditionalLayerNorm if config.use_conditioning else LayerNorm
        self.downsample = downsample(input_resolution, dim=dim, norm_layer=layer_norm) if downsample is not None else None

    def forward(self, x, input_dimensions, time, head_mask=None, output_attentions=False, always_partition=False):
        H, W = input_dimensions
        for i, blk in enumerate(self.blocks):
            hm = head_mask[i] if head_mask is not None else None
            out = blk(x, input_dimensions, time, hm, output_attentions, always_partition)
            x = out[0]
        x_before = x
        if self.downsample is not None:
            Hd, Wd = (H + 1) // 2, (W + 1) // 2
            out_dims = (H, W, Hd, Wd)
            x = self.downsample(x_before + x, (H, W), time)
        else:
            out_dims = (H, W, H, W)
        return (x, x_before, out_dims) + (() if not output_attentions else out[1:])


class ScOTDecodeStage(nn.Module):
    def __init__(self, config: ScOTConfig, dim: int, input_resolution: Tuple[int, int], depth: int, num_heads: int, drop_path: List[float], upsample, upsampled_size: Tuple[int, int], pretrained_window_size=0):
        super().__init__()
        ws = config.window_size if isinstance(config.window_size, collections.abc.Iterable) else (config.window_size, config.window_size)
        # reversed order inside a stage
        self.blocks = nn.ModuleList([
            ScOTLayer(
                config=config,
                dim=dim,
                input_resolution=input_resolution,
                num_heads=num_heads,
                shift_size=(0 if (i % 2 == 0) else ws[0] // 2),
                drop_path=drop_path[depth - 1 - i],
                pretrained_window_size=pretrained_window_size,
            ) for i in reversed(range(depth))
        ])
        layer_norm = ConditionalLayerNorm if config.use_conditioning else LayerNorm
        self.upsample = upsample(input_resolution, dim=dim, norm_layer=layer_norm) if upsample is not None else None
        self.upsampled_size = upsampled_size

    def forward(self, x, input_dimensions, time, head_mask=None, output_attentions=False, always_partition=False):
        H, W = input_dimensions
        for i, blk in enumerate(self.blocks):
            hm = head_mask[i] if head_mask is not None else None
            out = blk(x, input_dimensions, time, hm, output_attentions, always_partition)
            x = out[0]
        x_before = x
        if self.upsample is not None:
            Ho, Wo = self.upsampled_size
            out_dims = (H, W, Ho, Wo)
            x = self.upsample(x_before, (Ho, Wo), time)
        else:
            out_dims = (H, W, H, W)
        return (x, x_before, out_dims) + (() if not output_attentions else out[1:])


class ScOTEncoder(nn.Module):
    def __init__(self, config: ScOTConfig, grid_size: Tuple[int, int], pretrained_window_sizes=(0,0,0,0)):
        super().__init__()
        self.num_layers = len(config.depths)
        self.config = config
        dpr_all = torch.linspace(0, config.drop_path_rate, 2 * sum(config.depths))
        dpr = [x.item() for x in dpr_all[: dpr_all.shape[0] // 2]]
        self.layers = nn.ModuleList([
            ScOTEncodeStage(
                config=config,
                dim=int(config.embed_dim * 2 ** i),
                input_resolution=(grid_size[0] // (2 ** i), grid_size[1] // (2 ** i)),
                depth=config.depths[i],
                num_heads=config.num_heads[i],
                drop_path=dpr[sum(config.depths[:i]) : sum(config.depths[: i+1])],
                downsample=(ScOTPatchMerging if (i < self.num_layers - 1) else None),
                pretrained_window_size=pretrained_window_sizes[i],
            ) for i in range(self.num_layers)
        ])
        self.gradient_checkpointing = False

    def forward(self, x, input_dimensions, time, head_mask=None, output_attentions=False, output_hidden_states=True, output_hidden_states_before_downsampling=True, always_partition=False, return_dict=True):
        all_hidden, all_reshaped, all_atts = (), (), () if output_attentions else None
        if output_hidden_states:
            B, _, C = x.shape
            x_img = x.view(B, *input_dimensions, C).permute(0, 3, 1, 2)
            all_hidden += (x,)
            all_reshaped += (x_img,)
        for i, layer in enumerate(self.layers):
            hm = head_mask[i] if head_mask is not None else None
            out = layer(x, input_dimensions, time, hm, output_attentions, always_partition)
            x, x_before, od = out[0], out[1], out[2]
            input_dimensions = (od[-2], od[-1])
            if output_hidden_states and output_hidden_states_before_downsampling:
                B, _, C = x_before.shape
                x_img = x_before.view(B, od[0], od[1], C).permute(0, 3, 1, 2)
                all_hidden += (x_before,)
                all_reshaped += (x_img,)
            elif output_hidden_states and not output_hidden_states_before_downsampling:
                B, _, C = x.shape
                x_img = x.view(B, *input_dimensions, C).permute(0, 3, 1, 2)
                all_hidden += (x,)
                all_reshaped += (x_img,)
            if output_attentions:
                all_atts += out[3:]
        return type("EncOut", (), dict(last_hidden_state=x, hidden_states=all_hidden, attentions=all_atts, reshaped_hidden_states=all_reshaped))()


class ScOTDecoder(nn.Module):
    def __init__(self, config: ScOTConfig, grid_size: Tuple[int, int], pretrained_window_sizes=(0,0,0,0)):
        super().__init__()
        self.num_layers = len(config.depths)
        self.config = config
        dpr_all = torch.linspace(0, config.drop_path_rate, 2 * sum(config.depths))
        dpr = [x.item() for x in dpr_all[dpr_all.shape[0] // 2 :]]
        self.layers = nn.ModuleList([
            ScOTDecodeStage(
                config=config,
                dim=int(config.embed_dim * 2 ** i),
                input_resolution=(grid_size[0] // (2 ** i), grid_size[1] // (2 ** i)),
                depth=config.depths[i],
                num_heads=config.num_heads[i],
                drop_path=dpr[sum(config.depths[i+1:]) : sum(config.depths[i:])],
                upsample=(ScOTPatchUnmerging if i > 0 else None),
                upsampled_size=(grid_size[0] // (2 ** (i - 1)), grid_size[1] // (2 ** (i - 1))),
                pretrained_window_size=pretrained_window_sizes[i],
            ) for i in reversed(range(self.num_layers))
        ])
        self.gradient_checkpointing = False

    def forward(self, x, input_dimensions, skip_states: List[torch.FloatTensor], time, head_mask=None, output_attentions=False, output_hidden_states=False, always_partition=False, return_dict=True):
        all_hidden, all_reshaped, all_atts = (), (), () if output_attentions else None
        if output_hidden_states:
            B, _, C = x.shape
            x_img = x.view(B, *input_dimensions, C).permute(0, 3, 1, 2)
            all_hidden += (x,); all_reshaped += (x_img,)
        for i, layer in enumerate(self.layers):
            hm = head_mask[i] if head_mask is not None else None
            if i != 0 and skip_states[len(skip_states) - i] is not None:
                x = x + skip_states[len(skip_states) - i]
            out = layer(x, input_dimensions, time, hm, output_attentions, always_partition)
            x, x_before, od = out[0], out[1], out[2]
            input_dimensions = (od[-2], od[-1])
            if output_hidden_states:
                B, _, C = x_before.shape
                x_img = x_before.view(B, od[0], od[1], C).permute(0, 3, 1, 2)
                all_hidden += (x_before,); all_reshaped += (x_img,)
            if output_attentions:
                all_atts += out[3:]
        return type("DecOut", (), dict(last_hidden_state=x, hidden_states=all_hidden, attentions=all_atts, reshaped_hidden_states=all_reshaped))()


# -------------------------------
# Patch recovery (de-tokenize)
# -------------------------------
class ScOTPatchRecovery(nn.Module):
    def __init__(self, config: ScOTConfig):
        super().__init__()
        img, patch = config.image_size, config.patch_size
        C_out, D = config.num_out_channels, config.embed_dim
        img = (img, img) if not isinstance(img, collections.abc.Iterable) else img
        patch = (patch, patch) if not isinstance(patch, collections.abc.Iterable) else patch
        self.grid_size = (img[0] // patch[0], img[1] // patch[1])
        self.image_size = img
        self.proj = nn.ConvTranspose2d(in_channels=D, out_channels=C_out, kernel_size=patch, stride=patch)
        self.smooth = nn.Conv2d(C_out, C_out, kernel_size=5, stride=1, padding=2, bias=False)

    def maybe_crop(self, x, H, W):
        if x.shape[2] > H: x = x[:, :, :H, :]
        if x.shape[3] > W: x = x[:, :, :, :W]
        return x

    def forward(self, hidden_states: torch.Tensor):
        # hidden_states: [B, N, D]
        B, N, D = hidden_states.shape
        H, W = self.grid_size
        x = hidden_states.transpose(1, 2).reshape(B, D, H, W)
        y = self.proj(x)           # [B, C_out, H*, W*]
        y = self.maybe_crop(y, self.image_size[0], self.image_size[1])
        return self.smooth(y)


# -------------------------------
# Poseidon / ScOT Model
# -------------------------------
class ScOT(Swinv2PreTrainedModel):
    def __init__(self, config: ScOTConfig, use_mask_token: bool = False):
        super().__init__(config)
        self.config = config
        self.num_layers_encoder = len(config.depths)
        self.num_layers_decoder = len(config.depths)
        self.num_features = int(config.embed_dim * 2 ** (self.num_layers_encoder - 1))

        self.embeddings = ScOTEmbeddings(config, use_mask_token=use_mask_token)
        self.encoder = ScOTEncoder(config, self.embeddings.patch_embeddings.grid_size)
        self.decoder = ScOTDecoder(config, self.embeddings.patch_embeddings.grid_size)
        self.patch_recovery = ScOTPatchRecovery(config)

        # residual blocks on skip connections (per stage except the deepest one)
        if config.residual_model == "convnext":
            block_cls = ConvNeXtBlock
        elif config.residual_model == "resnet":
            block_cls = ResNetBlock
        else:
            raise ValueError("residual_model must be 'convnext' or 'resnet'")

        self.residual_blocks = nn.ModuleList([
            (nn.ModuleList([block_cls(config, config.embed_dim * 2 ** i) for _ in range(depth)]) if depth else nn.ModuleList([nn.Identity()]))
            for i, depth in enumerate(config.skip_connections)
        ])
        self.post_init()

    # Optional: FFT-based resize to match config.image_size
    def _downsample(self, img: torch.Tensor, target: int):
        S = img.shape[-2]
        freqs = torch.fft.fftfreq(S, d=1 / S)
        sel = torch.logical_and(freqs >= -target / 2, freqs <= target / 2 - 1)
        F = torch.fft.fft2(img, norm="forward")
        F = F[:, :, sel, :][:, :, :, sel]
        return torch.fft.ifft2(F, norm="forward").real

    def _upsample(self, img: torch.Tensor, target: int):
        S = img.shape[-2]
        F = torch.fft.fft2(img, norm="forward")
        F = torch.fft.fftshift(F)
        pad = (target - S) // 2
        real = nn.functional.pad(F.real, (pad, pad, pad, pad), value=0.0)
        imag = nn.functional.pad(F.imag, (pad, pad, pad, pad), value=0.0)
        F = torch.fft.ifftshift(torch.complex(real, imag))
        return torch.fft.ifft2(F, norm="forward").real

    def forward(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        time: Optional[torch.FloatTensor] = None,
        bool_masked_pos: Optional[torch.BoolTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        pixel_mask: Optional[torch.BoolTensor] = None,
        labels: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, ScOTOutput]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        if pixel_values is None:
            raise ValueError("pixel_values cannot be None")

        # split head_mask for encoder/decoder
        head_mask = self.get_head_mask(head_mask, self.num_layers_encoder + self.num_layers_decoder)
        if isinstance(head_mask, list):
            head_mask_encoder = head_mask[: self.num_layers_encoder]
            head_mask_decoder = head_mask[self.num_layers_encoder :]
        else:
            head_mask_encoder, head_mask_decoder = head_mask.split([self.num_layers_encoder, self.num_layers_decoder]) if head_mask is not None else (None, None)

        img_size = pixel_values.shape[2]
        if img_size != self.config.image_size:
            pixel_values = self._upsample(pixel_values, self.config.image_size) if img_size < self.config.image_size else self._downsample(pixel_values, self.config.image_size)

        emb, in_dims = self.embeddings(pixel_values, bool_masked_pos=bool_masked_pos, time=time)
        enc = self.encoder(emb, in_dims, time, head_mask=head_mask_encoder, output_attentions=output_attentions, output_hidden_states=True, output_hidden_states_before_downsampling=True, return_dict=return_dict)

        skip_states = list(enc.hidden_states[1:]) if return_dict else list(enc[1][1:])
        num_skips_for_res = min(len(skip_states) - 1, len(self.residual_blocks))
        for i in range(num_skips_for_res):
            for blk in self.residual_blocks[i]:
                skip_states[i] = blk(skip_states[i], time) if not isinstance(blk, nn.Identity) else blk(skip_states[i])

        S = int(math.floor(skip_states[-1].shape[1] ** 0.5))
        dec = self.decoder(skip_states[-1], (S, S), skip_states=skip_states[:-1], time=time, head_mask=head_mask_decoder, output_attentions=output_attentions, output_hidden_states=output_hidden_states, return_dict=return_dict)

        seq_out = dec.last_hidden_state
        pred = self.patch_recovery(seq_out)
        if self.config.learn_residual:
            if self.config.num_channels > self.config.num_out_channels:
                pixel_values = pixel_values[:, : self.config.num_out_channels]
            pred = pred + pixel_values

        if img_size != self.config.image_size:
            pred = self._upsample(pred, img_size) if img_size > self.config.image_size else self._downsample(pred, img_size)

        if pixel_mask is not None:
            pred[pixel_mask] = labels[pixel_mask].type_as(pred)

        loss = None
        if labels is not None:
            if self.config.p == 1:
                loss_fn = nn.functional.l1_loss
            elif self.config.p == 2:
                loss_fn = nn.functional.mse_loss
            else:
                raise ValueError("p must be 1 or 2")
            if self.config.channel_slice_list_normalized_loss is not None:
                parts = []
                cs = self.config.channel_slice_list_normalized_loss
                for i in range(len(cs) - 1):
                    p_slice = pred[:, cs[i]:cs[i+1]]
                    y_slice = labels[:, cs[i]:cs[i+1]]
                    num = loss_fn(p_slice, y_slice)
                    den = loss_fn(y_slice, torch.zeros_like(y_slice)) + 1e-10
                    parts.append(num / den)
                loss = torch.mean(torch.stack(parts))
            else:
                loss = loss_fn(pred, labels)

        if not return_dict:
            return ((loss, pred),) if loss is not None else (pred,)

        return ScOTOutput(
            loss=loss,
            output=pred,
            hidden_states=(dec.hidden_states + enc.hidden_states) if (output_hidden_states is True) else None,
            attentions=(dec.attentions + enc.attentions) if (output_attentions is True) else None,
            reshaped_hidden_states=(dec.reshaped_hidden_states + enc.reshaped_hidden_states) if (output_hidden_states is True) else None,
        )
