"""Shared Residual Pixel U-Net for S0 (blind), S1 (+STD 1-step), and S2 (+STD Flow Matching).

Kept intentionally identical across S0 / S1 / S2 (only `in_channels` and optional
AdaGN timestep conditioning differ) so ablations are strictly apples-to-apples!

Default (`base_channels=64, channel_mult=(1, 2, 4, 8), num_res_blocks=2`):
  - Input:  512x512xC_in  (S0: 2ch, S1: 3ch, S2: 4ch)
  - Levels: 512(64) -> 256(128) -> 128(256) -> 64(512) + bottleneck(512 @ 64/32)
  - Self-attention at 32x32 bottleneck (lightweight & crisp global stroke reasoning)
  - Output: 512x512x1 (pixel residual for S0/S1, velocity v_pred for S2)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(ch: int) -> nn.GroupNorm:
    g = 32
    while ch % g != 0 and g > 1:
        g //= 2
    return nn.GroupNorm(g, ch)


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = t.float()[:, None] * freqs[None, :] * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, temb_dim: int = 0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = _gn(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = _gn(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.time_proj = nn.Linear(temb_dim, out_ch * 2) if temb_dim > 0 else None

    def forward(self, x: torch.Tensor, temb: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.norm2(h)
        if self.time_proj is not None and temb is not None:
            scale, shift = self.time_proj(F.silu(temb)).chunk(2, dim=-1)
            h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class SelfAttn2d(nn.Module):
    def __init__(self, ch: int, num_heads: int = 8):
        super().__init__()
        self.norm = _gn(ch)
        self.num_heads = num_heads
        self.head_dim = ch // num_heads
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, self.num_heads, self.head_dim, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q = q.transpose(-1, -2)  # [B, nh, HW, hd]
        k = k.transpose(-1, -2)
        v = v.transpose(-1, -2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(B, C, H, W)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class StdPixelUNet(nn.Module):
    """Unified Pixel U-Net supporting S0 (blind), S1 (+STD 1-step), and S2 (+STD Flow Matching)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        base_channels: int = 64,
        channel_mult: tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        time_cond: bool = False,
        attn_levels: tuple[int, ...] = (3,),
        dropout: float = 0.0,
        residual_zero_init: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.time_cond = time_cond

        temb_dim = base_channels * 4 if time_cond else 0
        if time_cond:
            self.time_mlp = nn.Sequential(
                SinusoidalTimeEmb(base_channels),
                nn.Linear(base_channels, temb_dim),
                nn.SiLU(),
                nn.Linear(temb_dim, temb_dim),
            )
        else:
            self.time_mlp = None

        self.conv_in = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        skip_chs = [base_channels]
        ch = base_channels
        for lvl, mult in enumerate(channel_mult):
            out_ch = base_channels * mult
            blocks = nn.ModuleList()
            for bi in range(num_res_blocks):
                b = nn.ModuleList([ResBlock(ch, out_ch, temb_dim=temb_dim, dropout=dropout)])
                if lvl in attn_levels and bi == num_res_blocks - 1:
                    b.append(SelfAttn2d(out_ch, num_heads=max(4, out_ch // 64)))
                blocks.append(b)
                ch = out_ch
                skip_chs.append(ch)
            self.down_blocks.append(blocks)
            if lvl < len(channel_mult) - 1:
                self.down_samples.append(Downsample(ch))
                skip_chs.append(ch)
            else:
                self.down_samples.append(None)

        # Bottleneck (512 -> 64 -> optional extra down to 32 inside mid? No, 64x64 attn with SDPA is fast;
        # for 32x32 add 5th level via channel_mult or pool in mid.)
        self.mid1 = ResBlock(ch, ch, temb_dim=temb_dim, dropout=dropout)
        self.mid_attn = SelfAttn2d(ch, num_heads=max(4, ch // 64))
        self.mid2 = ResBlock(ch, ch, temb_dim=temb_dim, dropout=dropout)

        # Decoder
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        for lvl in reversed(range(len(channel_mult))):
            out_ch = base_channels * channel_mult[lvl]
            blocks = nn.ModuleList()
            for bi in range(num_res_blocks + 1):
                sk = skip_chs.pop()
                b = nn.ModuleList([ResBlock(ch + sk, out_ch, temb_dim=temb_dim, dropout=dropout)])
                if lvl in attn_levels and bi == num_res_blocks:
                    b.append(SelfAttn2d(out_ch, num_heads=max(4, out_ch // 64)))
                blocks.append(b)
                ch = out_ch
            self.up_blocks.append(blocks)
            if lvl > 0:
                self.up_samples.append(Upsample(ch))
            else:
                self.up_samples.append(None)

        self.norm_out = _gn(ch)
        self.conv_out = nn.Conv2d(ch, out_channels, 3, padding=1)
        if residual_zero_init:
            nn.init.zeros_(self.conv_out.weight)
            nn.init.zeros_(self.conv_out.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        temb = self.time_mlp(t) if (self.time_mlp is not None and t is not None) else None
        h = self.conv_in(x)
        skips = [h]
        for blocks, ds in zip(self.down_blocks, self.down_samples):
            for b in blocks:
                h = b[0](h, temb)
                if len(b) > 1:
                    h = b[1](h)
                skips.append(h)
            if ds is not None:
                h = ds(h)
                skips.append(h)

        h = self.mid1(h, temb)
        h = self.mid_attn(h)
        h = self.mid2(h, temb)

        for blocks, us in zip(self.up_blocks, self.up_samples):
            for b in blocks:
                sk = skips.pop()
                h = torch.cat([h, sk], dim=1)
                h = b[0](h, temb)
                if len(b) > 1:
                    h = b[1](h)
            if us is not None:
                h = us(h)

        return self.conv_out(F.silu(self.norm_out(h)))


def build_std_unet(mode: str, base_channels: int = 64, channel_mult=(1, 2, 4, 4), dropout: float = 0.0) -> StdPixelUNet:
    """Factory for S0 (blind), S1 (+STD 1-step), S2 (+STD Flow Matching)."""
    # Place self-attention on the deepest level (32x32 when len(channel_mult)==5, 64x64 when 4)
    deepest = len(channel_mult) - 1
    if mode == "s0":
        return StdPixelUNet(
            in_channels=2, out_channels=1, base_channels=base_channels,
            channel_mult=tuple(channel_mult), time_cond=False, attn_levels=(deepest,),
            dropout=dropout, residual_zero_init=True,
        )
    if mode == "s1":
        return StdPixelUNet(
            in_channels=3, out_channels=1, base_channels=base_channels,
            channel_mult=tuple(channel_mult), time_cond=False, attn_levels=(deepest,),
            dropout=dropout, residual_zero_init=True,
        )
    if mode == "s2":
        return StdPixelUNet(
            in_channels=4, out_channels=1, base_channels=base_channels,
            channel_mult=tuple(channel_mult), time_cond=True, attn_levels=(deepest,),
            dropout=dropout, residual_zero_init=False,
        )
    raise ValueError(f"Unknown mode: {mode}")
