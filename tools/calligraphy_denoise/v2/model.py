"""Edit-capable U-Net and a pooled global-attention capacity ablation."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

WIDTHS = {"A0": (24, 48, 96, 192), "A1": (64, 128, 256, 512),
          "A2": (64, 128, 256, 512), "A3": (64, 128, 256, 512),
          "A4": (96, 192, 384, 768)}


def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels), nn.SiLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels), nn.SiLU(),
    )


class GlobalAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.position = nn.Linear(2, channels, bias=False)
        self.block = nn.TransformerEncoderLayer(channels, 8, channels * 2, dropout=0,
                                                batch_first=True, norm_first=True,
                                                activation="gelu")
        axis = torch.linspace(-1, 1, 16)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("coordinates", torch.stack((xx, yy), -1).reshape(1, 256, 2))

    def forward(self, value):
        pooled = F.adaptive_avg_pool2d(value, (16, 16))
        tokens = pooled.flatten(2).transpose(1, 2)
        positioned = tokens + self.position(self.coordinates.to(tokens.dtype))
        residual = (self.block(positioned) - positioned).transpose(1, 2).reshape_as(pooled)
        return value + F.interpolate(residual, size=value.shape[-2:], mode="bilinear", align_corners=False)


class RestoreNetV2(nn.Module):
    def __init__(self, arm):
        super().__init__()
        widths = WIDTHS[arm]
        self.arm = arm
        self.down = nn.ModuleList(double_conv(a, b) for a, b in zip((7, *widths[:-1]), widths))
        self.up = nn.ModuleList(double_conv(widths[i] + widths[i - 1], widths[i - 1])
                                for i in range(len(widths) - 1, 0, -1))
        self.global_attention = GlobalAttention(widths[-1]) if arm in ("A3", "A4") else nn.Identity()
        # Removal, addition and uncertainty. Clean output is the edited source.
        self.head = nn.Conv2d(widths[0], 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, -3)

    def forward(self, value):
        skips = []
        for block in self.down:
            value = block(value)
            skips.append(value)
            value = F.max_pool2d(value, 2)
        value = self.global_attention(skips.pop())
        for block, skip in zip(self.up, reversed(skips)):
            value = F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            value = block(torch.cat((value, skip), 1))
        return self.head(value)


def loss_function(logits, source, target, valid, uncertainty, weight):
    """Balance positive edits per image; unknown pixels have zero edit gradient."""
    desired = torch.cat((source * (1 - target), (1 - source) * target), 1)
    applicable = torch.cat((source, 1 - source), 1) * valid
    positive = desired * applicable
    negative = (1 - desired) * applicable
    pixel_loss = F.binary_cross_entropy_with_logits(logits[:, :2].float(), desired, reduction="none")
    reduce = lambda v: v.sum((2, 3))
    detection = (reduce(pixel_loss * positive) / reduce(positive).clamp_min(1)
                 + reduce(pixel_loss * negative) / reduce(negative).clamp_min(1)).mean(1)
    probability = logits[:, :2].float().sigmoid()
    repaired = source * (1 - probability[:, :1]) + (1 - source) * probability[:, 1:2]
    changed = (source - target).abs() * valid
    unchanged = (1 - changed) * valid
    error = (repaired - target).abs()
    edit = (reduce(error * changed) / reduce(changed).clamp_min(1)
            + reduce(error * unchanged) / reduce(unchanged).clamp_min(1)).squeeze(1)
    # Only explicitly labelled known/unknown regions supervise uncertainty.
    uncertainty_valid = (valid + uncertainty).clamp(0, 1)
    uncertain_loss = F.binary_cross_entropy_with_logits(logits[:, 2:3].float(), uncertainty, reduction="none")
    uncertain_loss = (reduce(uncertain_loss * uncertainty_valid)
                      / reduce(uncertainty_valid).clamp_min(1)).squeeze(1)
    total = ((detection + edit + 0.2 * uncertain_loss) * weight).mean()
    return total, {"detect": detection.mean().detach(), "edit": edit.mean().detach(),
                   "uncertainty": uncertain_loss.mean().detach()}
