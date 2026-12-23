"""Compact D-Net: predicts relative damaged relief height Hd from a rubbing image alone.

Deliberately clean baseline (per architecture correction):
  - Single 5-level Residual U-Net, default channels=(32, 64, 128, 256, 256) (~5M params)
  - Single deterministic height output (no k=4 mixture, no nuisance head, no proxy G)
  - Pure paired geometric supervision: L1 + 0.3 * L_grad + 0.1 * L_normal
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .damage import shade
from .inverse import Residual


class DNet(nn.Module):
    def __init__(
        self,
        channels: tuple[int, ...] = (64, 128, 256, 512, 512),
        use_context: bool = False,
        attention: bool = True,
    ):
        super().__init__()
        if len(channels) != 5:
            raise ValueError("D-Net expects 5 encoder levels")
        from .inverse import Attention

        self.use_context = use_context
        in_ch = 2 if use_context else 1
        self.enc = nn.ModuleList(
            [Residual(a, b) for a, b in zip((in_ch, *channels[:-1]), channels)]
        )
        c = channels[-1]
        self.mid = nn.Sequential(Attention(c), Attention(c)) if attention else Residual(c, c)
        self.dec = nn.ModuleList(
            [Residual(a + b, b) for a, b in zip(channels[:0:-1], channels[-2::-1])]
        )
        self.head = nn.Conv2d(channels[0], 1, 1)

    def forward(self, image: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError("expected Bx1xHxW")
        if self.use_context:
            if context is None:
                context = torch.zeros_like(image)
            else:
                context = F.interpolate(
                    context, size=image.shape[-2:], mode="bilinear", align_corners=False
                )
            x = torch.cat((image, context), dim=1)
        else:
            x = image
        skips = []
        for i, layer in enumerate(self.enc):
            x = layer(F.avg_pool2d(x, 2) if i else x)
            skips.append(x)
        x = self.mid(x)
        for layer, res in zip(self.dec, reversed(skips[:-1])):
            x = layer(
                torch.cat(
                    (
                        F.interpolate(x, size=res.shape[-2:], mode="bilinear", align_corners=False),
                        res,
                    ),
                    dim=1,
                )
            )
        h = self.head(x).float()
        return 3.5 * torch.tanh(h / 3.5) - 0.4


def _diffs(x: torch.Tensor, spacing: float) -> tuple[torch.Tensor, torch.Tensor]:
    dx = (x[..., 1:, 1:] - x[..., 1:, :-1]) / spacing
    dy = (x[..., 1:, 1:] - x[..., :-1, 1:]) / spacing
    return dx, dy


def d_net_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    spacing: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    pred = pred.float()
    gt = gt.float()
    l1 = (pred - gt).abs().mean()
    dx, dy = _diffs(pred, spacing)
    ax, ay = _diffs(gt, spacing)
    grad = ((dx - ax).abs() + (dy - ay).abs()).mean()
    cos = (1.0 + dx * ax + dy * ay) / torch.sqrt(
        (1.0 + dx.square() + dy.square()) * (1.0 + ax.square() + ay.square())
    )
    normal = (1.0 - cos).clamp_min(0.0).mean()
    total = l1 + 0.3 * grad + 0.1 * normal
    return total, {
        "l1": float(l1.detach()),
        "grad": float(grad.detach()),
        "normal": float(normal.detach()),
    }


@torch.no_grad()
def normal_deg(pred_h: torch.Tensor, gt_h: torch.Tensor, spacing: float) -> float:
    _, np_ = shade(pred_h, spacing)
    _, ng_ = shade(gt_h, spacing)
    cos = (np_ * ng_).sum(dim=1).clamp(-1.0, 1.0)
    return float(torch.acos(cos).mean().item() * (180.0 / math.pi))
