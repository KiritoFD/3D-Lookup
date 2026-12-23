"""Supervised surrogate for verified V3 CPU material removal and canonical lighting."""

import torch
from torch import nn
from torch.nn import functional as F

from .inverse import Residual


class Damage(nn.Module):
    """Predict nonnegative material removal strictly inside damage envelope/cracks."""

    def __init__(self, width=32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(13, width, 3, padding=1), Residual(width, width)
        )
        self.mid = nn.Sequential(
            nn.AvgPool2d(2), Residual(width, width * 2), Residual(width * 2, width)
        )
        self.out = nn.Sequential(Residual(2 * width, width), nn.Conv2d(width, 5, 1))

    def forward(self, fields, coeff):
        h0, base, env, pits, _, _, _, _, crack = fields.float().split(1, 1)
        params = coeff[:, :, None, None].expand(-1, -1, *fields.shape[-2:])
        z = self.stem(torch.cat([fields, params], 1))
        low = F.interpolate(
            self.mid(z), size=z.shape[-2:], mode="bilinear", align_corners=False
        )
        a, b, t, _e, c = self.out(torch.cat([z, low], 1)).float().sigmoid().split(1, 1)
        depth, rough, _retreat, crack_gain = coeff[:, :, None, None].split(1, 1)
        # Strictly ZERO removal where env == 0 and crack == 0 (no intact-glyph chipping!)
        bulk_and_rough = env * (depth * (0.10 + 1.55 * a) + rough * (0.25 + 0.75 * pits) * b)
        spall_remove = F.relu(bulk_and_rough - (base - h0)) * (env > 0).float()
        crack_remove = crack * crack_gain * (0.35 + 1.35 * c)
        # Auxiliary micro-recess inside damaged zone only
        recess = env * rough * 0.08 * t
        remove = torch.maximum(spall_remove + recess, crack_remove)
        return h0 - remove


def coefficients(metas, device):
    return torch.tensor(
        [
            [
                float(m["theta_g"].get("depth", 0.0)),
                float(m["theta_g"].get("rough", 0.0)),
                float(m["theta_g"].get("retreat", 0.0)),
                float(m["theta_g"].get("crack_gain", 0.0)),
            ]
            for m in metas
        ],
        device=device,
        dtype=torch.float32,
    )


def shade(h, spacing):
    dy, dx = torch.gradient(h.float(), dim=(-2, -1))
    n = F.normalize(
        torch.cat([-dx / spacing, -dy / spacing, torch.ones_like(dx)], 1), dim=1
    )
    light = (0.20 + 0.80 * (0.894427 * n[:, :1] + 0.447214 * n[:, 2:])).clamp(0, 1)
    rgb = light * light.new_tensor([0.93, 0.90, 0.83])[None, :, None, None]
    return rgb, n


def damage_loss(pred, truth, h0):
    # Weight damaged support strongly without ever encouraging intact-region drift.
    dmg = ((h0 - truth) > 1e-4).float()
    weight = 1.0 + 4.0 * dmg
    delta = pred - truth
    dy, dx = torch.gradient(delta, dim=(-2, -1))
    return (weight * delta.abs()).sum() / weight.sum() + 0.15 * (
        dx.abs().mean() + dy.abs().mean()
    )
