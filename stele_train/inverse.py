"""Shared five-level inverse geometry backbone. Inputs contain observations only."""

import torch
from torch import nn
from torch.nn import functional as F

from .rubbing_cpu import BOUNDS


class Residual(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False),
            nn.GroupNorm(8, b),
            nn.SiLU(),
            nn.Conv2d(b, b, 3, padding=1, bias=False),
            nn.GroupNorm(8, b),
        )
        self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x):
        return F.silu(self.net(x) + self.skip(x))


class Attention(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)
        self.heads = heads

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .reshape(b, 3, self.heads, c // self.heads, h * w)
            .transpose(-1, -2)
            .unbind(1)
        )
        att = F.scaled_dot_product_attention(q, k, v)
        return x + self.proj(att.transpose(-1, -2).reshape(b, c, h, w))


class Nuisance(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.head = nn.Linear(c, len(BOUNDS))
        self.local = nn.Conv2d(c, 2, 1)
        self.register_buffer(
            "bounds", torch.tensor(list(BOUNDS.values()), dtype=torch.float32)
        )

    def forward(self, x):
        low, high = self.bounds.float().unbind(1)
        global_params = (
            low + (high - low) * self.head(x.mean((-2, -1))).float().sigmoid()
        )
        grid = self.local(F.adaptive_avg_pool2d(x, (4, 4))).float().tanh()
        return global_params, grid - grid.mean((-2, -1), keepdim=True)


def physical(nuisance, size):
    glob, grid = nuisance
    coeff = F.interpolate(grid, (size, size), mode="bilinear", align_corners=False)
    pars = {k: glob[:, i, None, None, None] for i, k in enumerate(BOUNDS)}
    # A single effective ink map, no second high-frequency opacity field.
    m = (
        pars["ink"]
        * (1 - pars["fade"])
        * (1 + pars["uneven"] * coeff[:, :1]).clamp(0.15, 1.9)
    )
    paper = (pars["paper"] + 0.05 * coeff[:, 1:]).clamp(0.72, 1.0)
    return {
        **{k: pars[k] for k in ("tau", "temp", "psf", "gamma", "black", "stain")},
        "ink": m,
        "paper": paper,
    }


class Inverse(nn.Module):
    def __init__(self, k=1, channels=(32, 64, 128, 256, 512), attention=True):
        super().__init__()
        if k not in (1, 4) or len(channels) != 5:
            raise ValueError("B0 or B1 with five levels required")
        self.k = k
        self.enc = nn.ModuleList(
            [Residual(a, b) for a, b in zip((3, *channels[:-1]), channels)]
        )
        c = channels[-1]
        self.mid = (
            nn.Sequential(Attention(c), Attention(c)) if attention else Residual(c, c)
        )
        self.dec = nn.ModuleList(
            [Residual(a + b, b) for a, b in zip(channels[:0:-1], channels[-2::-1])]
        )
        self.nuis = Nuisance(c)
        self.logits = nn.Linear(c, k)
        self.height = nn.Conv2d(channels[0], 1, 1)
        self.delta = nn.Conv2d(channels[0], k, 3, padding=1) if k > 1 else None
        self.scale = nn.Conv2d(channels[0], k, 1)
        self.visibility = nn.Conv2d(channels[0], 1, 1)
        if k > 1:
            nn.init.normal_(self.delta.weight, std=0.003)
            nn.init.zeros_(self.delta.bias)

    def forward(self, image, valid=None, context=None):
        if image.ndim != 4 or image.shape[1] != 1 or min(image.shape[-2:]) < 32:
            raise ValueError("expected Bx1xHxW")
        valid = torch.ones_like(image) if valid is None else valid.detach()
        context = (
            torch.zeros_like(image)
            if context is None
            else F.interpolate(
                context, image.shape[-2:], mode="bilinear", align_corners=False
            )
        )
        x = torch.cat((image, valid, context), 1)
        skip = []
        for i, layer in enumerate(self.enc):
            x = layer(F.avg_pool2d(x, 2) if i else x)
            skip.append(x)
        z = self.mid(x)
        x = z
        for layer, res in zip(self.dec, reversed(skip[:-1])):
            x = layer(
                torch.cat(
                    (
                        F.interpolate(
                            x, res.shape[-2:], mode="bilinear", align_corners=False
                        ),
                        res,
                    ),
                    1,
                )
            )
        h = self.height(x).float()
        if self.delta is not None:
            h = h + self.delta(x).float()
        logits = self.logits(z.mean((-2, -1))).float()
        return {
            "H_candidates": 3.5 * torch.tanh(h / 3.5) - 0.4,
            "scales": 0.02 + 0.78 * self.scale(x).float().sigmoid(),
            "logits": logits,
            "weights": logits.softmax(1),
            "nuisance": self.nuis(z),
            "visibility": self.visibility(x).float().sigmoid(),
            "gauge": "d_ref=1; w=128",
        }


def transfer_b0(model, weights):
    shared = {
        n: v
        for n, v in weights.items()
        if n not in ("logits.weight", "logits.bias", "scale.weight", "scale.bias")
    }
    missing, extra = model.load_state_dict(shared, strict=False)
    if extra or set(missing) != {
        "logits.weight",
        "logits.bias",
        "scale.weight",
        "scale.bias",
        "delta.weight",
        "delta.bias",
    }:
        raise ValueError("incompatible B0 weights")
    with torch.no_grad():
        model.scale.weight.copy_(weights["scale.weight"].expand_as(model.scale.weight))
        model.scale.bias.copy_(weights["scale.bias"].expand_as(model.scale.bias))
        model.logits.bias.zero_()
        model.logits.weight.zero_()
