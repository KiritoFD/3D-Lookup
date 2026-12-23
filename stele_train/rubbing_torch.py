"""Differentiable finite-support renderer. Keeps only 1-D tiles in memory."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .common import radii


def _axis(x, r, drop, eps, chunk):
    kernel = (
        -torch.linspace(-1, 1, 2 * r + 1, device=x.device, dtype=x.dtype).square()
        * drop
        / eps
    )
    normalizer = torch.logsumexp(kernel, 0)

    def tile(block):
        pad = F.pad(block, (r, r, 0, 0), mode="replicate")
        return eps * (
            torch.logsumexp(pad.unfold(-1, 2 * r + 1, 1) / eps + kernel, dim=-1)
            - normalizer
        )

    # Slice along the orthogonal axis so no tile boundary enters the support.
    blocks = x.split(chunk, dim=-2)
    return torch.cat(
        [
            checkpoint(tile, t, use_reentrant=False)
            if t.requires_grad and len(blocks) > 1
            else tile(t)
            for t in blocks
        ],
        dim=-2,
    )


def close(x, r, drop=0.75, eps=0.08, mode="R1s", chunk=16):
    if x.ndim != 4 or eps <= 0 or r < 1 or drop < 0:
        raise ValueError("Expected BCHW and positive radius/temperature")
    if x.dtype != torch.float64:
        x = x.float()

    def dilate(v):
        if mode == "R1h":
            return F.max_pool2d(v, 2 * r + 1, stride=1, padding=r)
        if mode == "R1d":
            if r > 12:
                raise ValueError("disk reference is small kernel only")
            p = F.pad(v, (r,) * 4, mode="replicate")
            points = [
                (i, j)
                for i in range(-r, r + 1)
                for j in range(-r, r + 1)
                if i * i + j * j <= r * r
            ]
            k = v.new_tensor(
                [-drop * (i * i + j * j) / (r * r * eps) for i, j in points]
            )
            z = torch.stack(
                [
                    p[..., i + r : i + r + v.size(-2), j + r : j + r + v.size(-1)]
                    for i, j in points
                ],
                -1,
            )
            return eps * (torch.logsumexp(z / eps + k, -1) - torch.logsumexp(k, 0))
        if mode != "R1s":
            raise ValueError(mode)
        y = _axis(v, r, drop, eps, chunk)
        return _axis(y.transpose(-1, -2), r, drop, eps, chunk).transpose(-1, -2)

    return -dilate(-dilate(x))


class _SymmetricFilter(torch.autograd.Function):
    """For fixed symmetric weights the input adjoint is a full convolution."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(weight)
        return F.conv2d(x, weight)

    @staticmethod
    def backward(ctx, grad):
        (weight,) = ctx.saved_tensors
        pad = (weight.size(2) - 1, weight.size(3) - 1)
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            return F.conv2d(grad, weight.flip(-1, -2), padding=pad), None


def fixed_filter(x, weight):
    if weight.requires_grad:
        return F.conv2d(x, weight)
    return _SymmetricFilter.apply(x, weight)


def gauss(x, sigma, r=6):
    sigma = torch.as_tensor(sigma, dtype=x.dtype, device=x.device).reshape(-1, 1)
    axis = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.softmax(-0.5 * (axis / sigma.clamp_min(0.001)) ** 2, dim=1)
    b, c, h, w = x.shape
    if k.size(0) == 1 and c == 1:
        filt = k.view(1, 1, 1, -1)
        x = fixed_filter(F.pad(x, (r, r, 0, 0), mode="replicate"), filt)
        return fixed_filter(
            F.pad(x, (0, 0, r, r), mode="replicate"), filt.transpose(2, 3)
        )
    k = k.expand(b, -1).repeat_interleave(c, 0).reshape(b * c, 1, 1, -1)
    x = F.conv2d(
        F.pad(x.reshape(1, b * c, h, w), (r, r, 0, 0), mode="replicate"),
        k,
        groups=b * c,
    )
    x = F.conv2d(
        F.pad(x, (0, 0, r, r), mode="replicate"), k.transpose(2, 3), groups=b * c
    )
    return x.reshape(b, c, h, w)


def observe(gap, tau, temp, ink, black, paper, stain=0.0, psf=0.7, gamma=1.0):
    contact = torch.sigmoid((tau - gap) / temp)
    mass = gauss(ink * contact, 0.7, 1)
    I = black + (paper - black) * torch.exp(-mass) + stain
    I = gauss(I, psf).clamp(1e-6, 1.0) ** gamma
    return I, contact


def separable_close(x, r, drop=0.75, eps=0.08):
    """R1s for bounded V7.1 heights, without materializing window tensors.

    The normalized log-sum-exp is a Gaussian convolution in exp space.
    With |H| <= 4 and eps=.08 both passes stay in FP32 range.
    """
    if x.dtype != torch.float32 or x.shape[1] != 1 or eps != 0.08:
        raise ValueError("fast R1s expects single-channel float32 and eps=.08")
    k = torch.linspace(-1, 1, 2 * r + 1, device=x.device, dtype=x.dtype)
    weight = torch.softmax(k.square() * (-drop / eps), 0).view(1, 1, 1, -1)

    def smooth(v):
        v = fixed_filter(F.pad(v, (r, r, 0, 0), mode="replicate"), weight)
        return fixed_filter(
            F.pad(v, (0, 0, r, r), mode="replicate"), weight.transpose(-1, -2)
        )

    # Keep the two smoothing passes in FP32, including the cuDNN kernels.
    with (
        torch.autocast(device_type=x.device.type, enabled=False),
        torch.backends.cudnn.flags(enabled=True, allow_tf32=False),
    ):
        inner = smooth(torch.exp(x / eps)).log()
        return -eps * smooth(torch.exp(-inner)).log()


class Renderer(nn.Module):
    def __init__(
        self, mode="R1s", eps=0.08, drop=0.75, chunk=16, smooth=False, fast=False
    ):
        self.fast = fast
        super().__init__()
        self.mode, self.eps, self.drop, self.chunk, self.smooth = (
            mode,
            eps,
            drop,
            chunk,
            smooth,
        )

    def gap(self, h, size, scales=None):
        refs = []
        for r in scales or radii(size):
            if self.fast and self.mode == "R1s":
                diff = separable_close(h, r, self.drop, self.eps) - h
            else:
                diff = close(h, r, self.drop, self.eps, self.mode, self.chunk) - h
            g = diff.clamp_min(0)
            refs.append(g * g / (g + 0.005) if self.smooth else g)
        return torch.stack(refs).mean(0)

    def forward(self, h, size=None, scales=None, **theta):
        size = size or h.shape[-1]
        with torch.autocast(device_type=h.device.type, enabled=False):
            gap = self.gap(h.float(), size, scales)
            image, contact = observe(gap, **theta)
            a = (h.shape[-1] - size) // 2
            if a < 0 or h.shape[-1] != h.shape[-2]:
                raise ValueError("invalid parent")
            roi = (..., slice(a, a + size), slice(a, a + size))
            return {"I": image[roi], "contact": contact[roi], "gap": gap[roi]}
