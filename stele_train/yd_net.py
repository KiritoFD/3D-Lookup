"""V7.1 YD-Net: compact single-head Y -> D model with bounded per-image ink head.

Design strictly follows STELE_YD_DS_64H_V7_1_TRAINING_PLAN.md §4:
  - Single-channel relative damaged depth D (inward positive; H = -D for R1s).
  - No character ID / OCR / font condition.
  - No K=4 mixture, no RGB output head, no neural damage proxy.
  - Bounded per-image eta head:
      * 3 global scalars: m_eff (merged ink*(1-fade)), paper, black
      * optional 4x4 low-freq m_eff grid (zero-mean, clamped ±0.12)
      * tau & temp strictly LOCKED from shared R config (never freely fitted per image!)
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .damage import shade
from .inverse import Attention, Residual


class BoundedEtaHead(nn.Module):
    """Identifiable low-dim rubbing parameter head (V7.1 §2.3)."""

    def __init__(
        self,
        bottleneck_ch: int,
        use_grid: bool = True,
        grid_amp: float = 0.12,
        grid_size: int = 4,
        m_eff_bounds: tuple[float, float] = (1.5, 6.8),
        paper_bounds: tuple[float, float] = (0.78, 0.96),
        black_bounds: tuple[float, float] = (0.01, 0.09),
        fixed_tau: float = 0.17,
        fixed_temp: float = 0.055,
        fixed_psf: float = 0.95,
        fixed_gamma: float = 1.50,
    ):
        super().__init__()
        self.use_grid = use_grid
        self.grid_amp = float(grid_amp)
        self.grid_size = int(grid_size)
        self.register_buffer(
            "low", torch.tensor([m_eff_bounds[0], paper_bounds[0], black_bounds[0]])
        )
        self.register_buffer(
            "high", torch.tensor([m_eff_bounds[1], paper_bounds[1], black_bounds[1]])
        )
        self.fixed_tau = float(fixed_tau)
        self.fixed_temp = float(fixed_temp)
        self.fixed_psf = float(fixed_psf)
        self.fixed_gamma = float(fixed_gamma)
        self.global_fc = nn.Linear(bottleneck_ch, 3)
        self.grid_conv = nn.Conv2d(bottleneck_ch, 1, 1) if use_grid else None

    def forward(self, z: torch.Tensor, out_size: int) -> dict[str, torch.Tensor]:
        g_raw = self.global_fc(z.mean(dim=(-2, -1))).float().sigmoid()
        vals = self.low + (self.high - self.low) * g_raw
        b = z.size(0)
        m_eff_g = vals[:, 0].view(b, 1, 1, 1)
        paper_g = vals[:, 1].view(b, 1, 1, 1)
        black_g = vals[:, 2].view(b, 1, 1, 1)

        if self.grid_conv is not None:
            gs = self.grid_size
            grid = self.grid_conv(F.adaptive_avg_pool2d(z, (gs, gs))).float().tanh()
            grid = grid - grid.mean(dim=(-2, -1), keepdim=True)
            grid = grid / grid.abs().amax((-2, -1), keepdim=True).clamp_min(1)
            coeff = F.interpolate(
                grid, size=(out_size, out_size), mode="bilinear", align_corners=False
            )
            m_eff = (m_eff_g * (1.0 + self.grid_amp * coeff)).clamp(0.4, 8.5)
        else:
            gs = self.grid_size
            grid = z.new_zeros((b, 1, gs, gs), dtype=torch.float32)
            m_eff = m_eff_g.expand(b, 1, out_size, out_size)

        # Edge-touch diagnostic fraction (tracks V7.1 §8.2 eta saturation)
        edge_touch = ((g_raw < 0.02) | (g_raw > 0.98)).float().mean()
        return {
            "ink": m_eff,
            "paper": paper_g,
            "black": black_g,
            "tau": vals.new_full((b, 1, 1, 1), self.fixed_tau),
            "temp": vals.new_full((b, 1, 1, 1), self.fixed_temp),
            "psf": vals.new_full((b, 1, 1, 1), self.fixed_psf),
            "gamma": vals.new_full((b, 1, 1, 1), self.fixed_gamma),
            "stain": vals.new_zeros((b, 1, 1, 1)),
            "grid": grid,
            "m_eff_global": vals[:, 0],
            "paper_global": vals[:, 1],
            "black_global": vals[:, 2],
            "edge_touch": edge_touch,
        }


class YDNet(nn.Module):
    """5-level Residual U-Net predicting relative damaged depth D from (Y, valid, context)."""

    def __init__(
        self,
        channels: tuple[int, ...] = (32, 64, 128, 256, 320),
        attention: bool = True,
        use_grid: bool = True,
        grid_amp: float = 0.12,
        grid_size: int = 4,
        eta_defaults: dict | None = None,
    ):
        super().__init__()
        if len(channels) != 5:
            raise ValueError("YD-Net expects 5 encoder levels")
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
        self.depth_head = nn.Conv2d(channels[0], 1, 1)
        self.eta = BoundedEtaHead(
            c,
            use_grid=use_grid,
            grid_amp=grid_amp,
            grid_size=grid_size,
            **(eta_defaults or {}),
        )

    def forward(
        self,
        image: torch.Tensor,
        valid: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError("expected Bx1xHxW")
        valid = torch.ones_like(image) if valid is None else valid.detach()
        if context is None:
            context = F.avg_pool2d(image, 4)
        context = F.interpolate(
            context, size=image.shape[-2:], mode="bilinear", align_corners=False
        )
        x = torch.cat((image, valid, context), dim=1)
        if self.depth_head.weight.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        skips = []
        for i, layer in enumerate(self.enc):
            x = layer(F.avg_pool2d(x, 2) if i else x)
            skips.append(x)
        z = self.mid(x)
        x = z
        for layer, res in zip(self.dec, reversed(skips[:-1])):
            x = layer(
                torch.cat(
                    (
                        F.interpolate(
                            x, size=res.shape[-2:], mode="bilinear", align_corners=False
                        ),
                        res,
                    ),
                    dim=1,
                )
            )
        # Signed relative height H in [-3.9, +3.1] matching DS H0/Hd gauge; D = -H
        h_raw = self.depth_head(x).float()
        h_hat = 3.5 * torch.tanh(h_raw / 3.5) - 0.4
        d_hat = -h_hat
        eta = self.eta(z, out_size=image.shape[-1])
        return {
            "H": h_hat,
            "D": d_hat,
            "eta": eta,
            "gauge": "H_ref=0; H outward+, D inward+",
        }


def _masked_mean(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (x * v).sum() / v.sum().clamp_min(1e-8)


def _diffs(x: torch.Tensor, spacing: float) -> tuple[torch.Tensor, torch.Tensor]:
    dx = (x[..., 1:, 1:] - x[..., 1:, :-1]) / spacing
    dy = (x[..., 1:, 1:] - x[..., :-1, 1:]) / spacing
    return dx, dy


def _charbonnier(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt(x.square() + eps * eps) - eps


def pair_loss(
    pred: dict[str, torch.Tensor],
    d_gt: torch.Tensor,
    valid: torch.Tensor,
    spacing: float,
    m_eff_gt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """V7.1 §4.2 paired geometric loss: masked L1 + 0.3*grad + 0.1*normal + 0.05*eta_eff."""
    d_hat = pred["D"].float()
    d_gt = d_gt.float()
    v = valid.detach().float()
    l1 = _masked_mean((d_hat - d_gt).abs(), v)
    dx, dy = _diffs(d_hat, spacing)
    ax, ay = _diffs(d_gt, spacing)
    vm = v[..., 1:, 1:] * v[..., :-1, 1:] * v[..., 1:, :-1]
    grad = _masked_mean((dx - ax).abs() + (dy - ay).abs(), vm)
    cos = (1.0 + dx * ax + dy * ay) / torch.sqrt(
        (1.0 + dx.square() + dy.square()) * (1.0 + ax.square() + ay.square())
    )
    normal = _masked_mean((1.0 - cos).clamp_min(0.0), vm)
    total = l1 + 0.3 * grad + 0.1 * normal

    eta_val = 0.0
    if m_eff_gt is not None:
        m_gt = m_eff_gt.float()
        # Only supervise identifiable effective global ink mass (median/mean on valid stone)
        m_pred_g = pred["eta"]["m_eff_global"].float()
        m_gt_g = (m_gt * v).sum(dim=(-2, -1)).squeeze(1) / v.sum(dim=(-2, -1)).squeeze(
            1
        ).clamp_min(1.0)
        eta_loss = (m_pred_g - m_gt_g.clamp(0.4, 8.0)).abs().mean() / 4.0
        total = total + 0.05 * eta_loss
        eta_val = float(eta_loss.detach())

    return total, {
        "l1": float(l1.detach()),
        "grad": float(grad.detach()),
        "normal": float(normal.detach()),
        "eta": eta_val,
    }


def real_obs_loss(
    pred: dict[str, torch.Tensor],
    y_real_roi: torch.Tensor,
    valid_roi: torch.Tensor,
    renderer,
    scales: tuple[int, ...] = (7, 21),
    lambda_eta: float = 0.002,
    lambda_phys: float = 0.005,
    grad_w: float = 0.01,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    """V7.1 §4.2 differentiable real re-render loss through frozen R1s (NO no_grad!)."""
    if any(p.requires_grad for p in renderer.parameters()):
        raise ValueError("renderer R must stay frozen")
    h_hat = pred["H"]
    eta = pred["eta"]
    size = y_real_roi.shape[-1]
    opts = {
        k: eta[k]
        for k in ("ink", "paper", "black", "tau", "temp", "psf", "gamma", "stain")
    }
    # The per-model PSF is constant over the whole batch.
    opts["psf"] = opts["psf"][:1]
    y_hat = renderer(h_hat, size=size, scales=scales, **opts)["I"]

    v = valid_roi.detach().float()
    obs = 0.0
    for sc, wt in zip((1, 2, 4, 8), (0.15, 0.25, 0.30, 0.30)):
        vw = F.avg_pool2d(v, sc)
        diff = F.avg_pool2d(
            (y_real_roi.float() - y_hat.float()) * v, sc
        ) / vw.clamp_min(1e-6)
        obs = obs + wt * _masked_mean(_charbonnier(diff), vw)

    dx, dy = _diffs(y_real_roi.float() - y_hat.float(), 1.0)
    vm = v[..., 1:, 1:] * v[..., :-1, 1:] * v[..., 1:, :-1]
    obs_grad = _masked_mean(_charbonnier(dx) + _charbonnier(dy), vm)
    obs_total = obs + grad_w * obs_grad

    # Weak eta grid smoothness & depth spike penalty (never crushes real carved grooves)
    grid = eta["grid"]
    gdx, gdy = _diffs(grid, 1.0)
    eta_reg = grid.square().mean() + gdx.square().mean() + gdy.square().mean()
    a = (h_hat.shape[-1] - size) // 2
    hdx, hdy = _diffs(h_hat[..., a : a + size, a : a + size].float(), 1.0)
    spikes = _masked_mean(F.relu(hdx.abs() - 1.8) + F.relu(hdy.abs() - 1.8), vm)
    # Range soft guard on parent H outside [-3.0, 1.0]
    rng_pen = (F.relu(h_hat.float() - 0.8) + F.relu(-h_hat.float() - 3.0)).mean()
    total = obs_total + lambda_eta * eta_reg + lambda_phys * (spikes + 0.5 * rng_pen)
    return (
        total,
        {
            "obs": float(obs_total.detach()),
            "eta_reg": float(eta_reg.detach()),
            "spikes": float(spikes.detach()),
            "edge_touch": float(eta["edge_touch"].detach()),
        },
        y_hat.detach(),
    )


@torch.no_grad()
def height_metrics(
    pred_d: torch.Tensor, gt_d: torch.Tensor, spacing: float
) -> dict[str, float]:
    p = pred_d.float()
    g = gt_d.float()
    mae = float((p - g).abs().mean().item())
    rmse = float(torch.sqrt((p - g).square().mean()).item())
    dx, dy = _diffs(p, spacing)
    ax, ay = _diffs(g, spacing)
    grad_l1 = float(((dx - ax).abs() + (dy - ay).abs()).mean().item())
    _, np_ = shade(-p, spacing)
    _, ng_ = shade(-g, spacing)
    cos = (np_ * ng_).sum(dim=1).clamp(-1.0, 1.0)
    ndeg = float(torch.acos(cos).mean().item() * (180.0 / math.pi))
    return {"mae": mae, "rmse": rmse, "grad_l1": grad_l1, "normal_deg": ndeg}
