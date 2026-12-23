"""Differentiable renderer tests on CPU. GPU execution requires explicit authorization in run.py."""

import cv2
import numpy as np
import torch

from .common import ROOT, dump
from .evaluate import gallery, primitives
from .rubbing_cpu import render, soft_close
from .rubbing_torch import Renderer, close, observe


def audit(device="cpu", out=ROOT / "p0"):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    cases = primitives(65)
    arr = np.stack(list(cases.values()))
    h = torch.tensor(arr[:, None], device=device)
    opts = {"tau": 0.13, "temp": 0.065, "ink": 3.0, "black": 0.04, "paper": 0.91}

    def values(x, mode="R1s"):
        return Renderer(mode)(x, scales=(5,), **opts)

    soft = values(h)
    ref = np.stack([soft_close(x, 5) for x in arr])
    err = float(abs(close(h, 5).cpu().numpy()[:, 0] - ref).max())
    shifts = (soft["I"] - values(h + 2.0)["I"]).abs().max().item()
    rot90 = (
        (soft["I"].rot90(1, (-1, -2)) - values(h.rot90(1, (-1, -2)))["I"])
        .abs()
        .max()
        .item()
    )
    assert max(err, shifts, rot90) < 3e-5
    assert (
        soft["gap"][0].max() < 1e-6 and soft["gap"][1, :, 11:-11, 11:-11].max() < 1e-6
    )
    assert soft["contact"][5, 0, 32, 32] > 0.8 and soft["gap"][2].max() > 0
    gap = torch.linspace(0, 2, 101, device=device).view(-1, 1, 1, 1)
    I, c = observe(gap, **opts)
    dark, _ = observe(gap, **{**opts, "ink": 4.0})
    assert (
        (c.diff(dim=0) <= 0).all()
        and (dark <= I + 1e-6).all()
        and I.min() >= 0.04
        and I.max() <= 0.91001
    )
    angles = {}
    for angle in (30, 45):
        mat = cv2.getRotationMatrix2D((32, 32), angle, 1.0)

        def rotate(x, mat=mat):
            return np.stack(
                [
                    cv2.warpAffine(a, mat, (65, 65), borderMode=cv2.BORDER_REPLICATE)
                    for a in x
                ]
            )

        rotated = values(torch.tensor(rotate(arr)[:, None], device=device))
        angles[angle] = {
            k: float(
                abs(
                    rotate(soft[k].cpu().numpy()[:, 0]) - rotated[k].cpu().numpy()[:, 0]
                )[:, 16:-16, 16:-16].mean()
            )
            for k in ("I", "gap", "contact")
        }
    rng = np.random.default_rng(42)
    tests = []
    for dtype in (torch.float32, torch.float64):
        x = torch.tensor(
            rng.normal(0, 0.2, (1, 1, 27, 27)),
            dtype=dtype,
            device=device,
            requires_grad=True,
        )
        direction = torch.tensor(rng.normal(size=x.shape), device=device, dtype=dtype)

        def score(z):
            return (close(z, 4) - z).square().mean()

        grad = torch.autograd.grad(score(x), x)[0]
        analytic = (direction * grad).sum().item()
        assert abs(analytic) > 1e-8 and torch.isfinite(grad).all()
        series = []
        for delta in (1e-2, 1e-3, 1e-4):
            fd = (
                (
                    score(x.detach() + delta * direction)
                    - score(x.detach() - delta * direction)
                )
                / (2 * delta)
            ).item()
            series.append(
                {
                    "step": delta,
                    "fd": fd,
                    "rel": abs(fd - analytic) / max(abs(analytic), 1e-6),
                }
            )
        assert min(a["rel"] for a in series) < 0.05
        tests.append({"dtype": str(dtype), "analytic": analytic, "steps": series})
    panels = []
    images = {}
    gradients = {}
    stats = {}
    for mode in ("R1s", "R1h", "R1d"):
        var = h.clone().requires_grad_()
        img = values(var, mode)["I"]
        grad = torch.autograd.grad(img.sum(), var)[0].abs()
        assert torch.isfinite(grad).all() and grad.max() > 0
        stats[mode] = {
            "coverage": float((grad > 1e-5).float().mean()),
            "mean": float(grad.mean()),
            "p99": float(torch.quantile(grad, 0.99)),
            "max": float(grad.max()),
            "norm": float(grad.norm()),
        }
        gradients[mode] = grad.cpu().numpy()[:, 0]
        images[mode] = img.detach().cpu().numpy()[:, 0]
    for j, name in enumerate(cases):
        meta = {
            "scene_id": name,
            "crop_transform": [0, 0, 65, 65],
            "split": "val",
            "theta_g": {"mode": "clean"},
        }
        old = render(arr[j], meta, mode="R0")["I"]
        panels.append(
            (
                name,
                [
                    0.6 + 0.43 * arr[j],
                    old,
                    images["R1h"][j],
                    images["R1s"][j],
                    images["R1d"][j],
                    soft["gap"][j, 0].cpu().numpy(),
                    soft["contact"][j, 0].cpu().numpy(),
                    gradients["R1s"][j] / 2,
                ],
            )
        )
    gallery(
        out / "render_primitives.png",
        ["height", "V3", "square", "soft", "disk", "gap", "contact", "|dI/dH| / 2"],
        panels,
        144,
    )
    sweep = []
    for eps in (0.03, 0.08, 0.15):
        for drop in (0.25, 0.75, 1.5):
            a = close(h, 5, drop, eps)
            delta = (a - h).clamp_min(0)
            perturb = torch.tensor(
                rng.normal(0, 1e-4, h.shape), device=device, dtype=h.dtype
            )
            noisy = (close(h + perturb, 5, drop, eps) - h - perturb).clamp_min(0)
            diff = (observe(noisy, **opts)[0] - observe(delta, **opts)[0]).abs()
            sweep.append(
                {
                    "eps": eps,
                    "drop": drop,
                    "mean": float(diff.mean()),
                    "p99": float(torch.quantile(diff, 0.99)),
                }
            )
    report = {
        "cases": list(cases),
        "max_reference": err,
        "translation": shifts,
        "rot90": rot90,
        "angles": angles,
        "gradients": stats,
        "differences": tests,
        "perturbation": sweep,
        "device": device,
        "disk_image_mae": float(abs(images["R1d"] - images["R1s"]).mean()),
    }
    dump(out / "renderer_cpu.json", report)
    print(report)


if __name__ == "__main__":
    audit()
