"""Frozen-critic intervention diagnostics, with no update to the sampler."""

import numpy as np
import torch
from torch.nn import functional as F

from .calibrate import Critic, auc, predict, real_set, scan
from .common import ROOT, SEED, dump, radii, read
from .evaluate import gallery
from .geometry import scene
from .glyph_bank import Bank
from .rubbing_cpu import render
from .sampler import sample


def lowpass(x):
    return F.interpolate(
        F.avg_pool2d(x, 2), scale_factor=2, mode="bilinear", align_corners=False
    )


def probe(model, x, y):
    a, b = predict(model, x), predict(model, y)
    # Sign-invariant separability also detects an inverted score.
    score = auc(a, b)
    return {
        "auc": score,
        "separability": max(score, 1 - score),
        "real_logit": float(a.mean()),
        "fake_logit": float(b.mean()),
    }


def summarize(x):
    g = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
    return {
        "mean": float(x.mean()),
        "std": float(x.std()),
        "mean_abs_dx": float(g),
        "dark_fraction": float((x < 0.1).float().mean()),
        "white_fraction": float((x > 0.72).float().mean()),
    }


def main():
    torch.set_num_threads(2)
    out = ROOT / "p2"
    model = Critic()
    model.load_state_dict(
        torch.load(out / "D_val.pt", map_location="cpu", weights_only=True)
    )
    model.eval().requires_grad_(False)
    bank = Bank()
    real = real_set(bank, "val", False, 128)
    state = read(out / "sampler_versions.json")["states"][-1]
    params, _ = sample(state, np.random.default_rng(SEED + 77), len(real))
    baseline = []
    centered = []
    for i, theta in enumerate(params):
        s = scene(
            bank, f"diagnostic/{i}", 128, kind="proxy", mode="clean", background=False
        )
        m = s["meta"]
        # Identical geometry and observation noise. Shift only the crop and
        # retain the full support even at the extremes of the placement prior.
        offset = 2 * max(radii(128)) + 8
        _, x, y = m["layout"][4]
        origin = [
            int(np.clip(t + round(128 * 0.68 / 2) - 64, offset, 320 - 128 - offset))
            for t in (x, y)
        ]
        mid = {**m, "crop_transform": [*origin, 128, 128]}
        for info, dest in ((m, baseline), (mid, centered)):
            dest.append(scan(render(s["Hd"], info, override=theta)["I"]))
    x, y = [
        torch.tensor(np.stack(t))[:, None].mul(255).round() / 255
        for t in (baseline, centered)
    ]
    stats = {
        "n": len(real),
        "source": "train proxy generation vs held-out real",
        "unshifted": probe(model, real, x),
        "centered": probe(model, real, y),
        "both_lowpass": probe(model, lowpass(real), lowpass(x)),
        "centered_both_lowpass": probe(model, lowpass(real), lowpass(y)),
        "statistics": {
            "real": summarize(real),
            "synthetic": summarize(x),
            "centered": summarize(y),
        },
    }
    # Common occluder. Measure removal of the logit gap rather than the class labels.
    gap = predict(model, real).mean() - predict(model, x).mean()
    heat = np.empty((8, 8))
    for i in range(8):
        for j in range(8):
            a, b = real.clone(), x.clone()
            for t in (a, b):
                t[:, :, i * 8 : i * 8 + 8, j * 8 : j * 8 + 8] = 0.15
            heat[i, j] = gap - (predict(model, a).mean() - predict(model, b).mean())
    stats["occlusion_logit_gap_drop"] = heat.tolist()
    dump(out / "shortcut_probe.json", stats)
    panels = [
        (str(i), [a[i, 0].numpy() for a in (real, x, y, lowpass(real), lowpass(y))])
        for i in range(12)
    ]
    gallery(
        out / "shortcut_probe.png",
        ["real", "random crop", "centered", "real LP", "centered LP"],
        panels,
        160,
    )
    print({k: v for k, v in stats.items() if k != "occlusion_logit_gap_drop"})


if __name__ == "__main__":
    main()
