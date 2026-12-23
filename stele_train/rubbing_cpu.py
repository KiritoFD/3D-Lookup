"""Existing V3 acquisition and a fast independent float64 reference."""

import cv2
import numpy as np
from scipy.ndimage import correlate1d
from scipy.special import expit

from benchmarks.stele_joint_eval.degradation_sim.simulator_v3 import (
    FractureFloorScene,
    _field,
)

from .common import SEED, radii, streams

# Learnable rubbing / ink-transfer ("拓印没拓印上") parameters.
# psf, paper, black, gamma, stain are strictly LOCKED below (no contrast/blur gaming!).
RANGES = {
    "ink": (2.8, 6.5),
    "fade": (0.0, 0.55),
    "uneven": (0.05, 0.60),
    "tau": (0.08, 0.30),
    "temp": (0.02, 0.12),
    "dry_thresh": (0.15, 0.85),
    "dry_sharp": (1.5, 8.0),
}
BOUNDS = {
    "ink": (1.8, 7.5),
    "black": (0.0, 0.14),
    "paper": (0.75, 1.0),
    "psf": (0.0, 2.0),
    "gamma": (0.7, 2.2),
    "uneven": (0.0, 0.65),
    "tau": (0.03, 0.5),
    "temp": (0.02, 0.3),
    "fade": (0.0, 0.98),
    "dry_thresh": (0.05, 0.95),
    "dry_sharp": (1.0, 10.0),
    "stain": (-0.05, 0.05),
}


def view_recipe(meta, view=0, override=None):
    _, (_, _, _, rub, cam) = streams(
        meta["scene_id"], meta["split"], view, meta.get("seed", SEED)
    )
    seed_rub = int(rub.integers(2**62))
    seed_capture = int(cam.integers(2**62))
    mode = meta["theta_g"]["mode"]
    # Locked imaging/contrast baseline (no psf/paper/gamma/black updates by Critic)
    params = {
        "ink": float(rub.uniform(3.8, 5.8)),
        "black": float(rub.uniform(0.02, 0.05)),
        "paper": float(rub.uniform(0.84, 0.92)),
        "psf": float(cam.uniform(0.78, 1.12)),
        "gamma": float(cam.uniform(1.45, 1.56)),
        "uneven": float(rub.uniform(0.16, 0.44)),
        "tau": float(rub.uniform(0.11, 0.25)),
        "temp": float(rub.uniform(0.03, 0.09)),
        "fade": float(
            rub.uniform(0.65, 0.95) if mode == "ink_only" else rub.uniform(0.0, 0.22)
        ),
        "dry_thresh": float(rub.uniform(0.30, 0.65)),
        "dry_sharp": float(rub.uniform(2.5, 5.5)),
        "stain": float(rub.uniform(-0.012, 0.012)),
    }
    for k, v in (override or {}).items():
        if k not in BOUNDS:
            raise ValueError(f"unknown rubbing parameter: {k}")
        if not BOUNDS[k][0] <= v <= BOUNDS[k][1]:
            raise ValueError(f"{k}={v} outside {BOUNDS[k]}")
        params[k] = float(v)
    return {
        "scene_id": meta["scene_id"],
        "view_id": view,
        "seed_rub": seed_rub,
        "seed_capture": seed_capture,
        "theta_r": {k: v for k, v in params.items() if k not in ("psf", "gamma")},
        "theta_capture": {k: params[k] for k in ("psf", "gamma")},
    }


def nuisance(recipe, n):
    theta = {**recipe["theta_r"], **recipe["theta_capture"]}
    rng = np.random.default_rng(recipe["seed_rub"])
    coeff = rng.standard_normal((2, 4, 4), dtype="f4")
    coeff = np.tanh(coeff)
    coeff -= coeff.mean(axis=(1, 2), keepdims=True)
    ink, paper = [cv2.resize(c, (n, n), interpolation=cv2.INTER_LINEAR) for c in coeff]
    grain = _field(rng, n, 0.95)
    dry_field = 0.9 * _field(rng, n, n * 0.12) + 0.24 * _field(rng, n, n * 0.015)
    dry_thresh = float(theta.get("dry_thresh", 0.45))
    dry_sharp = float(theta.get("dry_sharp", 3.0))
    # Map dry_thresh in [0.15, 0.85] -> threshold offset in [-0.7, +0.9]
    thr = (dry_thresh - 0.45) * 2.0
    envelope = expit(dry_sharp * (dry_field - thr))
    fade = theta["fade"] * envelope
    effective = (
        theta["ink"]
        * np.clip(1 + theta["uneven"] * ink + 0.065 * grain, 0.15, 1.9)
        * (1 - fade)
    )
    sheet = np.clip(
        theta["paper"] + 0.05 * paper + 0.018 * _field(rng, n, 0.8), 0.72, 1.0
    )
    return theta, effective, sheet, fade, coeff


def soft_close(h, r, drop=0.75, eps=0.08):
    if eps <= 0 or r < 1 or drop < 0:
        raise ValueError("invalid soft kernel")
    kernel = np.exp(-drop * (np.arange(-r, r + 1) / r) ** 2 / eps)
    kernel /= kernel.sum()

    def dilate(a):
        mx = a.max()
        if (mx - a.min()) / eps > 650:
            raise ValueError("use log-domain reference for extreme dynamic range")
        e = np.exp((a - mx) / eps)
        for axis in (-1, -2):
            e = correlate1d(e, kernel, axis=axis, mode="nearest")
        return eps * np.log(e) + mx

    return -dilate(-dilate(h.astype(np.float64)))


class Legacy:
    # V3's rub() only uses these fields. Supply independent paper for a given Hd.
    rub = FractureFloorScene.rub
    _camera = FractureFloorScene._camera
    _crop = FractureFloorScene._crop

    def __init__(self, n, xy, size, rng):
        self.N, self.xy, self.size = n, xy, size
        self.px_scale = size / 128
        self.organic_bg = True
        for name, scale in zip(
            ("press", "drift", "anis", "ink_f", "paper", "pitnoise", "scan"),
            (8, 4, 3, 2.2, 0.65, 1.3, 1),
        ):
            setattr(self, name, _field(rng, n, scale * self.px_scale))


def render(h, meta, view=0, mode="R1s", override=None, eps=0.08, drop=0.75):
    x, y, size, _ = meta["crop_transform"]
    n = h.shape[-1]
    roi = np.s_[y : y + size, x : x + size]
    recipe = view_recipe(meta, view, override)
    rng = np.random.default_rng(recipe["seed_rub"])
    if mode == "R0":
        old = Legacy(n, (x, y), size, rng)
        image, fade = old.rub(
            h,
            _field(rng, n, size * 0.18).clip(0, 1),
            _field(rng, n, 4.0),
            recipe["theta_r"]["fade"],
            None,
        )
        return dict(
            **recipe,
            renderer=mode,
            I=image,
            visibility=1 - fade[roi],
            contact=None,
            obs_mask=fade[roi],
            severity_2d="unknown",
        )
    if mode not in ("R1s", "R1h"):
        raise ValueError(mode)
    theta, m, sheet, fade, coeff = nuisance(recipe, n)
    gap = np.zeros_like(h, dtype="f4")
    for radius in radii(size):
        if mode == "R1s":
            ref = soft_close(h, radius, drop, eps)
        else:
            ref = cv2.morphologyEx(
                h,
                cv2.MORPH_CLOSE,
                np.ones((2 * radius + 1,) * 2, "u1"),
                borderType=cv2.BORDER_REPLICATE,
            )
        gap += np.maximum(ref - h, 0) / 3
    contact = expit((theta["tau"] - gap) / theta["temp"])
    M = cv2.GaussianBlur(m * contact, (3, 3), 0.7, borderType=cv2.BORDER_REPLICATE)
    intensity = theta["black"] + (sheet - theta["black"]) * np.exp(-M) + theta["stain"]
    blur = cv2.GaussianBlur(
        intensity, (13, 13), max(0.001, theta["psf"]), borderType=cv2.BORDER_REPLICATE
    )
    image = np.clip(blur, 0, 1) ** theta["gamma"]
    return dict(
        **recipe,
        renderer=mode,
        I=image[roi].astype("f4"),
        context=cv2.resize(image, (size // 4, size // 4), interpolation=cv2.INTER_AREA),
        gap=gap[roi],
        contact=contact[roi],
        visibility=1 - fade[roi],
        obs_mask=fade[roi],
        severity_2d="unknown",
        coeff=coeff,
    )
