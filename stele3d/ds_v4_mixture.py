"""Calibrated DS-V4.2 H1 Hybrid Physical Damage Mixture Module.

Validated empirically on RTX 4090 (see `docs/exp/r1s-v4-physics-cal.md` §6–§7):
  - Distribution match vs real FPHDR under gauge-anchored `Arm3`:
    W1_z 1.080 -> 0.701 (-35.1%), max|Cohen's d| 2.83 -> 1.28 (-54.8%),
    12D linear/MLP critic AUC in golden calibration band (0.753 / 0.789).
  - Downstream causal proof (Res3DOCR 6-ch, 500 CJK chars, 4 morphologies + 2 unseen fonts):
    `H1_Hybrid_60F_25J_15S` (60% FBM_V42 + 25% JaggedOval + 15% Smooth, 3 calligraphy fonts)
    achieved AVG4 = 88.11% (+14.77 pp vs pure FBM), unseen diagonal fissures = 85.96% (+28.88 pp),
    unseen calligraphy fonts = 57.42% (+22.44 pp vs legacy smooth single-font),
    and void_abstain ROC-AUC = 0.9882 (vs legacy smooth 0.7806).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

DamageFamily = Literal["fbm_v42", "jagged_oval", "smooth", "void"]
SeverityTier = Literal["intact", "shallow", "medium", "severe", "void"]

# Pareto-optimal H1 mixture probabilities (verified against unseen 4th morphology & unseen fonts)
H1_MIXTURE_PROBS: tuple[tuple[str, float], ...] = (
    ("fbm_v42", 0.60),
    ("jagged_oval", 0.25),
    ("smooth", 0.15),
)

DEFAULT_FBM_PARAMS = {
    "fbm_thr_medium": 0.35,
    "fbm_thr_severe": -0.15,
    "fbm_soft": 1.15,
    "shelf_w": 0.55,
    "fine_tex": 0.14,
    "blur_sigma": 1.4,
    "grain_sd": 0.012,
}


@dataclass(frozen=True)
class DamageSampleMeta:
    family: str
    severity: str
    is_void: bool
    damaged_frac: float


def sample_fbm_2d(
    size: int,
    octaves: tuple[tuple[int, float], ...],
    rng: np.random.Generator,
) -> np.ndarray:
    """Zero-mean unit-variance 2D multi-octave fractional Brownian motion field."""
    acc = np.zeros((size, size), dtype=np.float32)
    for grid, weight in octaves:
        n = rng.normal(0.0, 1.0, (grid, grid)).astype(np.float32)
        interp = cv2.INTER_CUBIC if grid <= 32 else cv2.INTER_LINEAR
        acc += float(weight) * cv2.resize(n, (size, size), interpolation=interp)
    std = float(acc.std())
    return (acc - float(acc.mean())) / max(1e-4, std)


def apply_h1_damage_heightfield(
    h0: np.ndarray,
    severity: SeverityTier,
    rng: np.random.Generator,
    family: DamageFamily | None = None,
    *,
    max_depth: float = 1.5,
) -> tuple[np.ndarray, DamageSampleMeta]:
    """Apply calibrated DS-V4.2 H1 physical flaking/weathering to an inward carved heightfield `h0`.

    Args:
        h0: 2D float array [H, W] with carved stroke depth >= 0 (0 = intact flat stone surface).
        severity: One of {"intact", "shallow", "medium", "severe", "void"}.
        rng: NumPy random generator for deterministic reproducibility.
        family: Optional override; if None and severity in {"medium", "severe"}, samples from
                calibrated `H1_MIXTURE_PROBS` (60% fbm_v42, 25% jagged_oval, 15% smooth).
        max_depth: Clamp ceiling for inward depth field.

    Returns:
        (h_damaged, meta) where h_damaged is float32 [H, W] in [0, max_depth].
    """
    h = np.asarray(h0, dtype=np.float32).copy()
    sz_h, sz_w = h.shape
    sz = max(sz_h, sz_w)

    if severity == "intact":
        out = np.clip(h + rng.normal(0.0, 0.012, h.shape).astype(np.float32), 0.0, max_depth)
        return out, DamageSampleMeta("intact", "intact", False, 0.0)

    if severity == "shallow":
        scale = float(rng.uniform(0.14, 0.34))
        out = np.clip(h * scale + rng.normal(0.0, 0.018, h.shape).astype(np.float32), 0.0, max_depth)
        return out, DamageSampleMeta("shallow", "shallow", False, 0.0)

    if severity == "void" or family == "void":
        fbm = sample_fbm_2d(sz, ((4, 0.5), (10, 0.3), (24, 0.2)), rng)[:sz_h, :sz_w]
        cavity = np.clip(0.85 + 0.35 * fbm, 0.3, 1.4)
        out = np.clip(np.maximum(h * 0.03, cavity) + rng.normal(0.0, 0.02, h.shape).astype(np.float32), 0.0, max_depth)
        return out, DamageSampleMeta("void", "void", True, 1.0)

    if family is None:
        names = [k for k, _ in H1_MIXTURE_PROBS]
        probs = [p for _, p in H1_MIXTURE_PROBS]
        chosen = names[int(rng.choice(len(names), p=probs))]
    else:
        chosen = family

    dmg = np.zeros_like(h, dtype=np.float32)
    scale_r = sz / 96.0
    if chosen == "fbm_v42":
        fbm = sample_fbm_2d(sz, ((3, 0.42), (7, 0.30), (16, 0.18), (36, 0.10)), rng)[:sz_h, :sz_w]
        base_thr = DEFAULT_FBM_PARAMS["fbm_thr_medium"] if severity == "medium" else DEFAULT_FBM_PARAMS["fbm_thr_severe"]
        thr = base_thr + float(rng.normal(0.0, 0.25))
        raw = np.clip((fbm - thr) / DEFAULT_FBM_PARAMS["fbm_soft"], 0.0, 1.0)
        sw = DEFAULT_FBM_PARAMS["shelf_w"]
        shelf = sw * np.power(raw, 0.65) + (1.0 - sw) * np.power(raw, 1.65)
        sigma = max(0.8, DEFAULT_FBM_PARAMS["blur_sigma"] * scale_r)
        shelf = cv2.GaussianBlur(shelf, (0, 0), sigma)
        tex = sample_fbm_2d(sz, ((16, 0.55), (40, 0.45)), rng)[:sz_h, :sz_w]
        dmg = np.clip(shelf * (1.0 + DEFAULT_FBM_PARAMS["fine_tex"] * tex) * float(rng.uniform(0.75, 1.25)), 0.0, max_depth)
        noise_sd = DEFAULT_FBM_PARAMS["grain_sd"]
    elif chosen == "jagged_oval":
        frac = sample_fbm_2d(sz, ((6, 0.40), (16, 0.35), (40, 0.25)), rng)[:sz_h, :sz_w]
        nb = int(rng.integers(2, 5)) if severity == "medium" else int(rng.integers(3, 7))
        for _ in range(nb):
            cx = int(rng.integers(max(1, sz_w // 8), max(2, sz_w - sz_w // 8)))
            cy = int(rng.integers(max(1, sz_h // 8), max(2, sz_h - sz_h // 8)))
            rx = max(3, int(rng.integers(10, 24) * scale_r))
            ry = max(3, int(rng.integers(10, 26) * scale_r))
            tmp = np.zeros_like(h, dtype=np.float32)
            cv2.ellipse(tmp, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
            tmp = cv2.GaussianBlur(tmp, (0, 0), max(1.0, 2.5 * scale_r))
            jag = np.clip((tmp + 0.38 * frac - 0.32) / 0.40, 0.0, 1.0)
            dmg = np.maximum(dmg, jag * float(rng.uniform(0.7, 1.25)))
        for _ in range(int(rng.integers(3, 9))):
            px = int(rng.integers(max(1, sz_w // 12), max(2, sz_w - sz_w // 12)))
            py = int(rng.integers(max(1, sz_h // 12), max(2, sz_h - sz_h // 12)))
            cv2.circle(dmg, (px, py), max(1, int(rng.integers(2, 5) * scale_r)), float(rng.uniform(0.5, 1.0)), -1)
        noise_sd = 0.032
    else:  # smooth
        sev = 0.38 if severity == "medium" else 0.62
        nb = int(rng.integers(1, 3)) if severity == "medium" else int(rng.integers(2, 5))
        for _ in range(nb):
            cx = int(rng.integers(max(1, sz_w // 6), max(2, sz_w - sz_w // 6)))
            cy = int(rng.integers(max(1, sz_h // 6), max(2, sz_h - sz_h // 6)))
            rx = max(3, int(rng.integers(12, 26) * scale_r))
            ry = max(3, int(rng.integers(12, 26) * scale_r))
            tmp = np.zeros_like(h, dtype=np.float32)
            cv2.ellipse(tmp, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
            tmp = cv2.GaussianBlur(tmp, (0, 0), max(1.2, 3.0 * scale_r))
            dmg = np.maximum(dmg, tmp * float(rng.uniform(0.7, 1.2) * (1.0 + 0.3 * sev)))
        noise_sd = 0.020

    damaged_frac = float((dmg > 0.25).mean())
    out = np.clip(np.maximum(h, dmg) + rng.normal(0.0, noise_sd, h.shape).astype(np.float32), 0.0, max_depth)
    return out, DamageSampleMeta(chosen, severity, False, round(damaged_frac, 4))
