"""Track 1.2b Part 2B: Scale-Matched DS Critic Diagnosis & Fractal-Jagged Flaking Proof.

Hypothesis (following C2_hp_geom_512 AUC=1.000 falsification):
  1. Our first script drew synthetic chars at fsize=42..62 px against half-res real FPHDR
     (char size ~25 px), creating a 2x spatial-frequency mismatch that made ANY CNN saturate at AUC=1.0.
  2. Even at matched char scale (fsize=22..29 px), smooth Gaussian ellipses lack the jagged
     fracture boundaries of real carved stone flaking.

Controlled 4-Arm Critic Diagnosis + Smooth vs Fractal-Jagged Flaking Proof (on 4090):
  - C0_unmatched_scale_cnn : fsize=42..62 vs real y_half (~25 px) -> reproduces AUC=1.000
  - C1_matched_pixel_cnn   : fsize=22..29 matched! Raw pixels -> isolates 2D font/ink shortcut
  - C2_matched_hp_patch_cnn: fsize=22..29 matched! 1/4-scale band-pass YD + small-RF patch critic
  - C3_matched_morph_12d   : fsize=22..29 matched! 12-dim physical flaking morphology descriptors
                             (area, CC stats, perimeter^2/area jaggedness, wide-depth quantiles, autocorr)
  + Direct DS-V4 Geometry Test: Smooth Ellipses vs Fractal-Noise Jagged Flaking under BOTH C2 & C3!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ds_v4_hp_critic_cal import (
    SpectralCritic,
    _load_yd_arm3,
    extract_hp_geom_features,
    load_real_512,
    roc_auc,
    train_and_eval_critic,
)


def synth_rubbing_v4(
    font_path: Path,
    chars: list[str],
    renderer: nn.Module,
    render_fn,
    cr: dict,
    n: int,
    size: int,
    fsize_range: tuple[int, int],
    jagged_flaking: bool,
    theta_ds: dict[str, float],
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    d_list = np.zeros((n, 1, size, size), dtype=np.float32)
    p_dmg = float(theta_ds["p_dmg"])
    mean_blobs = float(theta_ds["mean_blobs"])
    r_med = float(theta_ds["blob_radius"])
    d_med = float(theta_ds["blob_depth"])
    grain_sd = float(theta_ds["grain_sd"])

    for bi in range(n):
        canvas = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(canvas)
        fsize = int(rng.integers(fsize_range[0], fsize_range[1] + 1))
        font = ImageFont.truetype(str(font_path), fsize)
        step_x = max(12, int(fsize * rng.uniform(1.08, 1.32)))
        step_y = max(12, int(fsize * rng.uniform(1.04, 1.24)))
        ox, oy = int(rng.integers(0, step_x)), int(rng.integers(0, step_y))
        for x in range(ox, size - fsize // 2, step_x):
            col_jitter = int(rng.integers(-2, 3))
            for y in range(oy, size - fsize // 2, step_y):
                if rng.random() < 0.06:
                    continue
                jx = col_jitter + int(rng.integers(-1, 2))
                jy = int(rng.integers(-1, 2))
                draw.text((x + jx, y + jy), chars[int(rng.integers(0, len(chars)))], fill=255, font=font)
        mask = (np.asarray(canvas, dtype=np.float32) / 255.0) > 0.25
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        s_div = max(1.5, fsize / 12.0)
        d_stroke = np.clip(dist / float(rng.uniform(s_div * 0.8, s_div * 1.3)), 0.0, 1.0) * float(rng.uniform(0.55, 1.15))

        d_dmg = np.zeros((size, size), dtype=np.float32)
        if rng.random() < p_dmg:
            nb = max(1, int(rng.poisson(max(0.5, mean_blobs))))
            # Multi-scale fractal fracture noise (for jagged flaking boundaries)
            if jagged_flaking:
                f_lo = cv2.resize(rng.normal(0.0, 1.0, (16, 16)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
                f_md = cv2.resize(rng.normal(0.0, 1.0, (48, 48)).astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
                f_hi = cv2.resize(rng.normal(0.0, 1.0, (128, 128)).astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
                frac = 0.50 * f_lo + 0.35 * f_md + 0.15 * f_hi
                frac = (frac - frac.mean()) / max(1e-4, frac.std())
            for _ in range(min(nb, 14)):
                cx, cy = int(rng.integers(12, size - 12)), int(rng.integers(12, size - 12))
                rx = max(5, int(round(r_med * rng.uniform(0.45, 1.75))))
                ry = max(5, int(round(r_med * rng.uniform(0.55, 1.95))))
                tmp = np.zeros((size, size), dtype=np.float32)
                cv2.ellipse(tmp, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
                if jagged_flaking:
                    tmp = cv2.GaussianBlur(tmp, (15, 15), 4.5)
                    # Carve jagged rock-fracture rim & internal stepped micro-spalls
                    jagged = np.clip((tmp + 0.28 * frac - 0.32) / 0.45, 0.0, 1.0)
                    # Rough floor height variation inside flaking pit
                    floor_tex = np.clip(0.75 + 0.25 * f_hi, 0.35, 1.25)
                    d_dmg = np.maximum(d_dmg, jagged * floor_tex * float(d_med * rng.uniform(0.65, 1.35)))
                else:
                    tmp = cv2.GaussianBlur(tmp, (11, 11), 3.0)
                    d_dmg = np.maximum(d_dmg, tmp * float(d_med * rng.uniform(0.7, 1.3)))

        grain = cv2.GaussianBlur(rng.normal(0.0, grain_sd, size=(size, size)).astype(np.float32), (3, 3), 0.8)
        d_list[bi, 0] = np.clip(np.maximum(d_stroke, d_dmg) + np.maximum(0.0, grain), 0.0, 2.5)

    d_t = torch.from_numpy(d_list).to(device)
    B = n
    m_g = torch.tensor(rng.uniform(1.8, 6.2, size=(B, 1, 1, 1)), device=device, dtype=torch.float32)
    p_g = torch.tensor(rng.uniform(0.84, 0.99, size=(B, 1, 1, 1)), device=device, dtype=torch.float32)
    b_g = torch.tensor(rng.uniform(0.002, 0.06, size=(B, 1, 1, 1)), device=device, dtype=torch.float32)
    eta = {
        "ink": m_g.expand(B, 1, size, size),
        "paper": p_g.expand(B, 1, size, size),
        "black": b_g.expand(B, 1, size, size),
        "tau": torch.full((B, 1, 1, 1), cr["tau"], device=device),
        "temp": torch.full((B, 1, 1, 1), cr["temp"], device=device),
        "psf": torch.full((B, 1, 1, 1), cr["psf"], device=device),
        "gamma": torch.full((B, 1, 1, 1), cr["gamma"], device=device),
        "stain": torch.zeros((B, 1, 1, 1), device=device),
    }
    with torch.no_grad():
        y = render_fn(renderer, d_t, eta)
    return y.cpu()


def extract_morph_12d(hp_feats: torch.Tensor) -> np.ndarray:
    """Compute 12 physical macro-damage morphology descriptors from [N, 3, 128, 128] HP YD maps."""
    arr = hp_feats.numpy()
    rows = []
    for x in arr:
        hp, wide, grad = x[0], x[1], x[2]
        # Threshold macro flaking blobs (wide > 0.85 std)
        bw = (wide > 0.85).astype(np.uint8)
        area_frac = float(bw.mean())
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_l) if stats[i, cv2.CC_STAT_AREA] >= 6]
        n_cc = len(areas)
        a_p50 = float(np.median(areas)) if areas else 0.0
        a_p90 = float(np.percentile(areas, 90)) if areas else 0.0
        # Perimeter^2 / (4*pi*Area) jaggedness of top CCs
        jags = []
        if areas:
            contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cnt in contours:
                a = cv2.contourArea(cnt)
                if a >= 10.0:
                    p = cv2.arcLength(cnt, True)
                    jags.append((p * p) / (4.0 * np.pi * a))
        jag_med = float(np.median(jags)) if jags else 1.0
        # Spatial autocorrelation at lag 4 & lag 10 on wide map
        ac4 = float(np.mean(wide[:, :-4] * wide[:, 4:]))
        ac10 = float(np.mean(wide[:, :-10] * wide[:, 10:]))
        rows.append([
            area_frac, n_cc / 20.0, np.log1p(a_p50), np.log1p(a_p90), np.log1p(jag_med),
            float(np.percentile(wide, 75)), float(np.percentile(wide, 90)), float(np.percentile(wide, 99)),
            float(np.percentile(grad, 75)), float(np.percentile(grad, 95)),
            ac4, ac10,
        ])
    return np.asarray(rows, dtype=np.float64)


def eval_linear_critic(Xr_tr, Xs_tr, Xr_va, Xs_va, l2: float = 4.0) -> float:
    X_tr = np.vstack([Xr_tr, Xs_tr])
    y_tr = np.r_[np.ones(len(Xr_tr)), np.zeros(len(Xs_tr))]
    X_va = np.vstack([Xr_va, Xs_va])
    y_va = np.r_[np.ones(len(Xr_va)), np.zeros(len(Xs_va))]
    mu = X_tr.mean(axis=0)
    sd = np.maximum(X_tr.std(axis=0), 1e-6)
    Xn_tr = (X_tr - mu) / sd
    Xn_va = (X_va - mu) / sd
    w = np.zeros(Xn_tr.shape[1])
    b = 0.0
    for _ in range(350):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xn_tr @ w + b, -20, 20)))
        diff = p - y_tr
        w -= 0.15 * ((Xn_tr.T @ diff) / len(y_tr) + (l2 / len(y_tr)) * w)
        b -= 0.15 * float(diff.mean())
    scores = Xn_va @ w + b
    return round(roc_auc(y_va, scores), 4)


def main() -> None:
    pkg_dir = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg")
    yd_ckpt = Path("/root/Workspace/r1s_v4_exp/out_512/Arm3_R1s_V4c_native512_real_invar.pt")
    out_dir = Path("/root/Workspace/r1s_v4_exp/ds_v4_cal")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    t0 = time.time()

    yd_model, renderer, cr, chars, render_fn = _load_yd_arm3(pkg_dir, yd_ckpt, device)
    real_tr = load_real_512(pkg_dir / "real_train", n=160, seed=101)
    real_va = load_real_512(pkg_dir / "real_val", n=64, seed=202)
    real_tr_hp = extract_hp_geom_features(yd_model, real_tr, device)
    real_va_hp = extract_hp_geom_features(yd_model, real_va, device)
    real_tr_m = extract_morph_12d(real_tr_hp)
    real_va_m = extract_morph_12d(real_va_hp)

    # 1. Scale-unmatched (fsize=42..62) vs Scale-matched (fsize=22..29) x {Smooth Ellipse, Fractal Jagged}
    configs = [
        ("S0_unmatched52_smooth", (42, 62), False, {"p_dmg": 0.70, "mean_blobs": 2.5, "blob_radius": 28.0, "blob_depth": 1.35, "grain_sd": 0.03}),
        ("S1_matched25_smooth", (22, 29), False, {"p_dmg": 0.70, "mean_blobs": 4.0, "blob_radius": 20.0, "blob_depth": 1.25, "grain_sd": 0.035}),
        ("S2_matched25_jagged_v1", (22, 29), True, {"p_dmg": 0.75, "mean_blobs": 4.5, "blob_radius": 24.0, "blob_depth": 1.30, "grain_sd": 0.045}),
        ("S3_matched25_jagged_v2", (22, 29), True, {"p_dmg": 0.85, "mean_blobs": 6.0, "blob_radius": 28.0, "blob_depth": 1.45, "grain_sd": 0.055}),
        ("S4_matched25_jagged_v3", (22, 29), True, {"p_dmg": 0.60, "mean_blobs": 3.0, "blob_radius": 18.0, "blob_depth": 1.05, "grain_sd": 0.040}),
    ]

    rows = {}
    for name, fsr, jag, th in configs:
        rng = np.random.default_rng(400 + len(rows) * 31)
        st = synth_rubbing_v4(pkg_dir / "simkai.ttf", chars, renderer, render_fn, cr, 160, 512, fsr, jag, th, rng, device)
        sv = synth_rubbing_v4(pkg_dir / "simkai.ttf", chars, renderer, render_fn, cr, 64, 512, fsr, jag, th, rng, device)
        st_hp = extract_hp_geom_features(yd_model, st, device)
        sv_hp = extract_hp_geom_features(yd_model, sv, device)
        st_m = extract_morph_12d(st_hp)
        sv_m = extract_morph_12d(sv_hp)

        pix_auc, _, _ = train_and_eval_critic(real_tr, st, real_va, sv, steps=150, device=device, seed=42)
        cnn_hp_auc, _, _ = train_and_eval_critic(real_tr_hp, st_hp, real_va_hp, sv_hp, steps=150, device=device, seed=42)
        morph_auc = eval_linear_critic(real_tr_m, st_m, real_va_m, sv_m, l2=4.0)
        # Also compute real-vs-synth mean jaggedness & area_frac directly
        rows[name] = {
            "fsize_range": list(fsr),
            "jagged_flaking": jag,
            "pixel_512_cnn_auc": pix_auc,
            "hp_geom_128_cnn_auc": cnn_hp_auc,
            "morph_12d_linear_auc": morph_auc,
            "real_area_frac": round(float(real_va_m[:, 0].mean()), 4),
            "synth_area_frac": round(float(sv_m[:, 0].mean()), 4),
            "real_log_jag": round(float(real_va_m[:, 4].mean()), 4),
            "synth_log_jag": round(float(sv_m[:, 4].mean()), 4),
        }
        print(
            f"  [{name:24s}] pix512_AUC={pix_auc:.4f} | hp128_CNN_AUC={cnn_hp_auc:.4f} | "
            f"morph12D_AUC={morph_auc:.4f} | area(R={rows[name]['real_area_frac']:.3f},S={rows[name]['synth_area_frac']:.3f}) "
            f"jag(R={rows[name]['real_log_jag']:.3f},S={rows[name]['synth_log_jag']:.3f})",
            flush=True,
        )

    out = {"wall_s": round(time.time() - t0, 1), "diagnosis": rows}
    (out_dir / "ds_v4_critic_diagnosis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== CRITIC DIAGNOSIS DONE ({out['wall_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
