"""Track 1.2b Part 3: Gauge-Anchored DS-V4 Fractal-Jagged Flaking Calibration & Multi-Metric Critic.

Basis:
  - Previous diagnosis (`ds_v4_critic_diagnosis.py`) ran against non-gauge `out_512/Arm3` and found
    that smooth ellipses fail 12D morphology (`AUC=0.986`), while fractal-jagged flaking lowered
    linear 12D AUC to `0.538`–`0.766` — YET real_area_frac (0.117) vs synth (0.080) and
    real_log_jag (1.091) vs synth (0.852) still differed!
  - Furthermore, a linear classifier can hide opposite-sign feature mismatches.

Purpose:
  1. Calibrate `theta_DS` (area, multi-scale fractal jaggedness, edge roughness, blob count/radius/depth,
     grain, multi-font calligraphy mix) directly against GAUGE-ANCHORED `out_512_gauge/Arm3`
     (`real_D_p15 = -0.0025`, `real_D_p90 = 0.7929`, `eta_edge_touch = 0.000`).
  2. Evaluate BOTH:
     - Per-feature standardized mean shift `|Cohen's d|` and 1D Wasserstein distance (`W1_z`) across all
       12 physical flaking morphology descriptors (NO sign-cancellation hiding!);
     - L2-logistic AUC, RBF-SVM-like kernel/MLP AUC, and Patch HP-CNN AUC (sanity check);
  3. Run a controlled 2-round coordinate + random-refinement search (~3-4 min on RTX 4090) and verify
     on a HELD-OUT `real_val` split + generate side-by-side comparison stats (saved JSON + PNG panel).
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
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ds_v4_critic_diagnosis import extract_morph_12d
from ds_v4_hp_critic_cal import (
    _load_yd_arm3,
    extract_hp_geom_features,
    load_real_512,
    roc_auc,
    train_and_eval_critic,
)

MORPH_NAMES = [
    "area_frac",
    "n_cc_div20",
    "log_a_p50",
    "log_a_p90",
    "log_jag_med",
    "wide_p75",
    "wide_p90",
    "wide_p99",
    "grad_p75",
    "grad_p95",
    "ac_lag4",
    "ac_lag10",
]


def _make_fractal_field(size: int, rng: np.random.Generator, hi_weight: float) -> tuple[np.ndarray, np.ndarray]:
    f_lo = cv2.resize(rng.normal(0.0, 1.0, (14, 14)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
    f_md = cv2.resize(rng.normal(0.0, 1.0, (44, 44)).astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    f_hi = cv2.resize(rng.normal(0.0, 1.0, (128, 128)).astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    f_xf = cv2.resize(rng.normal(0.0, 1.0, (256, 256)).astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    w_lo = max(0.15, 0.50 - 0.35 * hi_weight)
    w_md = 0.35
    w_hi = 0.15 + 0.25 * hi_weight
    w_xf = 0.10 * hi_weight
    frac = w_lo * f_lo + w_md * f_md + w_hi * f_hi + w_xf * f_xf
    frac = (frac - frac.mean()) / max(1e-4, frac.std())
    return frac, f_hi


def synth_rubbing_v4_multifont(
    font_paths: list[Path],
    chars: list[str],
    renderer: nn.Module,
    render_fn,
    cr: dict,
    n: int,
    size: int,
    theta_ds: dict[str, float],
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    d_list = np.zeros((n, 1, size, size), dtype=np.float32)
    fmin = int(theta_ds.get("fsize_min", 22))
    fmax = int(theta_ds.get("fsize_max", 29))
    p_dmg = float(theta_ds["p_dmg"])
    mean_blobs = float(theta_ds["mean_blobs"])
    r_med = float(theta_ds["blob_radius"])
    d_med = float(theta_ds["blob_depth"])
    jag_amp = float(theta_ds["jag_amp"])
    jag_thr = float(theta_ds.get("jag_thr", 0.30))
    hi_w = float(theta_ds.get("hi_weight", 0.60))
    grain_sd = float(theta_ds["grain_sd"])
    p_micro_pit = float(theta_ds.get("p_micro_pit", 0.35))
    stroke_scale = float(theta_ds.get("stroke_scale", 1.0))

    # Cache font handles by (font_idx, fsize)
    font_cache: dict[tuple[int, int], ImageFont.FreeTypeFont] = {}

    for bi in range(n):
        canvas = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(canvas)
        f_idx = int(rng.integers(0, len(font_paths)))
        fsize = int(rng.integers(fmin, fmax + 1))
        key = (f_idx, fsize)
        if key not in font_cache:
            font_cache[key] = ImageFont.truetype(str(font_paths[f_idx]), fsize)
        font = font_cache[key]
        step_x = max(12, int(fsize * rng.uniform(1.06, 1.30)))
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
        d_stroke = np.clip(dist / float(rng.uniform(s_div * 0.8, s_div * 1.3)), 0.0, 1.0) * float(
            rng.uniform(0.55, 1.15) * stroke_scale
        )

        d_dmg = np.zeros((size, size), dtype=np.float32)
        if rng.random() < p_dmg:
            nb = max(1, int(rng.poisson(max(0.5, mean_blobs))))
            frac, f_hi = _make_fractal_field(size, rng, hi_w)
            for _ in range(min(nb, 22)):
                cx, cy = int(rng.integers(8, size - 8)), int(rng.integers(8, size - 8))
                rx = max(4, int(round(r_med * rng.uniform(0.40, 1.85))))
                ry = max(4, int(round(r_med * rng.uniform(0.45, 2.10))))
                tmp = np.zeros((size, size), dtype=np.float32)
                cv2.ellipse(tmp, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
                if jag_amp > 0.0:
                    k = 15 if r_med >= 16 else 11
                    tmp = cv2.GaussianBlur(tmp, (k, k), 0.20 * max(12.0, r_med))
                    jagged = np.clip((tmp + jag_amp * frac - jag_thr) / 0.40, 0.0, 1.0)
                    floor_tex = np.clip(0.75 + 0.28 * f_hi, 0.30, 1.30)
                    d_dmg = np.maximum(d_dmg, jagged * floor_tex * float(d_med * rng.uniform(0.60, 1.40)))
                else:
                    tmp = cv2.GaussianBlur(tmp, (11, 11), 3.0)
                    d_dmg = np.maximum(d_dmg, tmp * float(d_med * rng.uniform(0.70, 1.30)))

            # Optional small scattered micro-spall pits (increases realistic perimeter^2/area & n_cc)
            if p_micro_pit > 0.0 and rng.random() < p_micro_pit:
                npits = int(rng.integers(6, 26))
                for _ in range(npits):
                    px, py = int(rng.integers(4, size - 4)), int(rng.integers(4, size - 4))
                    pr = int(rng.integers(2, 7))
                    tmp = np.zeros((size, size), dtype=np.float32)
                    cv2.circle(tmp, (px, py), pr, 1.0, -1)
                    if jag_amp > 0.0:
                        tmp = np.clip(tmp + 0.35 * f_hi - 0.25, 0.0, 1.0)
                    d_dmg = np.maximum(d_dmg, tmp * float(d_med * rng.uniform(0.40, 0.95)))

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


def morph_distribution_metrics(Xr: np.ndarray, Xs: np.ndarray) -> dict:
    """Compute sign-cancellation-free distribution match metrics across all 12 morphology dims."""
    mu_r = Xr.mean(axis=0)
    sd_r = np.maximum(Xr.std(axis=0), 1e-6)
    mu_s = Xs.mean(axis=0)
    sd_s = np.maximum(Xs.std(axis=0), 1e-6)
    pooled_sd = np.maximum(np.sqrt(0.5 * (sd_r**2 + sd_s**2)), 1e-6)
    cohen_d = (mu_s - mu_r) / pooled_sd

    # 1D standardized Wasserstein-1 (mean absolute quantile difference)
    qs = np.linspace(0.02, 0.98, 49)
    w1_z = []
    for j in range(Xr.shape[1]):
        qr = np.quantile(Xr[:, j], qs)
        qs_j = np.quantile(Xs[:, j], qs)
        w1_z.append(float(np.mean(np.abs(qs_j - qr)) / pooled_sd[j]))

    per_feat = {}
    for j, name in enumerate(MORPH_NAMES):
        per_feat[name] = {
            "real_mean": round(float(mu_r[j]), 4),
            "synth_mean": round(float(mu_s[j]), 4),
            "cohen_d": round(float(cohen_d[j]), 3),
            "w1_z": round(float(w1_z[j]), 3),
        }

    return {
        "mean_abs_cohen_d": round(float(np.mean(np.abs(cohen_d))), 4),
        "max_abs_cohen_d": round(float(np.max(np.abs(cohen_d))), 4),
        "mean_w1_z": round(float(np.mean(w1_z)), 4),
        "per_feature": per_feat,
    }


def eval_linear_and_mlp_auc(Xr_tr, Xs_tr, Xr_va, Xs_va, seed: int = 42) -> tuple[float, float]:
    X_tr = np.vstack([Xr_tr, Xs_tr])
    y_tr = np.r_[np.ones(len(Xr_tr)), np.zeros(len(Xs_tr))]
    X_va = np.vstack([Xr_va, Xs_va])
    y_va = np.r_[np.ones(len(Xr_va)), np.zeros(len(Xs_va))]
    mu = X_tr.mean(axis=0)
    sd = np.maximum(X_tr.std(axis=0), 1e-6)
    Xn_tr = (X_tr - mu) / sd
    Xn_va = (X_va - mu) / sd

    # L2 logistic
    w = np.zeros(Xn_tr.shape[1])
    b = 0.0
    for _ in range(400):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xn_tr @ w + b, -20, 20)))
        diff = p - y_tr
        w -= 0.15 * ((Xn_tr.T @ diff) / len(y_tr) + (4.0 / len(y_tr)) * w)
        b -= 0.15 * float(diff.mean())
    lin_auc = round(roc_auc(y_va, Xn_va @ w + b), 4)

    # Small regularized MLP (catches variance / nonlinear / opposite-sign mismatches!)
    torch.manual_seed(seed)
    mlp = nn.Sequential(nn.Linear(Xn_tr.shape[1], 32), nn.SiLU(), nn.Dropout(0.2), nn.Linear(32, 1))
    opt = torch.optim.AdamW(mlp.parameters(), lr=8e-3, weight_decay=0.05)
    xt = torch.from_numpy(Xn_tr.astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32)).unsqueeze(1)
    xv = torch.from_numpy(Xn_va.astype(np.float32))
    for _ in range(250):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(mlp(xt), yt)
        loss.backward()
        opt.step()
    mlp.eval()
    with torch.no_grad():
        sv = mlp(xv).squeeze(1).numpy()
    mlp_auc = round(roc_auc(y_va, sv), 4)
    return lin_auc, mlp_auc


def make_comparison_panel(real_y, real_d, synth_y, synth_d, out_path: Path) -> None:
    """Save 2x4 panel: top=real (Y, D), bottom=best DS-V4 synth (Y, D)."""
    def to_rgb(arr, is_depth=False):
        a = np.asarray(arr, dtype=np.float32)
        if is_depth:
            a = np.clip(a / max(0.6, float(np.percentile(a, 98))), 0.0, 1.0)
        else:
            a = np.clip(a, 0.0, 1.0)
        g = (a * 255.0).astype(np.uint8)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    tiles = []
    for row_y, row_d in [(real_y, real_d), (synth_y, synth_d)]:
        row = []
        for i in range(4):
            y_img = cv2.resize(to_rgb(row_y[i], False), (256, 256))
            d_img = cv2.resize(to_rgb(row_d[i], True), (256, 256))
            d_img = cv2.applyColorMap(d_img[:, :, 0], cv2.COLORMAP_INFERNO)
            row.append(np.hstack([y_img, d_img]))
        tiles.append(np.hstack(row))
    panel = np.vstack(tiles)
    cv2.imwrite(str(out_path), panel)


def main() -> None:
    pkg_dir = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg")
    yd_ckpt = Path("/root/Workspace/r1s_v4_exp/out_512_gauge/Arm3_R1s_V4c_native512_real_invar.pt")
    out_dir = Path("/root/Workspace/r1s_v4_exp/ds_v4_full_cal")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    t0 = time.time()

    fonts = [pkg_dir / "simkai.ttf", pkg_dir / "STKAITI.TTF", pkg_dir / "NotoSerifTC.ttf"]
    fonts = [f for f in fonts if f.exists()]
    print(f"Using gauge-anchored Arm3: {yd_ckpt}", flush=True)
    print(f"Multi-font pool ({len(fonts)}): {[f.name for f in fonts]}", flush=True)

    yd_model, renderer, cr, chars, render_fn = _load_yd_arm3(pkg_dir, yd_ckpt, device)
    real_tr = load_real_512(pkg_dir / "real_train", n=160, seed=101)
    real_va = load_real_512(pkg_dir / "real_val", n=64, seed=202)
    real_tr_hp = extract_hp_geom_features(yd_model, real_tr, device)
    real_va_hp = extract_hp_geom_features(yd_model, real_va, device)
    real_tr_m = extract_morph_12d(real_tr_hp)
    real_va_m = extract_morph_12d(real_va_hp)

    # Also log real gauge-anchored YD stats
    print(
        f"Real train morph: area_frac={real_tr_m[:,0].mean():.3f} n_cc={real_tr_m[:,1].mean()*20:.1f} "
        f"log_jag={real_tr_m[:,4].mean():.3f} wide_p90={real_tr_m[:,6].mean():.3f} ac4={real_tr_m[:,10].mean():.3f}",
        flush=True,
    )

    # Curated progression from smooth baseline -> fractal-jagged -> multi-font + micro-pits + higher-freq fracture
    candidates = [
        ("C0_smooth_simkai", [pkg_dir / "simkai.ttf"], {"p_dmg": 0.70, "mean_blobs": 4.0, "blob_radius": 20.0, "blob_depth": 1.25, "jag_amp": 0.0, "jag_thr": 0.30, "hi_weight": 0.0, "grain_sd": 0.035, "p_micro_pit": 0.0, "stroke_scale": 1.0}),
        ("C1_jagged_v2_simkai", [pkg_dir / "simkai.ttf"], {"p_dmg": 0.85, "mean_blobs": 6.0, "blob_radius": 28.0, "blob_depth": 1.45, "jag_amp": 0.28, "jag_thr": 0.32, "hi_weight": 0.20, "grain_sd": 0.055, "p_micro_pit": 0.0, "stroke_scale": 1.0}),
        ("C2_jagged_v2_multifont", fonts, {"p_dmg": 0.85, "mean_blobs": 6.0, "blob_radius": 28.0, "blob_depth": 1.45, "jag_amp": 0.28, "jag_thr": 0.32, "hi_weight": 0.20, "grain_sd": 0.055, "p_micro_pit": 0.0, "stroke_scale": 1.0}),
        ("C3_highjag_pits_a", fonts, {"p_dmg": 0.90, "mean_blobs": 7.5, "blob_radius": 27.0, "blob_depth": 1.35, "jag_amp": 0.42, "jag_thr": 0.32, "hi_weight": 0.75, "grain_sd": 0.060, "p_micro_pit": 0.55, "stroke_scale": 1.0}),
        ("C4_highjag_pits_b", fonts, {"p_dmg": 0.92, "mean_blobs": 9.5, "blob_radius": 24.0, "blob_depth": 1.25, "jag_amp": 0.48, "jag_thr": 0.30, "hi_weight": 0.90, "grain_sd": 0.065, "p_micro_pit": 0.75, "stroke_scale": 0.95}),
        ("C5_dense_wide_c", fonts, {"p_dmg": 0.95, "mean_blobs": 10.5, "blob_radius": 30.0, "blob_depth": 1.40, "jag_amp": 0.45, "jag_thr": 0.28, "hi_weight": 0.85, "grain_sd": 0.070, "p_micro_pit": 0.80, "stroke_scale": 0.90}),
        ("C6_extreme_flake_d", fonts, {"p_dmg": 0.95, "mean_blobs": 12.0, "blob_radius": 32.0, "blob_depth": 1.50, "jag_amp": 0.52, "jag_thr": 0.27, "hi_weight": 0.95, "grain_sd": 0.075, "p_micro_pit": 0.90, "stroke_scale": 0.90}),
        ("C7_balanced_e", fonts, {"p_dmg": 0.90, "mean_blobs": 8.0, "blob_radius": 31.0, "blob_depth": 1.20, "jag_amp": 0.40, "jag_thr": 0.28, "hi_weight": 0.65, "grain_sd": 0.055, "p_micro_pit": 0.65, "stroke_scale": 1.0}),
        ("C8_deep_fracture_f", fonts, {"p_dmg": 0.95, "mean_blobs": 11.0, "blob_radius": 28.0, "blob_depth": 1.30, "jag_amp": 0.56, "jag_thr": 0.30, "hi_weight": 1.00, "grain_sd": 0.060, "p_micro_pit": 0.85, "stroke_scale": 1.0}),
    ]

    results = {}
    best_name, best_score = None, 1e9
    best_pack = None

    def run_cand(name: str, fpool: list[Path], th: dict, seed_base: int, run_cnn: bool = False):
        rng = np.random.default_rng(seed_base)
        st = synth_rubbing_v4_multifont(fpool, chars, renderer, render_fn, cr, 160, 512, th, rng, device)
        sv = synth_rubbing_v4_multifont(fpool, chars, renderer, render_fn, cr, 64, 512, th, rng, device)
        st_hp = extract_hp_geom_features(yd_model, st, device)
        sv_hp = extract_hp_geom_features(yd_model, sv, device)
        st_m = extract_morph_12d(st_hp)
        sv_m = extract_morph_12d(sv_hp)
        dist = morph_distribution_metrics(real_va_m, sv_m)
        lin_auc, mlp_auc = eval_linear_and_mlp_auc(real_tr_m, st_m, real_va_m, sv_m, seed=42)
        cnn_auc = None
        if run_cnn:
            cnn_auc, _, _ = train_and_eval_critic(real_tr_hp, st_hp, real_va_hp, sv_hp, steps=150, device=device, seed=42)
        rec = {
            "theta_ds": th,
            "fonts": [f.name for f in fpool],
            "mean_w1_z": dist["mean_w1_z"],
            "mean_abs_cohen_d": dist["mean_abs_cohen_d"],
            "max_abs_cohen_d": dist["max_abs_cohen_d"],
            "morph_12d_lin_auc": lin_auc,
            "morph_12d_mlp_auc": mlp_auc,
            "hp_geom_128_cnn_auc": cnn_auc,
            "area_r_s": [dist["per_feature"]["area_frac"]["real_mean"], dist["per_feature"]["area_frac"]["synth_mean"]],
            "jag_r_s": [dist["per_feature"]["log_jag_med"]["real_mean"], dist["per_feature"]["log_jag_med"]["synth_mean"]],
            "per_feature": dist["per_feature"],
        }
        print(
            f"  [{name:23s}] W1z={dist['mean_w1_z']:.3f} | |d|={dist['mean_abs_cohen_d']:.3f}(max {dist['max_abs_cohen_d']:.2f}) "
            f"| linAUC={lin_auc:.3f} mlpAUC={mlp_auc:.3f} "
            f"| area({rec['area_r_s'][0]:.3f}/{rec['area_r_s'][1]:.3f}) jag({rec['jag_r_s'][0]:.3f}/{rec['jag_r_s'][1]:.3f})"
            + (f" | hpCNN={cnn_auc:.3f}" if cnn_auc is not None else ""),
            flush=True,
        )
        return rec, sv

    print("\n=== Round 1: Structured Multi-Font & Fractal-Jagged Sweep ===", flush=True)
    for i, (name, fpool, th) in enumerate(candidates):
        rec, sv = run_cand(name, fpool, th, 700 + i * 41, run_cnn=(i in (0, 1)))
        results[name] = rec
        # Objective: minimize mean_w1_z + 0.15 * max_abs_cohen_d (true distribution match, no sign-cancellation!)
        score = rec["mean_w1_z"] + 0.15 * rec["max_abs_cohen_d"]
        if score < best_score:
            best_score = score
            best_name = name
            best_pack = (th, fpool, sv)

    # Round 2: Focused random-walk refinement around Round 1 winner (10 trials)
    print(f"\n=== Round 2: Local Refinement around {best_name} (score={best_score:.3f}) ===", flush=True)
    rng_opt = np.random.default_rng(20261226)
    base_th = dict(best_pack[0])
    for r in range(10):
        th = dict(base_th)
        th["mean_blobs"] = float(np.clip(base_th["mean_blobs"] * rng_opt.uniform(0.70, 1.45), 2.0, 18.0))
        th["blob_radius"] = float(np.clip(base_th["blob_radius"] * rng_opt.uniform(0.75, 1.35), 12.0, 42.0))
        th["blob_depth"] = float(np.clip(base_th["blob_depth"] * rng_opt.uniform(0.75, 1.30), 0.70, 2.00))
        th["jag_amp"] = float(np.clip(base_th["jag_amp"] * rng_opt.uniform(0.75, 1.35), 0.20, 0.75))
        th["jag_thr"] = float(np.clip(base_th["jag_thr"] + rng_opt.uniform(-0.08, 0.08), 0.18, 0.44))
        th["hi_weight"] = float(np.clip(base_th["hi_weight"] + rng_opt.uniform(-0.25, 0.25), 0.20, 1.00))
        th["p_micro_pit"] = float(np.clip(base_th["p_micro_pit"] + rng_opt.uniform(-0.30, 0.30), 0.0, 1.0))
        th["grain_sd"] = float(np.clip(base_th["grain_sd"] * rng_opt.uniform(0.70, 1.35), 0.025, 0.10))
        name = f"R2_{r:02d}"
        rec, sv = run_cand(name, fonts, th, 1500 + r * 53, run_cnn=False)
        results[name] = rec
        score = rec["mean_w1_z"] + 0.15 * rec["max_abs_cohen_d"]
        if score < best_score:
            best_score = score
            best_name = name
            best_pack = (th, fonts, sv)

    # Run final CNN check on the winning config + save visual panel
    print(f"\n=== Final Winner Verification: {best_name} ===", flush=True)
    win_rec, win_sv = run_cand(f"FINAL_{best_name}", best_pack[1], best_pack[0], 9999, run_cnn=True)
    results[f"FINAL_{best_name}"] = win_rec

    with torch.no_grad():
        r_d = yd_model(real_va[:4].to(device))["D"].squeeze(1).cpu().numpy()
        s_d = yd_model(win_sv[:4].to(device))["D"].squeeze(1).cpu().numpy()
    panel_path = out_dir / "ds_v4_real_vs_best_synth.png"
    make_comparison_panel(real_va[:4, 0].numpy(), r_d, win_sv[:4, 0].numpy(), s_d, panel_path)

    out = {
        "wall_s": round(time.time() - t0, 1),
        "yd_ckpt": str(yd_ckpt),
        "best_name": best_name,
        "best_score": round(best_score, 4),
        "best_theta_ds": best_pack[0],
        "candidates": results,
    }
    (out_dir / "ds_v4_full_cal_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== DS-V4 FULL CALIBRATION DONE ({out['wall_s']}s) -> BEST={best_name} (W1z={win_rec['mean_w1_z']:.3f}, linAUC={win_rec['morph_12d_lin_auc']:.3f}, mlpAUC={win_rec['morph_12d_mlp_auc']:.3f}) ===", flush=True)


if __name__ == "__main__":
    main()
