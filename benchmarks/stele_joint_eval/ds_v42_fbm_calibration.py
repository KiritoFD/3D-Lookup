"""Track 1.2b Part 4: DS-V4.2 Continuous Terraced FBM Flaking Calibration.

Basis (Visual + Per-Feature Diagnosis of R2_08 on Gauge-Anchored Arm3):
  Although R2_08 collapsed 12D linear/MLP AUC from (0.978, 1.000) to (0.547, 0.633),
  visual side-by-side inspection AND per-feature Cohen's d revealed three exact physical gaps:
    1. `grad_p75` (+1.11d) & `grad_p95` (+1.37d) TOO HIGH -> speckled background grain (0.068)
       and overly steep binary-like cliff walls on flaking holes.
    2. `wide_p75` (-0.97d) & `wide_p90` (+0.92d) TOO BIMODAL -> discrete solid-white oval patches
       rather than connected, softly terraced, organically sprawling real rock-exfoliation fields.
    3. `log_a_p50` (+0.98d) -> isolated pits slightly too large while lacking wispy half-flaked rims.

Purpose:
  Replace discrete sharp ovals + speckled noise with **Continuous Terraced FBM Rock-Exfoliation**:
    - Correlated multi-octave FBM ridge/basin field (4 octaves from 6x6 to 96x96) modulated by
      a few broad soft regional envelopes (NOT sharp ellipses!);
    - Smooth soft-stepped weathering ramp (gradual flaking shelf + rough inner pit, NO binary cliff);
    - Clean stone background (`grain_sd = 0.010..0.022`) + realistic bright carved strokes!
  Verify against gauge-anchored `out_512_gauge/Arm3` on ALL 12 morphology dims (`W1_z`, `|Cohen's d|`,
  `max|d|`, linear & MLP AUC) and save visual 2x4 comparison PNG.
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
from ds_v4_full_calibration import (
    MORPH_NAMES,
    eval_linear_and_mlp_auc,
    make_comparison_panel,
    morph_distribution_metrics,
)
from ds_v4_hp_critic_cal import _load_yd_arm3, extract_hp_geom_features, load_real_512


def _fbm_2d(size: int, octaves: tuple[tuple[int, float], ...], rng: np.random.Generator) -> np.ndarray:
    acc = np.zeros((size, size), dtype=np.float32)
    for grid, weight in octaves:
        n = rng.normal(0.0, 1.0, (grid, grid)).astype(np.float32)
        up = cv2.resize(n, (size, size), interpolation=cv2.INTER_CUBIC if grid <= 32 else cv2.INTER_LINEAR)
        acc += weight * up
    acc = (acc - acc.mean()) / max(1e-4, acc.std())
    return acc


def synth_rubbing_v42_fbm(
    font_paths: list[Path],
    chars: list[str],
    renderer: nn.Module,
    render_fn,
    cr: dict,
    n: int,
    size: int,
    theta: dict[str, float],
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    d_list = np.zeros((n, 1, size, size), dtype=np.float32)
    fmin = int(theta.get("fsize_min", 22))
    fmax = int(theta.get("fsize_max", 29))
    p_dmg = float(theta["p_dmg"])
    fbm_thr = float(theta["fbm_thr"])         # threshold for sprawling exfoliation field
    fbm_soft = float(theta["fbm_soft"])       # softness of terraced rim (larger -> gentler slope)
    fbm_depth = float(theta["fbm_depth"])     # peak depth of exfoliation basin
    shelf_weight = float(theta["shelf_w"])    # fraction of gentle shallow weathering shelf
    env_blobs = float(theta["env_blobs"])     # broad soft regional envelopes (0..3)
    env_radius = float(theta["env_radius"])   # large radius (60..140 px)
    fine_tex = float(theta["fine_tex"])       # internal rock-floor roughness amplitude
    grain_sd = float(theta["grain_sd"])       # clean stone grain (0.010..0.024)
    stroke_scale = float(theta.get("stroke_scale", 1.18))
    blur_sigma = float(theta.get("blur_sigma", 2.2))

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
        step_x = max(12, int(fsize * rng.uniform(1.04, 1.24)))
        step_y = max(12, int(fsize * rng.uniform(1.02, 1.20)))
        ox, oy = int(rng.integers(0, step_x)), int(rng.integers(0, step_y))
        for x in range(ox, size - fsize // 2, step_x):
            col_jitter = int(rng.integers(-2, 3))
            for y in range(oy, size - fsize // 2, step_y):
                if rng.random() < 0.04:
                    continue
                draw.text(
                    (x + col_jitter + int(rng.integers(-1, 2)), y + int(rng.integers(-1, 2))),
                    chars[int(rng.integers(0, len(chars)))],
                    fill=255,
                    font=font,
                )
        mask = (np.asarray(canvas, dtype=np.float32) / 255.0) > 0.25
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        s_div = max(1.4, fsize / 13.5)
        d_stroke = np.clip(dist / float(rng.uniform(s_div * 0.72, s_div * 1.15)), 0.0, 1.0) * float(
            rng.uniform(0.75, 1.25) * stroke_scale
        )

        d_dmg = np.zeros((size, size), dtype=np.float32)
        if rng.random() < p_dmg:
            # 1. Sprawling continuous multi-octave FBM exfoliation field
            fbm = _fbm_2d(size, ((5, 0.42), (12, 0.30), (28, 0.18), (64, 0.10)), rng)
            # 2. Optional broad smooth regional envelope (creates organic connected flaking regions)
            if env_blobs > 0.0:
                env = np.zeros((size, size), dtype=np.float32)
                nb = max(1, int(rng.poisson(env_blobs)))
                for _ in range(min(nb, 6)):
                    cx, cy = int(rng.integers(0, size)), int(rng.integers(0, size))
                    rx = max(24, int(env_radius * rng.uniform(0.65, 1.55)))
                    ry = max(24, int(env_radius * rng.uniform(0.65, 1.65)))
                    tmp = np.zeros((size, size), dtype=np.float32)
                    cv2.ellipse(tmp, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
                    env = np.maximum(env, tmp)
                env = cv2.GaussianBlur(env, (0, 0), max(14.0, env_radius * 0.45))
                env = np.clip(env / max(0.35, float(env.max())), 0.0, 1.0)
                field = fbm * 0.65 + (env - 0.35) * 1.55
            else:
                field = fbm

            # 3. Sample per-page severity jitter
            thr_j = fbm_thr + float(rng.normal(0.0, 0.28))
            raw_basin = np.clip((field - thr_j) / max(0.25, fbm_soft), 0.0, 1.0)
            # Terraced shelf: blends gentle power curve (shallow rim) + deeper core
            shelf = np.power(raw_basin, 0.65) * shelf_weight + np.power(raw_basin, 1.65) * (1.0 - shelf_weight)
            # Smooth cliff transitions to match real flaking gradient spectrum
            if blur_sigma > 0.0:
                shelf = cv2.GaussianBlur(shelf, (0, 0), blur_sigma)
            # Subtle internal stone-cleavage texture (ONLY inside flaking, keeps intact stone clean!)
            tex = _fbm_2d(size, ((32, 0.55), (96, 0.45)), rng)
            d_dmg = np.clip(shelf * (1.0 + fine_tex * tex) * float(fbm_depth * rng.uniform(0.75, 1.25)), 0.0, 2.2)

        # Clean low-amplitude stone background grain
        grain = cv2.GaussianBlur(rng.normal(0.0, grain_sd, size=(size, size)).astype(np.float32), (3, 3), 0.9)
        d_list[bi, 0] = np.clip(np.maximum(d_stroke, d_dmg) + np.maximum(0.0, grain), 0.0, 2.5)

    d_t = torch.from_numpy(d_list).to(device)
    B = n
    # Slightly stronger ink/paper contrast closer to real FPHDR clean-stone white-on-black rubbings
    m_g = torch.tensor(rng.uniform(2.2, 6.2, size=(B, 1, 1, 1)), device=device, dtype=torch.float32)
    p_g = torch.tensor(rng.uniform(0.86, 0.99, size=(B, 1, 1, 1)), device=device, dtype=torch.float32)
    b_g = torch.tensor(rng.uniform(0.002, 0.045, size=(B, 1, 1, 1)), device=device, dtype=torch.float32)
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


def main() -> None:
    pkg_dir = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg")
    yd_ckpt = Path("/root/Workspace/r1s_v4_exp/out_512_gauge/Arm3_R1s_V4c_native512_real_invar.pt")
    out_dir = Path("/root/Workspace/r1s_v4_exp/ds_v42_fbm_cal")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    t0 = time.time()

    fonts = [pkg_dir / "simkai.ttf", pkg_dir / "STKAITI.TTF", pkg_dir / "NotoSerifTC.ttf"]
    yd_model, renderer, cr, chars, render_fn = _load_yd_arm3(pkg_dir, yd_ckpt, device)
    real_tr = load_real_512(pkg_dir / "real_train", n=160, seed=101)
    real_va = load_real_512(pkg_dir / "real_val", n=64, seed=202)
    real_tr_hp = extract_hp_geom_features(yd_model, real_tr, device)
    real_va_hp = extract_hp_geom_features(yd_model, real_va, device)
    real_tr_m = extract_morph_12d(real_tr_hp)
    real_va_m = extract_morph_12d(real_va_hp)

    configs = [
        ("F0_fbm_base", {"p_dmg": 0.90, "fbm_thr": 0.65, "fbm_soft": 1.15, "fbm_depth": 0.95, "shelf_w": 0.55, "env_blobs": 2.0, "env_radius": 95.0, "fine_tex": 0.14, "grain_sd": 0.016, "blur_sigma": 2.5, "stroke_scale": 1.18}),
        ("F1_fbm_gentle_wide", {"p_dmg": 0.90, "fbm_thr": 0.50, "fbm_soft": 1.45, "fbm_depth": 0.80, "shelf_w": 0.65, "env_blobs": 2.5, "env_radius": 115.0, "fine_tex": 0.12, "grain_sd": 0.012, "blur_sigma": 3.5, "stroke_scale": 1.22}),
        ("F2_fbm_moderate", {"p_dmg": 0.85, "fbm_thr": 0.80, "fbm_soft": 1.30, "fbm_depth": 0.85, "shelf_w": 0.60, "env_blobs": 1.8, "env_radius": 100.0, "fine_tex": 0.18, "grain_sd": 0.014, "blur_sigma": 2.8, "stroke_scale": 1.25}),
        ("F3_fbm_clean_soft", {"p_dmg": 0.88, "fbm_thr": 0.60, "fbm_soft": 1.55, "fbm_depth": 0.72, "shelf_w": 0.70, "env_blobs": 2.2, "env_radius": 120.0, "fine_tex": 0.15, "grain_sd": 0.010, "blur_sigma": 3.8, "stroke_scale": 1.28}),
        ("F4_fbm_strong_shelf", {"p_dmg": 0.92, "fbm_thr": 0.42, "fbm_soft": 1.65, "fbm_depth": 0.78, "shelf_w": 0.78, "env_blobs": 2.0, "env_radius": 110.0, "fine_tex": 0.16, "grain_sd": 0.012, "blur_sigma": 3.2, "stroke_scale": 1.25}),
        ("F5_fbm_no_env", {"p_dmg": 0.90, "fbm_thr": 0.75, "fbm_soft": 1.40, "fbm_depth": 0.85, "shelf_w": 0.65, "env_blobs": 0.0, "env_radius": 100.0, "fine_tex": 0.15, "grain_sd": 0.012, "blur_sigma": 3.0, "stroke_scale": 1.22}),
        ("F6_fbm_crisper", {"p_dmg": 0.88, "fbm_thr": 0.68, "fbm_soft": 1.15, "fbm_depth": 0.88, "shelf_w": 0.55, "env_blobs": 2.0, "env_radius": 90.0, "fine_tex": 0.22, "grain_sd": 0.014, "blur_sigma": 1.8, "stroke_scale": 1.22}),
    ]

    results = {}
    best_name, best_score, best_pack = None, 1e9, None
    for i, (name, th) in enumerate(configs):
        rng = np.random.default_rng(3100 + i * 37)
        st = synth_rubbing_v42_fbm(fonts, chars, renderer, render_fn, cr, 160, 512, th, rng, device)
        sv = synth_rubbing_v42_fbm(fonts, chars, renderer, render_fn, cr, 64, 512, th, rng, device)
        st_hp = extract_hp_geom_features(yd_model, st, device)
        sv_hp = extract_hp_geom_features(yd_model, sv, device)
        st_m = extract_morph_12d(st_hp)
        sv_m = extract_morph_12d(sv_hp)
        dist = morph_distribution_metrics(real_va_m, sv_m)
        lin_auc, mlp_auc = eval_linear_and_mlp_auc(real_tr_m, st_m, real_va_m, sv_m, seed=42)
        pf = dist["per_feature"]
        rec = {
            "theta": th,
            "mean_w1_z": dist["mean_w1_z"],
            "mean_abs_cohen_d": dist["mean_abs_cohen_d"],
            "max_abs_cohen_d": dist["max_abs_cohen_d"],
            "morph_12d_lin_auc": lin_auc,
            "morph_12d_mlp_auc": mlp_auc,
            "area_r_s": [pf["area_frac"]["real_mean"], pf["area_frac"]["synth_mean"]],
            "jag_r_s": [pf["log_jag_med"]["real_mean"], pf["log_jag_med"]["synth_mean"]],
            "grad75_r_s": [pf["grad_p75"]["real_mean"], pf["grad_p75"]["synth_mean"]],
            "grad95_r_s": [pf["grad_p95"]["real_mean"], pf["grad_p95"]["synth_mean"]],
            "per_feature": pf,
        }
        results[name] = rec
        score = rec["mean_w1_z"] + 0.15 * rec["max_abs_cohen_d"]
        print(
            f"  [{name:20s}] W1z={rec['mean_w1_z']:.3f} | |d|={rec['mean_abs_cohen_d']:.3f}(max {rec['max_abs_cohen_d']:.2f}) "
            f"| lin={lin_auc:.3f} mlp={mlp_auc:.3f} "
            f"| area({rec['area_r_s'][0]:.3f}/{rec['area_r_s'][1]:.3f}) jag({rec['jag_r_s'][0]:.3f}/{rec['jag_r_s'][1]:.3f}) "
            f"| g75({rec['grad75_r_s'][0]:.2f}/{rec['grad75_r_s'][1]:.2f}) g95({rec['grad95_r_s'][0]:.2f}/{rec['grad95_r_s'][1]:.2f})",
            flush=True,
        )
        if score < best_score:
            best_score = score
            best_name = name
            best_pack = (th, sv)

    with torch.no_grad():
        r_d = yd_model(real_va[:4].to(device))["D"].squeeze(1).cpu().numpy()
        s_d = yd_model(best_pack[1][:4].to(device))["D"].squeeze(1).cpu().numpy()
    panel_path = out_dir / "ds_v42_fbm_real_vs_best_synth.png"
    make_comparison_panel(real_va[:4, 0].numpy(), r_d, best_pack[1][:4, 0].numpy(), s_d, panel_path)

    out = {"wall_s": round(time.time() - t0, 1), "best_name": best_name, "best_score": round(best_score, 4), "best_theta": best_pack[0], "results": results}
    (out_dir / "ds_v42_fbm_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== DS-V4.2 FBM DONE ({out['wall_s']}s) -> BEST={best_name} (score={best_score:.3f}, W1z={results[best_name]['mean_w1_z']:.3f}) ===", flush=True)


if __name__ == "__main__":
    main()
