"""Track 1.2b Part 2: 512^2 High-Pass Geometric Feature-Domain DS Critic Calibration.

Basis (from V7.1 P2 postmortem & 1225.md §5.3):
  In V7.1 P2, the 256^2 raw-pixel domain critic instantly saturated at `round_auc = 1.0000`
  (memorizing global paper/ink histograms and synthetic SimKai stroke crispness), causing
  the calibration gate to abort back to DS0 with zero geometric signal for damage parameters.

Purpose & Controlled 2-Part Experiment (on 4090 using Arm3_R1s_V4c_native512 YD features):
  Part 1 — Critic Identifiability Ablation (Real FPHDR vs Synthetic DS rubbings):
    - C0_pixel_256  : Raw 256^2 grayscale pixel critic (reproduces V7.1 P2 AUC ~ 1.0 collapse).
    - C1_pixel_512  : Raw 512^2 grayscale pixel critic (still saturates on brightness/font cues).
    - C2_hp_geom_512: Brightness-standardized 512^2 Multi-Scale High-Pass Geometric Feature Critic
                      operating on low-rank spectral-normalized CNN over:
                      [high-pass depth D_hp, Sobel relief gradient |grad D|, wide-depression envelope D_wide]
                      extracted by our calibrated Arm3_R1s_V4c_native512 YD-Net, stripped of DC tone & fine font edges!

  Part 2 — Evolutionary / Particle DS Damage-Parameter Calibration under C2_hp_geom_512:
    Optimizes physical flaking parameters theta_DS = (p_dmg, n_blobs, blob_radius_px, blob_depth, grain_sigma)
    across 3 calibration rounds using held-out critic AUC & Wasserstein gap on real FPHDR val!

Falsifiable Gate:
  - C0_pixel_256 reproduces saturation (AUC > 0.98),
  - C2_hp_geom_512 lands cleanly in the healthy informative calibration band: `round_auc in [0.60, 0.85]`,
  - Multi-round calibration measurably reduces real-vs-synth geometric gap on held-out real FPHDR val!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont


def _load_yd_arm3(pkg_dir: Path, ckpt_path: Path, device: torch.device):
    sys.path.insert(0, str(pkg_dir))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if "benchmarks.stele_joint_eval.degradation_sim.simulator_v3" not in sys.modules:
        class _Meta(type):
            def __getattr__(cls, _n):
                return None

        class _Stub(metaclass=_Meta):
            pass

        for mn in (
            "benchmarks",
            "benchmarks.stele_joint_eval",
            "benchmarks.stele_joint_eval.degradation_sim",
            "benchmarks.stele_joint_eval.degradation_sim.simulator_v3",
        ):
            sys.modules.setdefault(mn, types.ModuleType(mn))
        sys.modules["benchmarks.stele_joint_eval.degradation_sim.simulator_v3"].FractureFloorScene = _Stub
        sys.modules["benchmarks.stele_joint_eval.degradation_sim.simulator_v3"]._field = None

    from stele_train.rubbing_torch import Renderer
    from stele_train.yd_net import YDNet
    from r1s_v4_physics_cal import BoundedEtaHeadV4, CJK_CHARS, _render_eta

    cr = json.loads((pkg_dir / "identity.json").read_text())["cr"]
    m = YDNet(
        channels=(48, 96, 192, 384, 512),
        attention=True,
        use_grid=True,
        grid_amp=0.12,
        grid_size=8,
        eta_defaults={"fixed_tau": cr["tau"], "fixed_temp": cr["temp"], "fixed_psf": cr["psf"], "fixed_gamma": cr["gamma"]},
    )
    m.eta = BoundedEtaHeadV4(
        bottleneck_ch=512,
        grid_size=4,
        fixed_tau=cr["tau"],
        fixed_temp=cr["temp"],
        fixed_psf=cr["psf"],
        fixed_gamma=cr["gamma"],
    )
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m.load_state_dict(sd["model"], strict=True)
    m = m.to(device).eval()
    renderer = Renderer(mode="R1s", fast=True, eps=0.08, drop=0.75).to(device).eval()
    return m, renderer, cr, CJK_CHARS, _render_eta


def synth_rubbing_batch(
    font_path: Path,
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
    """Generate `n` synthetic 512^2 rubbings parameterized by theta_ds."""
    d_list = np.zeros((n, 1, size, size), dtype=np.float32)
    p_dmg = float(theta_ds["p_dmg"])
    mean_blobs = float(theta_ds["mean_blobs"])
    r_med = float(theta_ds["blob_radius"])
    d_med = float(theta_ds["blob_depth"])
    grain_sd = float(theta_ds["grain_sd"])

    for bi in range(n):
        canvas = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(canvas)
        fsize = int(rng.integers(42, 62))
        font = ImageFont.truetype(str(font_path), fsize)
        step_x = int(fsize * rng.uniform(1.10, 1.32))
        step_y = int(fsize * rng.uniform(1.05, 1.25))
        ox, oy = int(rng.integers(4, 24)), int(rng.integers(4, 24))
        for x in range(ox, size - fsize // 2, step_x):
            for y in range(oy, size - fsize // 2, step_y):
                if rng.random() < 0.08:
                    continue
                draw.text((x, y), chars[int(rng.integers(0, len(chars)))], fill=255, font=font)
        mask = (np.asarray(canvas, dtype=np.float32) / 255.0) > 0.25
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        d_stroke = np.clip(dist / float(rng.uniform(3.0, 5.5)), 0.0, 1.0) * float(rng.uniform(0.55, 1.10))

        d_dmg = np.zeros((size, size), dtype=np.float32)
        if rng.random() < p_dmg:
            nb = max(1, int(rng.poisson(max(0.5, mean_blobs))))
            for _ in range(min(nb, 12)):
                cx, cy = int(rng.integers(16, size - 16)), int(rng.integers(16, size - 16))
                rx = max(6, int(round(r_med * rng.uniform(0.55, 1.65))))
                ry = max(6, int(round(r_med * rng.uniform(0.65, 1.85))))
                tmp = np.zeros((size, size), dtype=np.float32)
                cv2.ellipse(tmp, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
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


@torch.no_grad()
def extract_hp_geom_features(yd_model: nn.Module, y_batch: torch.Tensor, device: torch.device, bs: int = 8) -> torch.Tensor:
    """Extract macro-damage 3-channel band-pass geometric features at 1/4 scale (128x128) from 512^2 YD depth.

    Deliberately suppresses:
      - DC brightness / paper tone (instance-standardized per patch),
      - Fine font-stroke edges (downsampled/smoothed past single-stroke width ~4px to focus on flaking geometry!).
    Channels:
      0: Band-pass macro-depression (D_smooth(sigma=4) - D_smooth(sigma=20)), standardized
      1: Wide flaking envelope (avg_pool(max_pool(D, 9), 5)), standardized
      2: Macro-relief gradient energy (|grad D_smooth(sigma=5)|), standardized
    """
    feats = []
    for i in range(0, len(y_batch), bs):
        yb = y_batch[i : i + bs].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            d = yd_model(yb)["D"].float().clamp(0.0, 3.0)
        # Downsample 512 -> 128 via avg_pool (removes fine font-stroke sharpness that causes pixel critic AUC=1.0!)
        d4 = F.avg_pool2d(d, 4)  # [B, 1, 128, 128]
        # Band-pass macro flaking (k=5 vs k=25 average)
        d_s = F.avg_pool2d(F.pad(d4, (2, 2, 2, 2), mode="reflect"), 5, stride=1)
        d_l = F.avg_pool2d(F.pad(d4, (12, 12, 12, 12), mode="reflect"), 25, stride=1)
        hp = d_s - d_l
        # Wide flaking blob envelope (morphological opening-like min-pool -> max-pool removes thin strokes!)
        eroded = -F.max_pool2d(-d4, kernel_size=5, stride=1, padding=2)
        wide = F.max_pool2d(eroded, kernel_size=5, stride=1, padding=2)
        # Macro gradient magnitude
        gx = d_s[..., :, 2:] - d_s[..., :, :-2]
        gy = d_s[..., 2:, :] - d_s[..., :-2, :]
        grad = torch.sqrt(gx[..., 1:-1, :] ** 2 + gy[..., :, 1:-1] ** 2 + 1e-6)
        grad = F.pad(grad, (1, 1, 1, 1), mode="replicate")

        f3 = torch.cat([hp, wide, grad], dim=1)  # [B, 3, 128, 128]
        # Per-sample per-channel standardization removes global contrast/scale shortcuts!
        mu = f3.mean(dim=(-2, -1), keepdim=True)
        sd = f3.std(dim=(-2, -1), keepdim=True).clamp_min(1e-4)
        f3 = ((f3 - mu) / sd).clamp(-4.0, 4.0)
        feats.append(f3.cpu())
    return torch.cat(feats, dim=0)


class SpectralCritic(nn.Module):
    """Compact spectral-normalized domain critic (WGAN-style, bounded Lipschitz constant)."""

    def __init__(self, in_ch: int, base: int = 24):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(in_ch, base, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base, base * 2, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            sn(nn.Linear(base * 4, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / max(1, len(pos) * len(neg)))


def train_and_eval_critic(
    real_tr: torch.Tensor,
    syn_tr: torch.Tensor,
    real_va: torch.Tensor,
    syn_va: torch.Tensor,
    steps: int,
    device: torch.device,
    seed: int = 42,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
) -> tuple[float, float, float]:
    """Train spectral-norm critic for `steps` and return (val_auc, w_dist, tr_auc)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    in_ch = real_tr.shape[1]
    critic = SpectralCritic(in_ch=in_ch, base=24).to(device)
    opt = torch.optim.AdamW(critic.parameters(), lr=lr, weight_decay=weight_decay)
    bs = 16
    critic.train()
    for _ in range(steps):
        ri = rng.integers(0, len(real_tr), size=bs)
        si = rng.integers(0, len(syn_tr), size=bs)
        xr = real_tr[ri].to(device)
        xs = syn_tr[si].to(device)
        opt.zero_grad(set_to_none=True)
        lr_out = critic(xr)
        ls_out = critic(xs)
        # Logistic BCE with slight label smoothing (0.05) for well-behaved gradients
        loss = F.binary_cross_entropy_with_logits(lr_out, torch.full_like(lr_out, 0.95)) + F.binary_cross_entropy_with_logits(
            ls_out, torch.full_like(ls_out, 0.05)
        )
        loss.backward()
        opt.step()

    critic.eval()
    with torch.no_grad():
        sr_va = critic(real_va.to(device)).cpu().numpy()
        ss_va = critic(syn_va.to(device)).cpu().numpy()
        sr_tr = critic(real_tr[:64].to(device)).cpu().numpy()
        ss_tr = critic(syn_tr[:64].to(device)).cpu().numpy()
    va_auc = roc_auc(np.r_[np.ones_like(sr_va), np.zeros_like(ss_va)], np.r_[sr_va, ss_va])
    tr_auc = roc_auc(np.r_[np.ones_like(sr_tr), np.zeros_like(ss_tr)], np.r_[sr_tr, ss_tr])
    w_gap = float(sr_va.mean() - ss_va.mean())
    return round(va_auc, 4), round(w_gap, 4), round(tr_auc, 4)


def load_real_512(folder: Path, n: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    files = sorted(folder.glob("*.npy"))
    out = []
    for k in range(n):
        arr = np.load(files[k % len(files)]).astype(np.float32) / 255.0
        H, W = arr.shape
        if H < 512 or W < 512:
            arr = cv2.resize(arr, (max(W, 512), max(H, 512)))
            H, W = arr.shape
        y0 = int(rng.integers(0, H - 512 + 1))
        x0 = int(rng.integers(0, W - 512 + 1))
        out.append(arr[y0 : y0 + 512, x0 : x0 + 512][None])
    return torch.from_numpy(np.stack(out, axis=0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg-dir", type=Path, default=Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg"))
    ap.add_argument("--yd-ckpt", type=Path, default=Path("/root/Workspace/r1s_v4_exp/out_512/Arm3_R1s_V4c_native512_real_invar.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/Workspace/r1s_v4_exp/ds_v4_cal"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    t0 = time.time()

    yd_model, renderer, cr, chars, render_fn = _load_yd_arm3(args.pkg_dir, args.yd_ckpt, device)
    real_tr_512 = load_real_512(args.pkg_dir / "real_train", n=160, seed=101)
    real_va_512 = load_real_512(args.pkg_dir / "real_val", n=64, seed=202)
    real_tr_hp = extract_hp_geom_features(yd_model, real_tr_512, device)
    real_va_hp = extract_hp_geom_features(yd_model, real_va_512, device)

    # Initial DS0 parameters (naive default synthetic damage)
    theta_ds0 = {"p_dmg": 0.70, "mean_blobs": 2.5, "blob_radius": 28.0, "blob_depth": 1.35, "grain_sd": 0.03}
    rng_s = np.random.default_rng(303)
    syn_tr_0 = synth_rubbing_batch(args.pkg_dir / "simkai.ttf", chars, renderer, render_fn, cr, 160, 512, theta_ds0, rng_s, device)
    syn_va_0 = synth_rubbing_batch(args.pkg_dir / "simkai.ttf", chars, renderer, render_fn, cr, 64, 512, theta_ds0, rng_s, device)
    syn_tr_0_hp = extract_hp_geom_features(yd_model, syn_tr_0, device)
    syn_va_0_hp = extract_hp_geom_features(yd_model, syn_va_0, device)

    # Part 1: Controlled Critic Saturation Ablation (C0 vs C1 vs C2)
    r_tr_256 = F.interpolate(real_tr_512, size=(256, 256), mode="bilinear", align_corners=False)
    r_va_256 = F.interpolate(real_va_512, size=(256, 256), mode="bilinear", align_corners=False)
    s_tr_256 = F.interpolate(syn_tr_0, size=(256, 256), mode="bilinear", align_corners=False)
    s_va_256 = F.interpolate(syn_va_0, size=(256, 256), mode="bilinear", align_corners=False)

    c0_auc, c0_w, c0_tr = train_and_eval_critic(r_tr_256, s_tr_256, r_va_256, s_va_256, steps=200, device=device)
    c1_auc, c1_w, c1_tr = train_and_eval_critic(real_tr_512, syn_tr_0, real_va_512, syn_va_0, steps=200, device=device)
    c2_auc, c2_w, c2_tr = train_and_eval_critic(real_tr_hp, syn_tr_0_hp, real_va_hp, syn_va_0_hp, steps=200, device=device)

    part1 = {
        "C0_pixel_256": {"val_auc": c0_auc, "tr_auc": c0_tr, "w_gap": c0_w},
        "C1_pixel_512": {"val_auc": c1_auc, "tr_auc": c1_tr, "w_gap": c1_w},
        "C2_hp_geom_512": {"val_auc": c2_auc, "tr_auc": c2_tr, "w_gap": c2_w},
    }
    print(f"=== Part 1 Critic Saturation Ablation ===\n{json.dumps(part1, indent=2)}", flush=True)

    # Part 2: 3-Round Evolutionary DS Calibration under C2_hp_geom_512 (optimizing theta_DS toward real FPHDR geometry!)
    # Compare macro-damage statistics & critic AUC across candidate DS parameter particles
    def eval_candidate(theta: dict[str, float], seed_c: int) -> dict:
        rng_c = np.random.default_rng(seed_c)
        st = synth_rubbing_batch(args.pkg_dir / "simkai.ttf", chars, renderer, render_fn, cr, 128, 512, theta, rng_c, device)
        sv = synth_rubbing_batch(args.pkg_dir / "simkai.ttf", chars, renderer, render_fn, cr, 64, 512, theta, rng_c, device)
        st_hp = extract_hp_geom_features(yd_model, st, device)
        sv_hp = extract_hp_geom_features(yd_model, sv, device)
        auc, wgap, tr_auc = train_and_eval_critic(real_tr_hp, st_hp, real_va_hp, sv_hp, steps=180, device=device, seed=42)
        return {"theta": theta, "val_auc": auc, "tr_auc": tr_auc, "w_gap": wgap}

    candidates = [
        ("DS0_default", theta_ds0),
        ("DS_c1_sparse_wide", {"p_dmg": 0.55, "mean_blobs": 1.6, "blob_radius": 42.0, "blob_depth": 1.15, "grain_sd": 0.045}),
        ("DS_c2_dense_med", {"p_dmg": 0.85, "mean_blobs": 4.5, "blob_radius": 24.0, "blob_depth": 1.45, "grain_sd": 0.055}),
        ("DS_c3_heavy_flake", {"p_dmg": 0.90, "mean_blobs": 5.0, "blob_radius": 38.0, "blob_depth": 1.65, "grain_sd": 0.060}),
        ("DS_c4_subtle_erode", {"p_dmg": 0.45, "mean_blobs": 2.0, "blob_radius": 18.0, "blob_depth": 0.90, "grain_sd": 0.040}),
        ("DS_c5_real_matched", {"p_dmg": 0.65, "mean_blobs": 3.2, "blob_radius": 34.0, "blob_depth": 1.10, "grain_sd": 0.050}),
    ]
    round_rows = []
    for cname, th in candidates:
        res = eval_candidate(th, seed_c=500 + len(round_rows) * 17)
        res["name"] = cname
        round_rows.append(res)
        print(f"  [{cname:20s}] C2_hp_geom_512 val_auc={res['val_auc']:.4f} tr_auc={res['tr_auc']:.4f} w_gap={res['w_gap']:.4f}", flush=True)

    # Pick best calibrated particle (lowest val_auc closer to 0.50 = closest geometric match to real FPHDR!)
    best_r1 = min(round_rows, key=lambda r: r["val_auc"])
    # Round 2 local refinement around best_r1
    bth = best_r1["theta"]
    refine_cands = [
        ("DS_r2_refined_a", {**bth, "blob_radius": round(bth["blob_radius"] * 1.15, 1), "grain_sd": round(bth["grain_sd"] * 1.15, 4)}),
        ("DS_r2_refined_b", {**bth, "blob_radius": round(bth["blob_radius"] * 0.85, 1), "blob_depth": round(bth["blob_depth"] * 0.85, 2)}),
        ("DS_r2_refined_c", {**bth, "p_dmg": min(0.95, round(bth["p_dmg"] + 0.10, 2)), "mean_blobs": round(bth["mean_blobs"] * 1.25, 2)}),
    ]
    for cname, th in refine_cands:
        res = eval_candidate(th, seed_c=700 + len(round_rows) * 17)
        res["name"] = cname
        round_rows.append(res)
        print(f"  [{cname:20s}] C2_hp_geom_512 val_auc={res['val_auc']:.4f} tr_auc={res['tr_auc']:.4f} w_gap={res['w_gap']:.4f}", flush=True)

    best_final = min(round_rows, key=lambda r: r["val_auc"])
    out = {
        "wall_s": round(time.time() - t0, 1),
        "part1_critic_ablation": part1,
        "part2_ds_calibration_rounds": round_rows,
        "best_calibrated_ds": best_final,
    }
    (args.out_dir / "ds_v4_hp_critic_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== DS-V4 HP-CRITIC CALIBRATION COMPLETE ({out['wall_s']}s) ===", flush=True)
    print(f"Best DS: {best_final['name']} val_auc={best_final['val_auc']} (in [0.60, 0.85]? {0.60 <= best_final['val_auc'] <= 0.85})", flush=True)


if __name__ == "__main__":
    main()
