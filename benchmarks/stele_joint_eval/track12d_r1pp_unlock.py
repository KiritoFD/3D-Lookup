"""Track 1.2d Follow-up (`R1++`): Dedicated High-LR Physical-Parameter Optimization.

Basis (from `track12d_mlp_renderer.json`):
  - `R1` (7 params) and `R1+` (13 params) beat `R2` (MLP, +30% ink-spot leak) and `R3` (CNN, shortcut
    collapse `corrYD=0.9125`), cutting pure-2D ink-spot p95 leak by -52.2% / -47.4%!
  - HOWEVER, sharing `YD`'s tiny `lr = 1.2e-4` and strong `0.01` L2 prior starved 11 of the 13
    physical parameters (`|delta| < 0.001`), allowing only `psf (0.95->0.926)` and `sigma_ink (0.70->0.685)` to move.

Purpose:
  Give the deterministic physical renderer parameters their OWN optimizer group (`lr_phys = 8e-3`,
  `weight_decay = 0.0`, weak physical bound prior) across **2,000 steps** on `4090` to discover
  where the true physical parameters (`tau, temp, psf, gamma, scale_w, drop, sigma_ink, alpha_ink,
  c_depth, c_slope, c_gap2`) actually converge on real FPHDR rubbings — WITHOUT hurting any
  anti-shortcut gate (`phantom_ink_spot`, `multi_ink_invar`, `synth_depth_l1`, `real_corr_Y_D`).

Controlled 3-Arm Ablation (`256^2`, `2,000` steps) + 1 Native `512^2` Confirmation (`1,200` steps):
  - R0_Frozen_256
  - R1_Global7_lrPhys8e3_256
  - R1p_Det13_lrPhys8e3_256
  - R1pp_Det13_lrPhys8e3_512 (native resolution confirmation!)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path("/root/Workspace/r1s_v4_exp")))
from ds_v4_hp_critic_cal import _load_yd_arm3
from r1s_v4_physics_cal import (
    apply_smooth_photometric_ramp,
    depth_normal_loss,
    load_real_crops,
    make_synth_relief_batch,
    render_random_eta,
)
from track12d_mlp_renderer import LearnableRubbingRenderer, eval_full


def build_val_pack(pkg: Path, base_renderer, cr: dict, size: int, device: torch.device):
    real_va = load_real_crops(pkg / "real_val", crop_size=size, n_crops=32, seed=202)
    real_va_t = torch.from_numpy(np.stack([a if a.ndim == 3 else a[None] for a in real_va], axis=0))
    rng_v = np.random.default_rng(777)
    n_sv = 8 if size == 256 else 4
    sd_val = torch.from_numpy(make_synth_relief_batch(pkg / "simkai.ttf", n_sv, size, rng_v))
    with torch.no_grad():
        sy1_val, _ = render_random_eta(base_renderer, sd_val.to(device), cr, rng_v, add_ink_spots=False)
        sy2_val, _ = render_random_eta(base_renderer, sd_val.to(device), cr, rng_v, add_ink_spots=True)
        d0 = torch.zeros((4, 1, size, size), device=device)
        pf_rng = np.random.default_rng(888)
        pf_flat, eta_p = render_random_eta(base_renderer, d0, cr, pf_rng, add_ink_spots=False)
        yy, xx = torch.meshgrid(torch.arange(size, device=device), torch.arange(size, device=device), indexing="ij")
        stain = torch.zeros_like(d0)
        sc = size / 256.0
        for bi in range(4):
            for _ in range(5):
                cx = int(pf_rng.integers(int(32 * sc), int(224 * sc)))
                cy = int(pf_rng.integers(int(32 * sc), int(224 * sc)))
                rr = float(pf_rng.integers(int(12 * sc), int(28 * sc)))
                stain[bi, 0] += 0.35 * torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rr * rr))
        eta_p["stain"] = stain.clamp(0.0, 0.65)
        pf_spot = base_renderer(-d0, **eta_p)["I"]
    return real_va_t, sd_val, sy1_val.cpu(), sy2_val.cpu(), pf_flat.cpu(), pf_spot.cpu()


def run_arm(name, arm_kind, size, steps, bs, lr_phys, pkg, base_renderer, cr, device):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    real_tr_arrs = load_real_crops(pkg / "real_train", crop_size=size, n_crops=256, seed=101)
    real_va_t, sd_val, sy1_val, sy2_val, pf_flat, pf_spot = build_val_pack(pkg, base_renderer, cr, size, device)

    yd, _, _, _, _ = _load_yd_arm3(pkg, Path("/root/Workspace/r1s_v4_exp/out_512_gauge/Arm3_R1s_V4c_native512_real_invar.pt"), device)
    r_mod = LearnableRubbingRenderer(base_renderer, cr, arm_kind).to(device)
    r_params = [p for p in r_mod.parameters() if p.requires_grad]
    param_groups = [{"params": list(yd.parameters()), "lr": 1.2e-4, "weight_decay": 1e-4}]
    if r_params:
        param_groups.append({"params": r_params, "lr": lr_phys, "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    t0 = time.time()
    print(f"\n===== [{name}] kind={arm_kind} size={size} steps={steps} lr_phys={lr_phys} r_params={r_mod.n_trainable()} =====", flush=True)
    log_pts = {steps // 4, steps // 2, (3 * steps) // 4, steps}
    for step in range(1, steps + 1):
        yd.train()
        r_mod.train()
        d_gt = torch.from_numpy(make_synth_relief_batch(pkg / "simkai.ttf", bs, size, rng)).to(device)
        with torch.no_grad():
            y1, _ = render_random_eta(base_renderer, d_gt, cr, rng, add_ink_spots=False)
            y2, _ = render_random_eta(base_renderer, d_gt, cr, rng, add_ink_spots=True)
        rc = [real_tr_arrs[int(rng.integers(0, len(real_tr_arrs)))] for _ in range(bs)]
        y_real = torch.from_numpy(np.stack([a if a.ndim == 3 else a[None] for a in rc], axis=0)).to(device)
        y_real_ramp = apply_smooth_photometric_ramp(y_real, rng)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o1 = yd(y1)
            o2 = yd(y2)
            o_r = yd(y_real)
            o_rr = yd(y_real_ramp)
        d_p1, d_p2, d_pr, d_prr = o1["D"].float(), o2["D"].float(), o_r["D"].float(), o_rr["D"].float()
        eta_pr = o_r["eta"]

        l_sup1, _, _ = depth_normal_loss(d_p1, d_gt)
        l_sup2, _, _ = depth_normal_loss(d_p2, d_gt)
        l_inv = F.l1_loss(d_p1, d_p2)
        y_rec_r, l_r_reg = r_mod.render(d_pr, eta_pr)
        l_robs = F.l1_loss(y_rec_r, y_real)
        d_p15 = torch.quantile(d_pr.flatten(1), 0.15, dim=1)
        l_gauge = d_p15.abs().mean() + 2.0 * F.relu(-d_pr).mean()
        g_r = eta_pr["g_raw"]
        l_edge = F.relu(0.05 - g_r).mean() + F.relu(g_r - 0.95).mean()
        l_real_inv = F.l1_loss(d_prr, d_pr.detach())

        # Weak 0.02x multiplier on renderer param L2 so physics params can freely find true optimum!
        loss = 0.5 * l_sup1 + 0.5 * l_sup2 + 0.60 * l_inv + 0.50 * l_robs + 0.50 * l_gauge + 0.15 * l_edge + 0.45 * l_real_inv + 0.02 * l_r_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(yd.parameters()) + r_params, 2.0)
        opt.step()
        sched.step()

        if step in log_pts:
            ev = eval_full(yd, r_mod, base_renderer, real_va_t, sd_val, sy1_val, sy2_val, pf_flat, pf_spot, device)
            print(
                f"  [{name}] step={step:04d}/{steps} ({time.time()-t0:.0f}s) | r_obs={ev['real_r_obs_l1']:.5f} "
                f"corrYD={ev['real_corr_Y_D']:.4f} SNR={ev['stroke_to_stone_snr']:.2f} | "
                f"d_l1={ev['synth_depth_l1']:.4f} ang={ev['synth_normal_deg']:.2f}d | "
                f"inv={ev['multi_ink_invar_l1']:.4f} spot={ev['phantom_ink_spot_mean']:.4f}/{ev['phantom_ink_spot_p95']:.4f} | "
                f"phys={ev['learned_phys']}",
                flush=True,
            )
    return {"renderer_params": r_mod.n_trainable(), "wall_s": round(time.time() - t0, 1), "size": size, "final": ev}


def main() -> None:
    pkg = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg")
    out_dir = Path("/root/Workspace/r1s_v4_exp/track12d_r1pp")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    t_all = time.time()
    _, base_renderer, cr, _, _ = _load_yd_arm3(pkg, Path("/root/Workspace/r1s_v4_exp/out_512_gauge/Arm3_R1s_V4c_native512_real_invar.pt"), device)

    results = {}
    for name, kind, sz, st, bs, lrp in [
        ("R0_Frozen_256", "R0_Analytic_R1s_V4", 256, 1600, 4, 0.0),
        ("R1_Global7_lrPhys8e3_256", "R1_Global_Scalars", 256, 1600, 4, 8e-3),
        ("R1p_Det13_lrPhys8e3_256", "R1_Plus_Parametric_Det", 256, 1600, 4, 8e-3),
        ("R1pp_Det13_lrPhys8e3_512", "R1_Plus_Parametric_Det", 512, 900, 2, 8e-3),
    ]:
        results[name] = run_arm(name, kind, sz, st, bs, lrp, pkg, base_renderer, cr, device)
        (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n=== TRACK 1.2d R1++ COMPLETE ({time.time()-t_all:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
