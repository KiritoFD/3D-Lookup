"""Track 1.2d Part 3: Orthogonal Factor Isolation of R1++ Deterministic Physical Parameters (4090).

Scientific Question (directly answering our upgraded primary track R1+):
  `L0_Locked_R1pp_512_inv06` slashed real_r_obs_l1 by -46.8% (0.077 -> 0.041), dropped
  real_corr(Y, D) to 0.7097, and boosted real SNR to 33.49.
  Which physical factor ACTUALLY drove those gains?
    - A0_Legacy_Frozen       : V7.1 legacy constants (0 changed)
    - A1_Only_Blur_Sharp     : ONLY `psf=0.60, sigma_ink=0.44` (imaging/ink sharpness)
    - A2_Only_WetPaper_Bridge: ONLY `scale_w=[0.26,0.26,0.48], drop_u=-0.16` (wide bridging)
    - A3_Only_Tone_Contact   : ONLY `tau=0.145, temp=0.072, gamma=1.46, alpha_ink=0.95`
    - A4_Only_LocalDepth_Tau : ONLY `c_depth=-0.010, c_slope=-0.008, c_gap2=-0.015`
    - A5_All_R1pp_Locked     : All 4 groups together
  Evaluated on native 256^2 (600 steps each, identical seed=42, ~12 min total on RTX 4090).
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
from r1s_v4_physics_cal import apply_smooth_photometric_ramp, depth_normal_loss, load_real_crops, make_synth_relief_batch, render_random_eta
from track12d_mlp_renderer import LearnableRubbingRenderer, eval_full
from track12d_r1pp_unlock import build_val_pack


def _set_locked_groups(r_mod: LearnableRubbingRenderer, active: set[str]) -> None:
    with torch.no_grad():
        if "blur" in active:
            r_mod.d_log_psf.fill_(float(np.arctanh(np.log(0.60 / r_mod.psf0) / 0.5)))
            r_mod.d_log_sig_ink.fill_(float(np.arctanh(np.log(0.44 / 0.70) / 0.55)))
        if "bridge" in active:
            w = np.array([0.26, 0.26, 0.48], dtype=np.float32)
            r_mod.scale_logits.copy_(torch.from_numpy(np.log(w / w.mean())))
            r_mod.d_log_drop.fill_(float(np.arctanh(-0.16)))
        if "tone" in active:
            r_mod.d_tau.fill_(float(np.arctanh((0.145 - r_mod.tau0) / 0.12)))
            r_mod.d_log_temp.fill_(float(np.arctanh(np.log(0.072 / r_mod.temp0) / 0.6)))
            r_mod.d_log_gamma.fill_(float(np.arctanh(np.log(1.46 / r_mod.gamma0) / 0.45)))
            r_mod.d_log_alpha_ink.fill_(float(np.arctanh(np.log(0.95) / 0.35)))
        if "local" in active:
            r_mod.tau_c_depth.fill_(float(np.arctanh(-0.010 / 0.08)))
            r_mod.tau_c_slope.fill_(float(np.arctanh(-0.008 / 0.08)))
            r_mod.tau_c_gap2.fill_(float(np.arctanh(-0.015 / 0.15)))
    for p in r_mod.parameters():
        p.requires_grad_(False)


def main() -> None:
    pkg = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg")
    device = torch.device("cuda:0")
    size, bs, steps = 256, 4, 800
    t_all = time.time()

    _, base_renderer, cr, _, _ = _load_yd_arm3(pkg, Path("/root/Workspace/r1s_v4_exp/out_512_gauge/Arm3_R1s_V4c_native512_real_invar.pt"), device)
    real_tr = load_real_crops(pkg / "real_train", crop_size=size, n_crops=256, seed=101)
    real_va_t, sd_val, sy1_val, sy2_val, pf_flat, pf_spot = build_val_pack(pkg, base_renderer, cr, size, device)

    arms = [
        ("A0_Legacy_Frozen", set()),
        ("A1_Only_Blur_Sharp", {"blur"}),
        ("A2_Only_WetPaper_Bridge", {"bridge"}),
        ("A3_Only_Tone_Contact", {"tone"}),
        ("A4_Only_LocalDepth_Tau", {"local"}),
        ("A5_All_R1pp_Locked", {"blur", "bridge", "tone", "local"}),
    ]

    results = {}
    for name, active in arms:
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        yd, _, _, _, _ = _load_yd_arm3(pkg, Path("/root/Workspace/r1s_v4_exp/out_512_gauge/Arm3_R1s_V4c_native512_real_invar.pt"), device)
        r_mod = LearnableRubbingRenderer(base_renderer, cr, "R1_Plus_Parametric_Det").to(device)
        _set_locked_groups(r_mod, active)
        opt = torch.optim.AdamW(yd.parameters(), lr=1.2e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
        t0 = time.time()
        for step in range(1, steps + 1):
            yd.train()
            r_mod.eval()
            d_gt = torch.from_numpy(make_synth_relief_batch(pkg / "simkai.ttf", bs, size, rng)).to(device)
            with torch.no_grad():
                y1, _ = render_random_eta(base_renderer, d_gt, cr, rng, add_ink_spots=False)
                y2, _ = render_random_eta(base_renderer, d_gt, cr, rng, add_ink_spots=True)
            rc = [real_tr[int(rng.integers(0, len(real_tr)))] for _ in range(bs)]
            y_real = torch.from_numpy(np.stack([a if a.ndim == 3 else a[None] for a in rc], axis=0)).to(device)
            y_rr = apply_smooth_photometric_ramp(y_real, rng)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o1, o2, o_r, o_rr = yd(y1), yd(y2), yd(y_real), yd(y_rr)
            d_p1, d_p2, d_pr, d_prr = o1["D"].float(), o2["D"].float(), o_r["D"].float(), o_rr["D"].float()
            eta_pr = o_r["eta"]
            ls1, _, _ = depth_normal_loss(d_p1, d_gt)
            ls2, _, _ = depth_normal_loss(d_p2, d_gt)
            y_rec, _ = r_mod.render(d_pr, eta_pr)
            l_robs = F.l1_loss(y_rec, y_real)
            d_p15 = torch.quantile(d_pr.flatten(1), 0.15, dim=1)
            l_gauge = d_p15.abs().mean() + 2.0 * F.relu(-d_pr).mean()
            g_r = eta_pr["g_raw"]
            l_edge = F.relu(0.05 - g_r).mean() + F.relu(g_r - 0.95).mean()
            l_inv = F.l1_loss(d_p1, d_p2)
            l_ri = F.l1_loss(d_prr, d_pr.detach())
            loss = 0.5 * ls1 + 0.5 * ls2 + 0.60 * l_inv + 0.50 * l_robs + 0.50 * l_gauge + 0.15 * l_edge + 0.45 * l_ri
            loss.backward()
            torch.nn.utils.clip_grad_norm_(yd.parameters(), 2.0)
            opt.step()
            sched.step()
        ev = eval_full(yd, r_mod, base_renderer, real_va_t, sd_val, sy1_val, sy2_val, pf_flat, pf_spot, device)
        results[name] = {"active": sorted(active), "wall_s": round(time.time() - t0, 1), "final": ev}
        print(
            f"  [{name:24s}] ({time.time()-t0:4.0f}s) | r_obs={ev['real_r_obs_l1']:.5f} "
            f"corrYD={ev['real_corr_Y_D']:.4f} SNR={ev['stroke_to_stone_snr']:.2f} | "
            f"d_l1={ev['synth_depth_l1']:.4f} ang={ev['synth_normal_deg']:.2f}d | "
            f"inv={ev['multi_ink_invar_l1']:.4f} spot={ev['phantom_ink_spot_mean']:.4f}/{ev['phantom_ink_spot_p95']:.4f}",
            flush=True,
        )
        Path("/root/Workspace/r1s_v4_exp/track12d_factor_ablation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n=== R1++ FACTOR ABLATION COMPLETE ({time.time()-t_all:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
