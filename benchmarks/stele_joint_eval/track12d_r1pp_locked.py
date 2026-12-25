"""Track 1.2d Follow-up (`R1++ Locked`): Verify Converged Physical Constants Kill 512^2 Spot Drift.

Tests locking our newly converged R1++ physical constants on native 512^2 (vs R0 legacy frozen):
  tau=0.145, temp=0.072, psf=0.60, gamma=1.46, scale_w=[0.26, 0.26, 0.48],
  drop_u=-0.16, sigma_ink=0.44, alpha_ink=0.95, c_depth=-0.010, c_slope=-0.008, c_gap2=-0.015.
Also runs a 2nd arm with strong `l_inv = 1.2` + trainable `R1+` to directly isolate drift source!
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


def _init_r1pp_locked(r_mod: LearnableRubbingRenderer, freeze: bool) -> None:
    with torch.no_grad():
        # Inverse mappings to match converged R1++ values
        r_mod.d_tau.fill_(float(np.arctanh((0.145 - r_mod.tau0) / 0.12)))
        r_mod.d_log_temp.fill_(float(np.arctanh(np.log(0.072 / r_mod.temp0) / 0.6)))
        r_mod.d_log_psf.fill_(float(np.arctanh(np.log(0.60 / r_mod.psf0) / 0.5)))
        r_mod.d_log_gamma.fill_(float(np.arctanh(np.log(1.46 / r_mod.gamma0) / 0.45)))
        w = np.array([0.26, 0.26, 0.48], dtype=np.float32)
        r_mod.scale_logits.copy_(torch.from_numpy(np.log(w / w.mean())))
        r_mod.d_log_drop.fill_(float(np.arctanh(-0.16)))
        r_mod.d_log_sig_ink.fill_(float(np.arctanh(np.log(0.44 / 0.70) / 0.55)))
        r_mod.d_log_alpha_ink.fill_(float(np.arctanh(np.log(0.95) / 0.35)))
        r_mod.tau_c_depth.fill_(float(np.arctanh(-0.010 / 0.08)))
        r_mod.tau_c_slope.fill_(float(np.arctanh(-0.008 / 0.08)))
        r_mod.tau_c_gap2.fill_(float(np.arctanh(-0.015 / 0.15)))
    if freeze:
        for p in r_mod.parameters():
            p.requires_grad_(False)


def run_cfg(name, freeze_r, l_inv_w, pkg, base_renderer, cr, device, steps=900):
    size, bs = 512, 2
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    real_tr = load_real_crops(pkg / "real_train", crop_size=size, n_crops=256, seed=101)
    real_va_t, sd_val, sy1_val, sy2_val, pf_flat, pf_spot = build_val_pack(pkg, base_renderer, cr, size, device)
    yd, _, _, _, _ = _load_yd_arm3(pkg, Path("/root/Workspace/r1s_v4_exp/out_512_gauge/Arm3_R1s_V4c_native512_real_invar.pt"), device)
    r_mod = LearnableRubbingRenderer(base_renderer, cr, "R1_Plus_Parametric_Det").to(device)
    _init_r1pp_locked(r_mod, freeze=freeze_r)
    pg = [{"params": list(yd.parameters()), "lr": 1.2e-4, "weight_decay": 1e-4}]
    if not freeze_r:
        pg.append({"params": [p for p in r_mod.parameters() if p.requires_grad], "lr": 4e-3, "weight_decay": 0.0})
    opt = torch.optim.AdamW(pg)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    t0 = time.time()
    for step in range(1, steps + 1):
        yd.train()
        r_mod.train()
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
        y_rec, l_reg = r_mod.render(d_pr, eta_pr)
        l_robs = F.l1_loss(y_rec, y_real)
        d_p15 = torch.quantile(d_pr.flatten(1), 0.15, dim=1)
        l_gauge = d_p15.abs().mean() + 2.0 * F.relu(-d_pr).mean()
        g_r = eta_pr["g_raw"]
        l_edge = F.relu(0.05 - g_r).mean() + F.relu(g_r - 0.95).mean()
        l_inv = F.l1_loss(d_p1, d_p2)
        l_ri = F.l1_loss(d_prr, d_pr.detach())
        loss = 0.5 * ls1 + 0.5 * ls2 + l_inv_w * l_inv + 0.50 * l_robs + 0.50 * l_gauge + 0.15 * l_edge + 0.45 * l_ri + 0.02 * l_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(yd.parameters()) + [p for p in r_mod.parameters() if p.requires_grad], 2.0)
        opt.step()
        sched.step()
        if step in (450, steps):
            ev = eval_full(yd, r_mod, base_renderer, real_va_t, sd_val, sy1_val, sy2_val, pf_flat, pf_spot, device)
            print(f"  [{name}] step={step} ({time.time()-t0:.0f}s) | r_obs={ev['real_r_obs_l1']:.5f} corrYD={ev['real_corr_Y_D']:.4f} SNR={ev['stroke_to_stone_snr']:.2f} | d_l1={ev['synth_depth_l1']:.4f} ang={ev['synth_normal_deg']:.2f}d | inv={ev['multi_ink_invar_l1']:.4f} spot={ev['phantom_ink_spot_mean']:.4f}/{ev['phantom_ink_spot_p95']:.4f}", flush=True)
    return {"wall_s": round(time.time() - t0, 1), "freeze_r": freeze_r, "l_inv_w": l_inv_w, "final": ev}


def main() -> None:
    pkg = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg")
    device = torch.device("cuda:0")
    _, base_renderer, cr, _, _ = _load_yd_arm3(pkg, Path("/root/Workspace/r1s_v4_exp/out_512_gauge/Arm3_R1s_V4c_native512_real_invar.pt"), device)
    res = {
        "L0_Locked_R1pp_512_inv06": run_cfg("L0_Locked_R1pp_512_inv06", True, 0.60, pkg, base_renderer, cr, device),
        "L1_Locked_R1pp_512_inv15": run_cfg("L1_Locked_R1pp_512_inv15", True, 1.50, pkg, base_renderer, cr, device),
    }
    Path("/root/Workspace/r1s_v4_exp/track12d_r1pp_locked.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("=== LOCKED R1++ 512 CHECK DONE ===", flush=True)


if __name__ == "__main__":
    main()
