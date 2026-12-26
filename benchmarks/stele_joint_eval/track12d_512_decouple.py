"""Track 1.2d Native 512^2 Orthogonal Decoupling Test (User-Elevated Primary Track).

Hypothesis (from 256^2 factor ablation, track12d-parametric-renderer.md §3.1):
  - `wet-paper bridging` (`scale_w=[0.26,0.26,0.48], drop_u=-0.16`) is the #1 decoupler
    (corrYD -0.028, ink-spot p95 -42.0%).
  - `local_depth_tau` (`c_d=-0.010, c_s=-0.008, c_g=-0.015`) is the #2 decoupler
    (corrYD -0.015, zero ink-spot penalty).
  - Over-sharpening `psf=0.60, sigma_ink=0.44` drove nearly 100% of the r_obs drop (-46.5%)
    but raised corrYD on 256^2.

Clean 4-arm matrix at native 512^2 (identical init, 900 steps, l_inv=0.60, frozen physics):
  P0_Legacy_Frozen           : baseline R1s-V4 constants
  P1_Bridge_Only             : wet-paper bridging only
  P2_Bridge_LocalTau         : wet-paper bridging + local_depth_tau (zero blur shift)
  P3_Bridge_LocalTau_ModBlur : P2 + moderate psf=0.75, sigma_ink=0.55 (compromise sharpness)

Evaluates on real_val (r_obs, corrYD, SNR), synth val (d_l1, normal_deg, inv), and
phantom_ink_spot (mean / p95), plus saves the winner checkpoint!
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
from track12d_r1pp_unlock import build_val_pack


def _apply_cfg(r_mod: LearnableRubbingRenderer, bridge: bool, local_tau: bool, mod_blur: bool) -> None:
    with torch.no_grad():
        if bridge:
            w = np.array([0.26, 0.26, 0.48], dtype=np.float32)
            r_mod.scale_logits.copy_(torch.from_numpy(np.log(w / w.mean())))
            r_mod.d_log_drop.fill_(float(np.arctanh(-0.16)))
        if local_tau:
            r_mod.tau_c_depth.fill_(float(np.arctanh(-0.010 / 0.08)))
            r_mod.tau_c_slope.fill_(float(np.arctanh(-0.008 / 0.08)))
            r_mod.tau_c_gap2.fill_(float(np.arctanh(-0.015 / 0.15)))
        if mod_blur:
            r_mod.d_log_psf.fill_(float(np.arctanh(np.log(0.75 / r_mod.psf0) / 0.5)))
            r_mod.d_log_sig_ink.fill_(float(np.arctanh(np.log(0.55 / 0.70) / 0.55)))
    for p in r_mod.parameters():
        p.requires_grad_(False)


def run_arm(name, bridge, local_tau, mod_blur, pkg, base_renderer, cr, device, steps=900, save_dir: Path | None = None):
    size, bs = 512, 2
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    real_tr = load_real_crops(pkg / "real_train", crop_size=size, n_crops=256, seed=101)
    real_va_t, sd_val, sy1_val, sy2_val, pf_flat, pf_spot = build_val_pack(pkg, base_renderer, cr, size, device)
    yd, _, _, _, _ = _load_yd_arm3(
        pkg, Path("/root/Workspace/r1s_v4_exp/out_512_gauge/Arm3_R1s_V4c_native512_real_invar.pt"), device
    )
    r_mod = LearnableRubbingRenderer(base_renderer, cr, "R1_Plus_Parametric_Det").to(device)
    _apply_cfg(r_mod, bridge=bridge, local_tau=local_tau, mod_blur=mod_blur)

    opt = torch.optim.AdamW([{"params": list(yd.parameters()), "lr": 1.2e-4, "weight_decay": 1e-4}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    t0 = time.time()
    hist = []
    ev = None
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
        y_rec, l_reg = r_mod.render(d_pr, eta_pr)
        l_robs = F.l1_loss(y_rec, y_real)
        d_p15 = torch.quantile(d_pr.flatten(1), 0.15, dim=1)
        l_gauge = d_p15.abs().mean() + 2.0 * F.relu(-d_pr).mean()
        g_r = eta_pr["g_raw"]
        l_edge = F.relu(0.05 - g_r).mean() + F.relu(g_r - 0.95).mean()
        l_inv = F.l1_loss(d_p1, d_p2)
        l_ri = F.l1_loss(d_prr, d_pr.detach())
        loss = (
            0.5 * ls1 + 0.5 * ls2 + 0.60 * l_inv
            + 0.50 * l_robs + 0.50 * l_gauge + 0.15 * l_edge
            + 0.45 * l_ri + 0.02 * l_reg
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(yd.parameters()), 2.0)
        opt.step()
        sched.step()
        if step in (450, steps):
            ev = eval_full(yd, r_mod, base_renderer, real_va_t, sd_val, sy1_val, sy2_val, pf_flat, pf_spot, device)
            hist.append({"step": step, **ev})
            print(
                f"  [{name}] step={step} ({time.time()-t0:.0f}s) | "
                f"r_obs={ev['real_r_obs_l1']:.5f} corrYD={ev['real_corr_Y_D']:.4f} SNR={ev['stroke_to_stone_snr']:.2f} | "
                f"d_l1={ev['synth_depth_l1']:.4f} ang={ev['synth_normal_deg']:.2f}d | "
                f"inv={ev['multi_ink_invar_l1']:.4f} spot={ev['phantom_ink_spot_mean']:.4f}/{ev['phantom_ink_spot_p95']:.4f}",
                flush=True,
            )
    if save_dir is not None and name in ("P2_Bridge_LocalTau", "P3_Bridge_LocalTau_ModBlur"):
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model": yd.state_dict(), "arm": name, "metrics": ev}, save_dir / f"{name}.pt")
    return {
        "flags": {"bridge": bridge, "local_tau": local_tau, "mod_blur": mod_blur},
        "wall_s": round(time.time() - t0, 1),
        "history": hist,
        "final": ev,
    }


def main() -> None:
    pkg = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg")
    save_dir = Path("/root/Workspace/r1s_v4_exp/out_512_decouple")
    device = torch.device("cuda:0")
    _, base_renderer, cr, _, _ = _load_yd_arm3(
        pkg, Path("/root/Workspace/r1s_v4_exp/out_512_gauge/Arm3_R1s_V4c_native512_real_invar.pt"), device
    )
    arms = [
        ("P0_Legacy_Frozen", False, False, False),
        ("P1_Bridge_Only", True, False, False),
        ("P2_Bridge_LocalTau", True, True, False),
        ("P3_Bridge_LocalTau_ModBlur", True, True, True),
    ]
    res = {}
    for name, b, lt, mb in arms:
        res[name] = run_arm(name, b, lt, mb, pkg, base_renderer, cr, device, steps=900, save_dir=save_dir)
    out_json = Path("/root/Workspace/r1s_v4_exp/track12d_512_decouple.json")
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"=== TRACK 1.2d 512 DECOUPLE DONE -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
