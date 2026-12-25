"""Track 1.2d: Learnable Residual Local-Geometry Rubbing Renderer (Physics + Constrained MLP).

Scientific Motivation (from user insight, 2026-12-26):
  - Current `rubbing_torch.py` `Renderer` (`R1s`) has **ZERO** trainable parameters:
      gap = mean_{r in 3 scales}(max(0, separable_close(H, r) - H))
      contact = sigmoid((tau - gap) / temp)       # tau=0.17, temp=0.055 LOCKED!
      I = gauss(black + (paper - black) * exp(-gauss(ink * contact, 0.7)), psf) ** gamma
  - Single-point `contact(gap)` cannot see local absolute depth `D`, wall slope `||grad D||`,
    local curvature `laplacian(D)`, or multi-scale gap asymmetry (narrow groove ink-roll vs
    shallow basin paper-sag vs steep flaking wall ink-break).
  - YET unconstrained neural renderers absorb ink variation & inversion errors (shortcut collapse:
    in `R1s-V4 Arm1`, simply freeing a 4x4 field inflated pure-2D ink-spot p95 leak 9.3x!).

Controlled 4-Arm Causal Ablation on RTX 4090 (all starting from `V7.1 P5 best_ood.pt`
with identical `BoundedEtaHeadV4`, gauge anchor `D_p15->0`, multi-ink + real ramp invariance!):
  - R0_Analytic_R1s_V4         : 0 trainable renderer params (current `Arm3_gauge` baseline)
  - R1_Global_Physical_Scalars : ~7 trainable global physical scalars (`tau, temp, psf, gamma`,
                                 softmax weights over the 3 R1s scales) — isolates constant
                                 calibration error vs missing local nonlinear geometry!
  - R2_Residual_LocalDepth_MLP : R1 + zero-init, L2-regularized, monotonicity-friendly micro-MLP
                                 `delta_psi(D, gap_s0, gap_s1, gap_s2, ||grad D||, lap(D))`
                                 (`~600` params) added inside contact logit!
  - R3_Unconstrained_CNN_Ctrl  : Negative control! Unconstrained 3-layer residual CNN renderer
                                 mapping `[D, gap_3s, ||grad D||]` directly into image residual
                                 `I = clamp(I_base + cnn(...), 0, 1)` (`~19K` params) — measures
                                 the exact shortcut-collapse boundary!

Hard Anti-Shortcut Acceptance Gates (all required to keep R1/R2 over R0):
  1. Lower `real_r_obs_l1` on held-out real FPHDR val pages;
  2. NO degradation on `phantom_ink_spot` mean/p95 leak;
  3. NO degradation on `multi_ink_invariance_l1` or `synth_depth_l1`/`synth_normal_deg`;
  4. `real_corr(Y, D)` stays decoupled (`<= 0.82`) and `stroke_to_stone_snr` holds/improves!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path("/root/Workspace/r1s_v4_exp")))
from ds_v4_hp_critic_cal import _load_yd_arm3, load_real_512
from r1s_v4_physics_cal import (
    BoundedEtaHeadV4,
    CJK_CHARS,
    apply_smooth_photometric_ramp,
    depth_normal_loss,
    load_real_crops,
    make_synth_relief_batch,
    render_random_eta,
)


def _local_geom_features(d_inward: torch.Tensor, gaps_3: list[torch.Tensor]) -> torch.Tensor:
    """Build 6-channel local geometric contact features [B, 6, H, W] from inward depth D."""
    d = d_inward.float()
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=d.device).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2).contiguous()
    dp = F.pad(d, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(dp, kx)
    gy = F.conv2d(dp, ky)
    slope = torch.sqrt(gx * gx + gy * gy + 1e-6)
    klap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=d.device).view(1, 1, 3, 3)
    lap = F.conv2d(dp, klap)
    return torch.cat([d.clamp(-0.5, 3.0), gaps_3[0], gaps_3[1], gaps_3[2], slope, lap], dim=1)


def _multi_scale_gaps(renderer, h: torch.Tensor, size: int) -> list[torch.Tensor]:
    from stele_train.common import radii
    from stele_train.rubbing_torch import separable_close

    refs = []
    for r in radii(size):
        diff = separable_close(h.float(), r, renderer.drop, renderer.eps) - h.float()
        refs.append(diff.clamp_min(0.0))
    return refs


class LearnableRubbingRenderer(nn.Module):
    """Unified wrapper supporting R0 (frozen), R1 (global scalars), R2 (micro-MLP), R3 (CNN ctrl)."""

    def __init__(self, base_renderer: nn.Module, cr: dict, arm: str):
        super().__init__()
        self.base = base_renderer
        self.arm = arm
        # Keep base analytic buffers
        self.tau0 = float(cr["tau"])
        self.temp0 = float(cr["temp"])
        self.psf0 = float(cr["psf"])
        self.gamma0 = float(cr["gamma"])

        if arm in ("R1_Global_Scalars", "R1_Plus_Parametric_Det", "R2_Residual_LocalDepth_MLP"):
            # ~7 global learnable physical scalars
            self.d_tau = nn.Parameter(torch.zeros(1))
            self.d_log_temp = nn.Parameter(torch.zeros(1))
            self.d_log_psf = nn.Parameter(torch.zeros(1))
            self.d_log_gamma = nn.Parameter(torch.zeros(1))
            self.scale_logits = nn.Parameter(torch.zeros(3))

        if arm == "R1_Plus_Parametric_Det":
            # Strictly interpretable parametric deterministic physics extensions (+6 params, total 13!)
            self.d_log_drop = nn.Parameter(torch.zeros(1))      # wet-paper stiffness / bridging drop-off
            self.d_log_sig_ink = nn.Parameter(torch.zeros(1))   # ink-roll lateral spread sigma_ink
            self.d_log_alpha_ink = nn.Parameter(torch.zeros(1)) # Beer-Lambert absorption curve exponent
            self.tau_c_depth = nn.Parameter(torch.zeros(1))     # linear local-depth contact shift: c_d * D
            self.tau_c_slope = nn.Parameter(torch.zeros(1))     # linear wall-slope contact shift: c_s * ||grad D||
            self.tau_c_gap2 = nn.Parameter(torch.zeros(1))      # quadratic gap sag correction: c_g * gap^2

        if arm == "R2_Residual_LocalDepth_MLP":
            # Tiny 1x1 conv MLP (~600 params), zero-initialized output layer -> starts EXACTLY at R1!
            self.mlp = nn.Sequential(
                nn.Conv2d(6, 24, kernel_size=1),
                nn.SiLU(),
                nn.Conv2d(24, 16, kernel_size=1),
                nn.SiLU(),
                nn.Conv2d(16, 1, kernel_size=1),
            )
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
            # Soft negative monotonicity bonus on mean gap (enforces d(contact)/d(gap) <= 0 bias)
            self.mono_k = nn.Parameter(torch.tensor(0.0))

        if arm == "R3_Unconstrained_CNN_Ctrl":
            # Deliberately unconstrained 3x3 residual CNN (~19K params) -> negative control!
            self.cnn = nn.Sequential(
                nn.Conv2d(6, 32, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 32, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 1, kernel_size=3, padding=1),
            )
            nn.init.zeros_(self.cnn[-1].weight)
            nn.init.zeros_(self.cnn[-1].bias)

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def render(self, d_inward: torch.Tensor, eta: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (I_pred [B,1,H,W], reg_loss scalar)."""
        from stele_train.rubbing_torch import gauss

        d = d_inward.float()
        h = -d
        size = h.shape[-1]
        reg = d.new_tensor(0.0)

        with torch.autocast(device_type=d.device.type, enabled=False):
            if self.arm == "R0_Analytic_R1s_V4":
                out = self.base(
                    h,
                    ink=eta["ink"].float(),
                    paper=eta["paper"].float(),
                    black=eta["black"].float(),
                    tau=eta["tau"].float(),
                    temp=eta["temp"].float(),
                    psf=eta["psf"].float(),
                    gamma=eta["gamma"].float(),
                    stain=eta["stain"].float(),
                )
                return out["I"], reg

            gaps_3 = _multi_scale_gaps(self.base, h, size)
            if self.arm in ("R1_Global_Scalars", "R1_Plus_Parametric_Det", "R2_Residual_LocalDepth_MLP"):
                sw = F.softmax(self.scale_logits, dim=0)
                if self.arm == "R1_Plus_Parametric_Det":
                    from stele_train.common import radii
                    from stele_train.rubbing_torch import separable_close
                    drop_eff = (self.base.drop * torch.exp(0.6 * torch.tanh(self.d_log_drop))).clamp(0.25, 2.0)
                    # Differentiable drop weighting around base drop using exact R1s approximation
                    # (separable_close uses float drop inside softmax kernel; interpolate 0.5/1.0/1.5 via log-linear blend)
                    g_refs = []
                    for r in radii(size):
                        c_lo = (separable_close(h.float(), r, 0.45, self.base.eps) - h.float()).clamp_min(0.0)
                        c_md = (separable_close(h.float(), r, 0.75, self.base.eps) - h.float()).clamp_min(0.0)
                        c_hi = (separable_close(h.float(), r, 1.25, self.base.eps) - h.float()).clamp_min(0.0)
                        u = torch.tanh(self.d_log_drop)
                        g_refs.append(torch.where(u >= 0, (1.0 - u) * c_md + u * c_hi, (1.0 + u) * c_md - u * c_lo))
                    gap = sw[0] * g_refs[0] + sw[1] * g_refs[1] + sw[2] * g_refs[2]
                else:
                    gap = sw[0] * gaps_3[0] + sw[1] * gaps_3[1] + sw[2] * gaps_3[2]

                tau = (self.tau0 + 0.12 * torch.tanh(self.d_tau)).clamp(0.04, 0.40)
                temp = (self.temp0 * torch.exp(0.6 * torch.tanh(self.d_log_temp))).clamp(0.015, 0.20)
                psf = (self.psf0 * torch.exp(0.5 * torch.tanh(self.d_log_psf))).clamp(0.35, 1.80)
                gamma = (self.gamma0 * torch.exp(0.45 * torch.tanh(self.d_log_gamma))).clamp(0.75, 2.50)

                if self.arm == "R1_Plus_Parametric_Det":
                    feats = _local_geom_features(d, gaps_3)
                    c_d = 0.08 * torch.tanh(self.tau_c_depth)
                    c_s = 0.08 * torch.tanh(self.tau_c_slope)
                    c_g = 0.15 * torch.tanh(self.tau_c_gap2)
                    tau_eff = (tau + c_d * d.clamp(0.0, 2.5) + c_s * feats[:, 4:5] - c_g * gap.pow(2)).clamp(0.02, 0.55)
                    logit = (tau_eff - gap) / temp
                    reg = reg + 0.01 * (
                        self.d_tau.pow(2) + self.d_log_temp.pow(2) + self.d_log_psf.pow(2) + self.d_log_gamma.pow(2)
                        + self.d_log_drop.pow(2) + self.d_log_sig_ink.pow(2) + self.d_log_alpha_ink.pow(2)
                        + self.tau_c_depth.pow(2) + self.tau_c_slope.pow(2) + self.tau_c_gap2.pow(2)
                    ).sum()
                else:
                    logit = (tau - gap) / temp
                    reg = reg + 0.01 * (self.d_tau.pow(2) + self.d_log_temp.pow(2) + self.d_log_psf.pow(2) + self.d_log_gamma.pow(2)).sum()

                if self.arm == "R2_Residual_LocalDepth_MLP":
                    feats = _local_geom_features(d, gaps_3)
                    # Bounded smooth contact-logit residual (prevents runaway absorption)
                    delta = 2.0 * torch.tanh(self.mlp(feats) * 0.5)
                    logit = logit + delta
                    reg = reg + 0.02 * delta.pow(2).mean()
                    # Monotonicity hinge penalty ONLY during training (not under torch.no_grad eval!)
                    if self.training and torch.is_grad_enabled():
                        g_var = gap.detach().clone().requires_grad_(True)
                        f_var = torch.cat([d.detach().clamp(-0.5, 3.0), g_var, g_var, g_var, feats[:, 4:6].detach()], dim=1)
                        d_delta = 2.0 * torch.tanh(self.mlp(f_var) * 0.5)
                        grad_g = torch.autograd.grad(d_delta.sum(), g_var, create_graph=True)[0]
                        reg = reg + 0.10 * F.relu(grad_g - 1.0 / temp).pow(2).mean()
            else:
                # R3_Unconstrained_CNN_Ctrl
                gap = (gaps_3[0] + gaps_3[1] + gaps_3[2]) / 3.0
                tau, temp, psf, gamma = self.tau0, self.temp0, self.psf0, self.gamma0
                logit = (tau - gap) / temp

            contact = torch.sigmoid(logit)
            if self.arm == "R1_Plus_Parametric_Det":
                sig_ink = (0.70 * torch.exp(0.55 * torch.tanh(self.d_log_sig_ink))).clamp(0.30, 1.50)
                alpha_ink = torch.exp(0.35 * torch.tanh(self.d_log_alpha_ink)).clamp(0.60, 1.60)
                mass = gauss((eta["ink"].float() * contact).clamp_min(1e-6).pow(alpha_ink), sig_ink, 2)
            else:
                mass = gauss(eta["ink"].float() * contact, 0.7, 1)
            I = eta["black"].float() + (eta["paper"].float() - eta["black"].float()) * torch.exp(-mass) + eta["stain"].float()
            I = gauss(I, psf).clamp(1e-6, 1.0) ** gamma

            if self.arm == "R3_Unconstrained_CNN_Ctrl":
                feats = _local_geom_features(d, gaps_3)
                I = (I + self.cnn(feats)).clamp(1e-6, 1.0)
            return I, reg

    def learned_summary(self) -> dict:
        if self.arm == "R0_Analytic_R1s_V4":
            return {"tau": self.tau0, "temp": self.temp0, "psf": self.psf0, "gamma": self.gamma0}
        if self.arm == "R3_Unconstrained_CNN_Ctrl":
            return {"note": "unconstrained_cnn"}
        with torch.no_grad():
            sw = F.softmax(self.scale_logits, dim=0).cpu().tolist()
            d_out = {
                "tau": round(float((self.tau0 + 0.12 * torch.tanh(self.d_tau)).item()), 4),
                "temp": round(float((self.temp0 * torch.exp(0.6 * torch.tanh(self.d_log_temp))).item()), 4),
                "psf": round(float((self.psf0 * torch.exp(0.5 * torch.tanh(self.d_log_psf))).item()), 4),
                "gamma": round(float((self.gamma0 * torch.exp(0.45 * torch.tanh(self.d_log_gamma))).item()), 4),
                "scale_w": [round(x, 3) for x in sw],
            }
            if self.arm == "R1_Plus_Parametric_Det":
                d_out.update({
                    "drop_u": round(float(torch.tanh(self.d_log_drop).item()), 4),
                    "sigma_ink": round(float((0.70 * torch.exp(0.55 * torch.tanh(self.d_log_sig_ink))).item()), 4),
                    "alpha_ink": round(float(torch.exp(0.35 * torch.tanh(self.d_log_alpha_ink)).item()), 4),
                    "c_depth": round(float((0.08 * torch.tanh(self.tau_c_depth)).item()), 4),
                    "c_slope": round(float((0.08 * torch.tanh(self.tau_c_slope)).item()), 4),
                    "c_gap2": round(float((0.15 * torch.tanh(self.tau_c_gap2)).item()), 4),
                })
            return d_out


def eval_full(yd, r_mod, base_renderer, real_va, sd_val, sy1_val, sy2_val, pf_flat, pf_spot, device):
    yd.eval()
    r_mod.eval()
    robs, corrs, edges, ds_r = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(real_va), 4):
            yb = real_va[i : i + 4].to(device)
            o = yd(yb)
            d = o["D"].float()
            eta = o["eta"]
            yh, _ = r_mod.render(d, eta)
            robs.append(float((yh - yb).abs().mean().item()))
            corrs.append(float(torch.corrcoef(torch.stack([yb.flatten(), d.flatten()]))[0, 1].item()))
            edges.append(float(eta["edge_touch"].item()))
            ds_r.append(d.cpu().numpy())
        # Synthetic GT depth/normal & multi-ink invariance
        d1 = yd(sy1_val.to(device))["D"].float()
        d2 = yd(sy2_val.to(device))["D"].float()
        _, dl1, ang = depth_normal_loss(d1, sd_val.to(device))
        inv_l1 = float((d1 - d2).abs().mean().item())
        # Phantom 2D ink spot leak
        df = yd(pf_flat.to(device))["D"].float()
        ds_p = yd(pf_spot.to(device))["D"].float()
        diff_p = (ds_p - df).abs().flatten(1)
        spot_mean = float(diff_p.mean().item())
        spot_p95 = float(torch.quantile(diff_p, 0.95, dim=1).mean().item())
    d_all = np.concatenate(ds_r, axis=0)
    y_all = real_va.cpu().numpy()
    stone_m = y_all <= np.quantile(y_all, 0.30)
    stroke_m = (y_all >= np.quantile(y_all, 0.80)) & (y_all <= 0.97)
    stone_std = float(d_all[stone_m].std())
    snr = float((d_all[stroke_m].mean() - d_all[stone_m].mean()) / max(1e-4, stone_std))
    return {
        "real_r_obs_l1": round(float(np.mean(robs)), 5),
        "real_corr_Y_D": round(float(np.mean(corrs)), 4),
        "real_eta_edge_touch": round(float(np.mean(edges)), 4),
        "real_D_p15": round(float(np.quantile(d_all, 0.15)), 4),
        "real_D_p90": round(float(np.quantile(d_all, 0.90)), 4),
        "stroke_to_stone_snr": round(snr, 3),
        "synth_depth_l1": round(float(dl1), 5),
        "synth_normal_deg": round(float(ang), 3),
        "multi_ink_invar_l1": round(inv_l1, 5),
        "phantom_ink_spot_mean": round(spot_mean, 5),
        "phantom_ink_spot_p95": round(spot_p95, 5),
        "learned_phys": r_mod.learned_summary(),
    }


def main() -> None:
    pkg = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg")
    out_dir = Path("/root/Workspace/r1s_v4_exp/track12d_mlp_renderer")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    t_all = time.time()

    # Load base renderer, cr, and real train/val crops (native 256^2 for fast controlled 4-arm comparison)
    _, base_renderer, cr, _, _ = _load_yd_arm3(pkg, Path("/root/Workspace/r1s_v4_exp/out_512_gauge/Arm3_R1s_V4c_native512_real_invar.pt"), device)
    real_tr_arrs = load_real_crops(pkg / "real_train", crop_size=256, n_crops=256, seed=101)
    real_va = load_real_crops(pkg / "real_val", crop_size=256, n_crops=32, seed=202)
    real_va_t = torch.from_numpy(np.stack([a if a.ndim == 3 else a[None] for a in real_va], axis=0))

    # Fixed validation synthetic & phantom suites
    rng_v = np.random.default_rng(777)
    sd_val = torch.from_numpy(make_synth_relief_batch(pkg / "simkai.ttf", 8, 256, rng_v))
    with torch.no_grad():
        sy1_val, _ = render_random_eta(base_renderer, sd_val.to(device), cr, rng_v, add_ink_spots=False)
        sy2_val, _ = render_random_eta(base_renderer, sd_val.to(device), cr, rng_v, add_ink_spots=True)
        d0 = torch.zeros((4, 1, 256, 256), device=device)
        pf_rng = np.random.default_rng(888)
        pf_flat, eta_p = render_random_eta(base_renderer, d0, cr, pf_rng, add_ink_spots=False)
        # Stamp pure 2D ink spots onto zero-relief stone
        yy, xx = torch.meshgrid(torch.arange(256, device=device), torch.arange(256, device=device), indexing="ij")
        stain = torch.zeros_like(d0)
        for bi in range(4):
            for _ in range(5):
                cx, cy, rr = int(pf_rng.integers(32, 224)), int(pf_rng.integers(32, 224)), float(pf_rng.integers(12, 28))
                stain[bi, 0] += 0.35 * torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rr * rr))
        eta_p["stain"] = stain.clamp(0.0, 0.65)
        pf_spot = base_renderer(-d0, **eta_p)["I"]

    arms = [
        "R0_Analytic_R1s_V4",
        "R1_Global_Scalars",
        "R1_Plus_Parametric_Det",
        "R2_Residual_LocalDepth_MLP",
        "R3_Unconstrained_CNN_Ctrl",
    ]
    steps = 900
    bs = 4
    results = {}

    for arm in arms:
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        # Always warm-start YD from V7.1 P5 best_ood.pt with fresh BoundedEtaHeadV4 (exact apples-to-apples!)
        yd, _, _, _, _ = _load_yd_arm3(pkg, Path("/root/Workspace/r1s_v4_exp/out_512_gauge/Arm3_R1s_V4c_native512_real_invar.pt"), device)
        r_mod = LearnableRubbingRenderer(base_renderer, cr, arm).to(device)
        params = list(yd.parameters()) + [p for p in r_mod.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1.2e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

        t0 = time.time()
        print(f"\n===== [{arm}] renderer_params={r_mod.n_trainable()} =====", flush=True)
        for step in range(1, steps + 1):
            yd.train()
            r_mod.train()
            d_gt = torch.from_numpy(make_synth_relief_batch(pkg / "simkai.ttf", bs, 256, rng)).to(device)
            with torch.no_grad():
                y1, _ = render_random_eta(base_renderer, d_gt, cr, rng, add_ink_spots=False)
                y2, _ = render_random_eta(base_renderer, d_gt, cr, rng, add_ink_spots=True)
            rc = []
            for _ in range(bs):
                arr = real_tr_arrs[int(rng.integers(0, len(real_tr_arrs)))]
                rc.append(arr if arr.ndim == 3 else arr[None])
            y_real = torch.from_numpy(np.stack(rc, axis=0)).to(device)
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

            loss = 0.5 * l_sup1 + 0.5 * l_sup2 + 0.60 * l_inv + 0.35 * l_robs + 0.50 * l_gauge + 0.15 * l_edge + 0.45 * l_real_inv + l_r_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()

            if step in (300, 600, steps):
                ev = eval_full(yd, r_mod, base_renderer, real_va_t, sd_val, sy1_val.cpu(), sy2_val.cpu(), pf_flat.cpu(), pf_spot.cpu(), device)
                print(
                    f"  [{arm}] step={step:03d} ({time.time()-t0:.0f}s) | r_obs={ev['real_r_obs_l1']:.5f} "
                    f"corrYD={ev['real_corr_Y_D']:.4f} SNR={ev['stroke_to_stone_snr']:.2f} | "
                    f"d_l1={ev['synth_depth_l1']:.4f} ang={ev['synth_normal_deg']:.2f}d | "
                    f"inv={ev['multi_ink_invar_l1']:.4f} spot={ev['phantom_ink_spot_mean']:.4f}/{ev['phantom_ink_spot_p95']:.4f} | "
                    f"phys={ev['learned_phys']}",
                    flush=True,
                )

        results[arm] = {"renderer_params": r_mod.n_trainable(), "wall_s": round(time.time() - t0, 1), "final": ev}
        (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n=== TRACK 1.2d COMPLETE ({time.time()-t_all:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
