"""V7.1 Serial 64h Orchestrator on 1x RTX 4090 (GPU 2): YD-Net x DS.

STELE_YD_DS_64H_V7_1_TRAINING_PLAN.md with damaged-only P2 calibration.
  - Only two neural networks: YD-Net (6.69M, single-head D + bounded eta) & Image Critic (1.27M)
  - Zero neural damage proxy G, zero Depth Critic, zero character conditions, Pool(controls=False)
  - Real re-render uses 384x384 parent crops -> frozen R1s(scales=(7,21)) -> 100% supported 256x256 ROI
  - Serial GPU windows with atomic checkpoints, SIGTERM graceful save, and `--smoke` end-to-end test:
      P0: assets, active_parameter_schema, short rubbing/ink check, fixed val/phantom sets, smoke
      P1: B (DS0+DSwide + real) & A (pure real only) from identical init_seed1
      P2: Damaged crops only, conservative updates to Cg-A (spatial) & Cg-B (grain/edge/texture/micro)
      P3: C (DS1) vs B-cont (DS0) forked from exact B_base.pt
      P4: C-joint (real>0) vs C-pair (real=0) forked from exact YD_pre_refine
      P5: Final refinement of winner with OOD >8% rollback guard
      P6: Frozen final eval (fixed_sim, ood, phantom, multi-ink, real_val, one-time real490), REPORT.md
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import json
import math
import multiprocessing as mp
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

from . import protocol_v71 as protocol
from . import throughput_v71 as throughput
from .common import digest, dump, key, parent, read
from .eval_v71 import (
    blind_panels,
    evaluate_phantom_suite,
    evaluate_real490_locked,
    evaluate_real_split,
    evaluate_synth_split,
)
from .geometry import scene, scene_native_sheet
from .kai_bank import KaiBank
from .pool import Pool, Prefetcher, Staging
from .real_full_bank import RealFullBank, _crop_patch
from .rubbing_cpu import view_recipe
from .rubbing_torch import Renderer, observe
from .sampler import CG_CONTINUOUS, fit, prior, summarize
from .train_pair import crop, nuisance_batch_torch, synthetic, unique_count
from .yd_net import YDNet, pair_loss, real_obs_loss

CG_A_KEYS = (
    "cov",
    "loc_bias_x",
    "loc_bias_y",
    "loc_strength",
    "loc_aspect",
    "loc_ring",
    "loc_multi",
)
CG_B_KEYS = (
    "w_spec",
    "w_cells",
    "w_island",
    "w_fine",
    "grain",
    "edge",
    "depth_var",
    "pit_scale",
    "pit_bias",
    "drift_w",
)
DEPTH_KEYS = protocol.LOCKED


def _atomic_torch_save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# ---------------------------------------------------------------------------
# Multi-scale Spectral-Norm Image Critic (1.27M params at base=48)
# ---------------------------------------------------------------------------
def _sn_res(a: int, b: int, stride: int = 2) -> nn.Module:
    return nn.Sequential(
        nn.utils.parametrizations.spectral_norm(nn.Conv2d(a, b, 3, stride, 1)),
        nn.GroupNorm(8 if b % 8 == 0 else 4, b),
        nn.SiLU(),
        nn.utils.parametrizations.spectral_norm(nn.Conv2d(b, b, 3, 1, 1)),
        nn.GroupNorm(8 if b % 8 == 0 else 4, b),
        nn.SiLU(),
    )


class ImageCritic(nn.Module):
    def __init__(self, base: int = 48):
        super().__init__()
        self.p32 = nn.Sequential(
            _sn_res(1, base),
            _sn_res(base, base * 2),
            _sn_res(base * 2, base * 2),
            nn.Conv2d(base * 2, 1, 1),
        )
        self.p64 = nn.Sequential(
            _sn_res(1, base),
            _sn_res(base, base * 2),
            _sn_res(base * 2, base * 2),
            nn.Conv2d(base * 2, 1, 1),
        )
        self.glob = nn.Sequential(
            _sn_res(1, base),
            _sn_res(base, base * 2),
            _sn_res(base * 2, base * 4),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(base * 4, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = F.avg_pool2d(x, 2)
        x4 = F.avg_pool2d(x2, 2)
        return (
            self.p32(x).mean((1, 2, 3))
            + self.p64(x2).mean((1, 2, 3))
            + self.glob(x4).flatten()
        ) / 3.0


def _auc(real_scores: np.ndarray, fake_scores: np.ndarray) -> float:
    n, m = len(real_scores), len(fake_scores)
    ranks = rankdata(np.concatenate([real_scores, fake_scores]))
    return float((ranks[:n].sum() - n * (n + 1) / 2.0) / max(1.0, n * m))


@torch.no_grad()
def _score_critic(
    critic: ImageCritic, x: torch.Tensor, device: torch.device, bs: int = 64
) -> np.ndarray:
    outs = []
    for s in range(0, len(x), bs):
        xb = x[s : s + bs].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs.append(critic(xb).float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def _fit_critic(
    real_tr: torch.Tensor,
    fake_tr: torch.Tensor,
    real_va: torch.Tensor,
    fake_va: torch.Tensor,
    device: torch.device,
    base: int = 48,
    steps: int = 1000,
    batch: int = 32,
    lr: float = 1.2e-4,
    seed: int = 20261223,
    init_state: dict | None = None,
) -> tuple[ImageCritic, float]:
    torch.manual_seed(seed)
    c = ImageCritic(base=base).to(device, memory_format=torch.channels_last)
    if init_state is not None:
        c.load_state_dict(init_state)
    c.train()
    opt = torch.optim.AdamW(
        c.parameters(), lr=lr, betas=(0.5, 0.99), weight_decay=1e-4, fused=True
    )
    r_d = real_tr.to(device)
    f_d = fake_tr.to(device)
    for _ in range(steps):
        ri = torch.randint(len(r_d), (batch,), device=device)
        fi = torch.randint(len(f_d), (batch,), device=device)
        x = torch.cat([r_d[ri], f_d[fi]], dim=0).contiguous(
            memory_format=torch.channels_last
        )
        if not torch.isfinite(x).all():
            raise FloatingPointError("nonfinite critic input")
        if torch.rand((), device=device) < 0.5:
            x = x.flip(3)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = c(x)
        pos, neg = out.float().chunk(2)
        loss = F.softplus(-pos).mean() + F.softplus(neg).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(c.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
    c.eval().requires_grad_(False)
    auc = _auc(_score_critic(c, real_va, device), _score_critic(c, fake_va, device))
    return c, auc


def _sample_real_256(
    rb: RealFullBank, split: str, kinds: tuple[str, ...], n: int, size: int, seed: int
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    pools = np.concatenate([rb.kind_choices[(split, k)] for k in kinds])
    ids = rng.choice(pools, n, replace=n > len(pools))
    arr = np.empty((n, 1, size, size), dtype=np.uint8)
    for i, idx in enumerate(ids):
        im = rb._get_page(int(rb.page_idx[idx]))
        arr[i, 0], _ = _crop_patch(
            im, int(rb.cx[idx]), int(rb.cy[idx]), int(rb.side[idx]), size
        )
    return torch.from_numpy(arr).float() / 255.0


@torch.no_grad()
def _render_hds(
    renderer: Renderer,
    hds: list[np.ndarray],
    metas: list[dict],
    size: int,
    scales: tuple[int, ...],
    device: torch.device,
    cr_cfg: dict | None = None,
    bs: int = 32,
    common_seed: int | None = None,
) -> torch.Tensor:
    torch.manual_seed(404)
    outs = []
    n = hds[0].shape[-1]
    for s in range(0, len(hds), bs):
        hb = (
            torch.from_numpy(np.ascontiguousarray(np.stack(hds[s : s + bs])))
            .to(device)[:, None]
            .float()
        )
        recs = [view_recipe(metas[s + j], 0, cr_cfg) for j in range(len(hb))]
        if common_seed is not None:
            torch.manual_seed(common_seed)
        kw, mass, sheet, _ = nuisance_batch_torch(recs, n, device)
        gap = renderer.gap(hb, size, scales=scales)
        img_full, _ = observe(gap, ink=mass, paper=sheet, **kw)
        outs.append((crop(img_full, size).clamp(0, 1) * 255).round().cpu() / 255)
    return torch.cat(outs, dim=0)


# ---------------------------------------------------------------------------
# P0: Asset manifest, parameter sensitivity, zero-leak, short rubbing check
# ---------------------------------------------------------------------------
def run_p0(
    cfg: dict,
    kai: KaiBank,
    rb: RealFullBank,
    renderer: Renderer,
    device: torch.device,
    out: Path,
    smoke: bool = False,
) -> dict:
    p0_dir = out / "p0"
    rub_dir = out / "rubbing"
    p0_dir.mkdir(parents=True, exist_ok=True)
    rub_dir.mkdir(parents=True, exist_ok=True)

    size = int(cfg["renderer"]["central_roi"])
    scales = tuple(int(x) for x in cfg["renderer"]["scales"])
    parent_sz = int(cfg["renderer"]["parent_crop"])
    native_scale = bool(cfg["renderer"].get("native_scale", False))
    ds_size = int(cfg["ds"].get("central_roi", 256))
    grid_size = int(cfg["yd"].get("grid_size", 4))

    # 1) Asset manifest (honest provenance)
    manifest = {
        "experiment": cfg["experiment"],
        "commit": _git_commit(),
        "kai_bank": str(cfg["data"]["kai_bank"]),
        "kai_bank_sha": digest(Path(cfg["data"]["kai_bank"]) / "bank.json"),
        "kai_chars": len(kai.chars),
        "real_bank": str(cfg["data"]["real_bank"]),
        "real_bank_sha": digest(Path(cfg["data"]["real_bank"]) / "manifest.json"),
        "real490_overlap": int(rb.manifest["real490_overlap"]),
        "real_counts": rb.manifest["stats"],
        "DS0_source": "verified_v3_enriched_simkai_sw1 (fixed, NOT adversarially calibrated)",
        "DSwide_source": "unconstrained prior(Cg) wide baseline",
        "renderer": {
            "mode": cfg["renderer"]["mode"],
            "eps": cfg["renderer"]["eps"],
            "drop": cfg["renderer"]["drop"],
            "scales": list(scales),
            "parent_crop": parent_sz,
            "central_roi": size,
        },
        "proxy_network": None,
        "depth_critic": None,
        "character_condition": False,
        "timestamp": time.strftime("%F %T"),
    }
    dump(out / "asset_manifest.json", manifest)

    # 2) Active parameter schema + low/mid/high intervention proof for all 21 continuous Cg keys
    sens = {}
    probe_vals = {
        "w_spec": (0.1, 1.9),
        "w_cells": (0.1, 1.9),
        "w_island": (0.1, 1.9),
        "w_fine": (0.1, 1.4),
        "cov": (0.10, 0.72),
        "loc_bias_x": (-0.95, 0.95),
        "loc_bias_y": (-0.95, 0.95),
        "loc_strength": (0.3, 2.8),
        "loc_aspect": (0.55, 2.3),
        "loc_ring": (-0.85, 0.85),
        "loc_multi": (0.0, 1.0),
        "grain": (0.55, 1.65),
        "edge": (0.30, 1.40),
        "depth_var": (0.20, 1.40),
        "pit_scale": (0.20, 0.82),
        "pit_bias": (-0.40, 0.40),
        "drift_w": (0.02, 0.55),
        "crack_prob": (0.0, 1.0),
        "crack_gain_scale": (0.60, 1.60),
        "depth_scale": (0.55, 1.70),
        "rough_scale": (0.55, 1.70),
    }
    base_cont = {k: 0.5 * (lo + hi) for k, (lo, hi) in CG_CONTINUOUS.items()}
    for k, (v1, v2) in probe_vals.items():
        if k == "crack_prob":
            # Statistical check across 16 seeds
            hits1 = sum(
                scene(
                    kai,
                    f"p0-cp/{i}",
                    ds_size,
                    "train",
                    mode="spall",
                    overrides={**base_cont, k: v1},
                    background=False,
                )["meta"]["theta_g"]["add_crack"]
                for i in range(16)
            )
            hits2 = sum(
                scene(
                    kai,
                    f"p0-cp/{i}",
                    ds_size,
                    "train",
                    mode="spall",
                    overrides={**base_cont, k: v2},
                    background=False,
                )["meta"]["theta_g"]["add_crack"]
                for i in range(16)
            )
            sens[k] = round(abs(hits2 - hits1) / 16.0, 4)
            assert sens[k] > 0.5, f"crack_prob dead: {sens[k]}"
        else:
            mode_p = "crack" if k == "crack_gain_scale" else "spall"
            s1 = scene(
                kai,
                "p0-sens/cg",
                ds_size,
                "train",
                mode=mode_p,
                overrides={**base_cont, k: v1},
                background=False,
            )
            s2 = scene(
                kai,
                "p0-sens/cg",
                ds_size,
                "train",
                mode=mode_p,
                overrides={**base_cont, k: v2},
                background=False,
            )
            mid = scene(
                kai,
                "p0-sens/cg",
                ds_size,
                "train",
                mode=mode_p,
                overrides=base_cont,
                background=False,
            )
            assert np.array_equal(mid["H0"], s1["H0"]) and np.array_equal(
                mid["H0"], s2["H0"]
            )
            diff = float(np.abs(s1["Hd"] - s2["Hd"]).max())
            sens[k] = round(diff, 6)
            assert diff > 1e-3, f"parameter {k} had negligible effect on Hd: {diff}"

    # 3) Zero intact-region leak + pure ink_only invariance
    max_leak = 0.0
    for i in range(16 if smoke else 24):
        if native_scale:
            s = scene_native_sheet(
                kai,
                f"p0-leak/{i}",
                roi_size=size,
                parent_size=parent_sz,
                split="train",
                controls=True,
                background=False,
            )
        else:
            s = scene(kai, f"p0-leak/{i}", size, "train", controls=True, background=False)
        h0, _b, env, *_z, crk = s["controls"]
        undmg = (env == 0.0) & (crk == 0.0)
        if undmg.any():
            leak = float(np.max(h0[undmg] - s["Hd"][undmg]))
            max_leak = max(max_leak, leak)
            assert leak == 0.0, f"intact leak {leak} at {i}"
        assert np.all(s["Hd"] <= s["H0"] + 1e-7)
    if native_scale:
        s_ink = scene_native_sheet(
            kai, "p0-ink", roi_size=size, parent_size=parent_sz, split="train", mode="ink_only", background=False
        )
    else:
        s_ink = scene(kai, "p0-ink", size, "train", mode="ink_only", background=False)
    assert float(np.abs(s_ink["Hd"] - s_ink["H0"]).max()) == 0.0

    # 4) Short rubbing/ink health check (V7.1 §2.2, <= 30 min, cached contact fields!)
    rng = np.random.default_rng(2026)
    baseline = {
        "tau": 0.17,
        "temp": 0.055,
        "ink": 4.8,
        "black": 0.035,
        "paper": 0.88,
        "gamma": 1.50,
        "psf": 0.95,
    }
    cal_start = time.monotonic()
    if native_scale:
        _p, _pv, r_roi, _rv, _ctx, _ = rb.sample_native_patch_batch(
            "train",
            111,
            64 if smoke else 256,
            parent_size=parent_sz,
            roi_size=size,
            device=torch.device("cpu"),
            kinds=("intact",),
        )
        real = r_roi.chunk(2)
    else:
        real = _sample_real_256(rb, "train", ("intact",), 512, size, 111).chunk(2)

    def stats(x):
        return np.percentile(x.numpy()[..., ::4, ::4], [10, 50, 90])

    target = [stats(x) for x in real]

    def anchors(split, n):
        if native_scale:
            batch = [
                scene_native_sheet(
                    kai,
                    f"p0-rub/{split}/{i}",
                    roi_size=size,
                    parent_size=parent_sz,
                    split="train",
                    mode="clean",
                    background=False,
                )
                for i in range(n)
            ]
        else:
            batch = [
                scene(
                    kai,
                    f"p0-rub/{split}/{i}",
                    size,
                    "train",
                    mode="clean",
                    background=False,
                )
                for i in range(n)
            ]
        hd = torch.from_numpy(np.stack([s["Hd"] for s in batch])).to(device)[:, None]
        gap = torch.cat([renderer.gap(x, size, scales=scales) for x in hd.split(8 if native_scale else 16)])
        return gap, [s["meta"] for s in batch]

    tune = anchors(0, 8 if smoke else 48)
    check = anchors(1, 8 if smoke else 48)

    def score(cand, idx):
        gap, metas = (tune, check)[idx]
        torch.manual_seed(782 + idx)
        recs = [view_recipe(m, 0, cand) for m in metas]
        kw, mass, sheet, _ = nuisance_batch_torch(recs, gap.size(-1), device)
        imgs = crop(observe(gap, ink=mass, paper=sheet, **kw)[0], size).cpu()
        return float(abs(stats(imgs) - target[idx]).sum()), imgs

    base_err, _ = score(baseline, 0)
    best_err, best_cr = base_err, baseline
    ci = 0
    if base_err > 0.06:
        for ci in range(1, 1 + (8 if smoke else 128)):
            if (
                time.monotonic() - cal_start
                > 60 * cfg["renderer"]["calibration_budget_minutes"] - 30
            ):
                break
            cand = dict(
                baseline,
                ink=float(rng.uniform(3.6, 6.2)),
                black=float(rng.uniform(0.01, 0.08)),
                paper=float(rng.uniform(0.82, 0.94)),
                gamma=float(rng.uniform(1.30, 1.75)),
            )
            err, _ = score(cand, 0)
            if err < best_err:
                best_err, best_cr = err, cand
    ref, orig = score(baseline, 1)
    held, new = score(best_cr, 1)
    if held >= ref * 0.97:
        best_cr = baseline
    dump(rub_dir / "accepted.json", best_cr)
    dump(
        rub_dir / "calibration_report.json",
        {
            "original": baseline,
            "accepted": best_cr,
            "real_quantiles": [x.tolist() for x in target],
            "train_before": base_err,
            "train_candidate": best_err,
            "holdout_before": ref,
            "holdout_candidate": held,
            "probes": ci,
            "elapsed_s": time.monotonic() - cal_start,
        },
    )
    wall = torch.cat(
        [torch.cat([x[i, 0] for x in (real[1], orig, new)], 1) for i in range(6)], 0
    )
    Image.fromarray((wall * 255).byte().numpy()).save(rub_dir / "holdout.png")
    # 5) YD-Net + Critic param count & forward/backward gradient smoke (no_grad banned on real!)
    yd = YDNet(
        tuple(cfg["yd"]["channels"]),
        attention=bool(cfg["yd"]["attention"]),
        use_grid=bool(cfg["yd"]["use_grid"]),
        grid_amp=float(cfg["yd"]["grid_amp"]),
        grid_size=grid_size,
    ).to(device)
    critic = ImageCritic(base=int(cfg["ds"]["critic_base_channels"])).to(device)
    yd_params = sum(p.numel() for p in yd.parameters())
    cr_params = sum(p.numel() for p in critic.parameters())
    sampler_fn = rb.sample_native_patch_batch if native_scale else rb.sample_parent_batch
    p_img, p_val, r_img, r_val, _ctx, _ = sampler_fn(
        "train", 77, 2, parent_size=parent_sz, roi_size=size, device=device
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_r = yd(p_img, p_val)
    l_r, p_r, _ = real_obs_loss(out_r, r_img, r_val, renderer, scales=scales)
    l_r.backward()
    has_grad = bool(
        yd.depth_head.weight.grad.norm() > 0 and yd.eta.global_fc.weight.grad.norm() > 0
    )
    assert has_grad and math.isfinite(float(l_r.detach()))

    schema = {
        "CG_A_spatial": list(CG_A_KEYS),
        "CG_B_micro_texture": list(CG_B_KEYS),
        "DEPTH_locked_unless_opted_in": list(DEPTH_KEYS),
        "fit_depth_prior": bool(cfg["ds"].get("fit_depth_prior", False)),
        "sensitivity_max_abs_diff": sens,
        "max_intact_leak": max_leak,
        "yd_net_params": yd_params,
        "critic_params": cr_params,
        "real_rerender_grad_ok": has_grad,
        "real_roi_coverage_sample": float(r_val.mean()),
        "real_loss": p_r,
    }
    dump(p0_dir / "active_parameter_schema.json", schema)
    dump(
        p0_dir / "stage_done.json",
        {"phase": "P0", "status": "PASS", "time": time.strftime("%F %T")},
    )
    print(
        f"[P0] PASS: YD={yd_params / 1e6:.2f}M Critic={cr_params / 1e6:.2f}M leak={max_leak} Cr_err={best_err:.4f} real_grad={has_grad}",
        flush=True,
    )
    del yd, critic
    torch.cuda.empty_cache()
    return best_cr


# ---------------------------------------------------------------------------
# YD-Net Arm Trainer (supports pure real A, paired-only C-pair, joint B/C/P5)
# ---------------------------------------------------------------------------
def train_yd_arm(
    arm_name: str,
    cfg: dict,
    kai: KaiBank,
    rb: RealFullBank,
    renderer_fwd: Renderer,
    renderer_bwd: Renderer,
    cr_cfg: dict | None,
    ds_state: dict | None,
    device: torch.device,
    out: Path,
    hours: float,
    use_pairs: bool,
    use_real: bool,
    lr: float,
    init_ckpt: Path | None = None,
    warmup_pair_minutes: float = 0.0,
    ood_rollback_baseline: float | None = None,
    smoke: bool = False,
) -> dict:
    if arm_name == "C" and not ds_state:
        raise ValueError("C requires an updated damage distribution")
    arm_dir = out / "yd" / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    done_file = arm_dir / "stage_done.json"
    if done_file.exists():
        print(f"[{arm_name}] Already complete, skipping.", flush=True)
        return read(done_file)

    size = int(cfg["renderer"]["central_roi"])
    parent_sz = int(cfg["renderer"]["parent_crop"])
    scales = tuple(int(x) for x in cfg["renderer"]["scales"])
    native_scale = bool(cfg["renderer"].get("native_scale", False))
    grid_size = int(cfg["yd"].get("grid_size", 4))
    sampler_fn = rb.sample_native_patch_batch if native_scale else rb.sample_parent_batch
    bs_sim = int(cfg["yd"]["batch_synth"])
    bs_real = int(cfg["yd"]["batch_real"])
    sources = unique_count(bs_sim)
    workers = (
        int(cfg["hardware"]["producer_workers"]) if not smoke or arm_name == "B" else 20
    )
    wide_frac = float(cfg["ds"]["wide_prior_fraction"])
    lam_start = float(cfg["yd"]["lambda_real_start"])
    lam_max = float(cfg["yd"]["lambda_real_max"])
    ema_d = float(cfg["yd"]["ema"])
    val_every_s = 60.0 if smoke else float(cfg["yd"]["val_every_minutes"]) * 60.0
    ckpt_every_s = 300.0 if smoke else float(cfg["yd"]["ckpt_every_minutes"]) * 60.0
    schedule = read(out / "schedule.json")
    max_s = 600.0 if smoke else hours * 3600.0
    min_updates = throughput.budget(cfg, out, arm_name, smoke)
    reserve = 600 if not smoke else 0
    phase = {
        "B": "P1",
        "A": "P1",
        "C": "P3",
        "B-cont": "P3",
        "C-joint": "P4",
        "C-pair": "P4",
        "final_refine": "P5",
    }.get(arm_name, "P6")
    data_seed = key(cfg["seed"], phase, "paired")
    identity = {
        "arm": arm_name,
        "phase": phase,
        "source": digest(init_ckpt),
        "seed": cfg["seed"],
        "data_seed": data_seed,
        "ds": ds_state or "fixed_DS0",
        "replay": wide_frac,
        "cr": cr_cfg,
        "lr": lr,
        "use_pairs": use_pairs,
        "use_real": use_real,
    }
    identity["id"] = str(key(identity))
    if (arm_dir / "identity.json").exists() and read(
        arm_dir / "identity.json"
    ) != identity:
        raise ValueError("checkpoint identity changed")
    dump(arm_dir / "identity.json", identity)
    dump(
        out / "progress.json",
        {"arm": arm_name, "status": "starting", "time": time.strftime("%F %T")},
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    max_steps = 4 if smoke else 10**9
    match = {"B-cont": "C", "C-pair": "C-joint"}.get(arm_name)
    if match and (out / "yd" / match / "stage_done.json").exists():
        ref = read(out / "yd" / match / "stage_done.json")
        if not ref["rolled_back"]:
            max_steps = min(max_steps, ref["steps"])
    intervals = []
    waits = []
    rolled_back = False

    torch.manual_seed(cfg["seed"])
    model = YDNet(
        channels=tuple(cfg["yd"]["channels"]),
        attention=bool(cfg["yd"]["attention"]),
        use_grid=bool(cfg["yd"]["use_grid"]),
        grid_amp=float(cfg["yd"]["grid_amp"]),
        grid_size=grid_size,
        eta_defaults={
            "fixed_psf": float((cr_cfg or {}).get("psf", 0.95)),
            "fixed_gamma": float((cr_cfg or {}).get("gamma", 1.50)),
        },
    ).to(device)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=float(cfg["yd"]["weight_decay"]),
        fused=True,
    )

    start_step = 0
    elapsed_prev = 0.0
    best_ood = float("inf")
    bad_ood_streak = 0
    latest_pt = arm_dir / "latest.pt"
    st = {}
    if latest_pt.exists():
        st = torch.load(latest_pt, map_location="cpu", weights_only=True)
        if st["identity"] != identity["id"]:
            raise ValueError("wrong arm checkpoint")
        model.load_state_dict(st["model"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        start_step = int(st["step"])
        elapsed_prev = float(st["elapsed_s"])
        best_ood = float(st.get("best_ood", float("inf")))
        bad_ood_streak = st["bad_streak"]
        print(
            f"[{arm_name}] Resumed from step {start_step} ({elapsed_prev / 3600:.2f}h)",
            flush=True,
        )
    else:
        st = torch.load(init_ckpt, map_location="cpu", weights_only=True)
        src_w = st.get("ema") or st.get("model")
        model.load_state_dict(src_w)
        ema.load_state_dict(src_w)
        print(f"[{arm_name}] Forked from {init_ckpt}", flush=True)

    stop_flag = {"req": False}

    def _sig(_s, _f):
        stop_flag["req"] = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    t0 = time.monotonic()
    last_val = t0 - (elapsed_prev % val_every_s)
    last_ckpt = t0
    step = start_step
    recovered = throughput.recover_metrics(arm_dir, start_step)
    updates = float(st.get("update_seconds", recovered)) if start_step else 0.0
    usage = {}
    synth_seen = st.get("synth_seen", 0) if start_step else 0
    real_seen = st.get("real_seen", 0) if start_step else 0
    grad_guard = st.get("grad_guard", 1.0) if start_step else 1.0
    dominance = st.get("dominance", 0) if start_step else 0
    del st
    warm_s = warmup_pair_minutes * 60 if use_pairs and use_real else 0
    warm_saved = (arm_dir / "warm_pair.pt").exists()

    def save_ckpt(reason: str):
        _atomic_torch_save(
            latest_pt,
            {
                "step": step,
                "identity": identity["id"],
                "bad_streak": bad_ood_streak,
                "grad_guard": grad_guard,
                "dominance": dominance,
                "update_seconds": updates,
                "elapsed_s": elapsed_prev + (time.monotonic() - t0),
                "best_ood": best_ood,
                "synth_seen": synth_seen,
                "real_seen": real_seen,
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "opt": opt.state_dict(),
                "reason": reason,
            },
        )

    def run_val(tag: str) -> dict:
        torch.cuda.synchronize()
        nv = 8 if smoke else 48
        ev_v3 = evaluate_synth_split(
            ema,
            renderer_fwd,
            kai,
            cr_cfg,
            None,
            size,
            device,
            "v3",
            nv,
            scales,
            parent_size=parent_sz,
            native_scale=native_scale,
        )
        ev_ood = evaluate_synth_split(
            ema,
            renderer_fwd,
            kai,
            cr_cfg,
            None,
            size,
            device,
            "holdout",
            nv,
            scales,
            multi_ink_views=2,
            parent_size=parent_sz,
            native_scale=native_scale,
        )
        ev_ph = evaluate_phantom_suite(
            ema,
            renderer_fwd,
            cr_cfg,
            size,
            device,
            scales,
            parent_size=parent_sz,
            native_scale=native_scale,
        )
        ev_r = evaluate_real_split(
            ema,
            renderer_bwd,
            rb,
            "val",
            size,
            parent_sz,
            device,
            out_gallery=arm_dir / f"real_val_{tag}.png",
            n_samples=8 if smoke else 32,
            gallery_rows=6,
            scales=scales,
            native_scale=native_scale,
        )
        info = {
            "step": step,
            "tag": tag,
            "synth_seen": synth_seen,
            "real_seen": real_seen,
            "v3": ev_v3,
            "ood": ev_ood,
            "phantom": ev_ph,
            "real_val": ev_r,
        }
        dump(arm_dir / f"val_{tag}.json", info)
        print(
            f"[{arm_name}] VAL@{tag} (s={step}): v3={ev_v3['mae']:.4f}/{ev_v3['normal_deg']:.2f}deg "
            f"ood={ev_ood['mae']:.4f}/{ev_ood['normal_deg']:.2f}deg "
            f"phantom={ev_ph['mae']:.4f} real_obs={ev_r['real_obs_err']:.4f}",
            flush=True,
        )
        return info

    print(
        f"[{arm_name}] Start: hours={hours:.2f} pairs={use_pairs} real={use_real} lr={lr:.2e} "
        f"bs_sim={bs_sim} bs_real={bs_real} workers={workers}",
        flush=True,
    )

    pool_ctx = (
        Pool(
            workers,
            size,
            bank=Path(cfg["data"]["kai_bank"]),
            slots=workers * 6,
            controls=False,
            parent_size=parent_sz,
            native_sheet=native_scale,
        )
        if use_pairs
        else None
    )
    pref = None
    staging = (
        Staging(
            (sources, 1, parent_sz, parent_sz),
            cfg["hardware"]["pinned_staging_buffers"],
        )
        if use_pairs
        else None
    )
    try:
        if pool_ctx is not None:
            pool_ctx.__enter__()
            stream = protocol.stream(synth_seen, data_seed, ds_state, wide_frac)
            # Same scene IDs as a full batch, but don't generate unused sibling slots.
            selected = (x for j, x in enumerate(stream) if j % bs_sim < sources)
            pref = Prefetcher(pool_ctx.stream(selected), sources, depth=4)

        with (arm_dir / "metrics.jsonl").open("a") as logf:
            while (
                elapsed_prev + (time.monotonic() - t0) < max_s or updates < min_updates
            ) and step < max_steps:
                if time.time() > schedule["deadline"] - reserve:
                    save_ckpt("budget")
                    raise SystemExit("64h deadline reached, no further arms allowed")
                if stop_flag["req"]:
                    save_ckpt("signal")
                    raise SystemExit(0)
                step += 1
                el = elapsed_prev + (time.monotonic() - t0)
                in_warm = warm_s > 0 and (step == 1 if smoke else el < warm_s)
                do_real = use_real and (not in_warm)
                if (
                    use_pairs
                    and use_real
                    and warm_s > 0
                    and (not in_warm)
                    and (not warm_saved)
                ):
                    _atomic_torch_save(
                        arm_dir / "warm_pair.pt",
                        {
                            "step": step - 1,
                            "ema": ema.state_dict(),
                            "model": model.state_dict(),
                        },
                    )
                    warm_saved = True

                # Linear ramp lambda_real over first 20% of window
                frac = min(1.0, max(0, el - warm_s) / max(1.0, max_s * 0.20))
                lam_real = (
                    (lam_start + (lam_max - lam_start) * frac) * grad_guard
                    if do_real
                    else 0.0
                )

                opt.zero_grad(set_to_none=True)
                total_loss = torch.zeros((), device=device)
                parts_out: dict[str, float] = {}
                t_step = time.monotonic()
                wait_s = 0.0
                torch.cuda.manual_seed(key(data_seed, step, "rubbing") % (2**63))

                if use_pairs:
                    arr, metas = pref.next_batch()
                    wait_s = time.monotonic() - t_step
                    h_sim = crop(staging.put(arr).float(), parent_sz)
                    data = synthetic(
                        h_sim,
                        metas,
                        renderer_fwd,
                        device,
                        brothers=0.25,
                        state=None,
                        gpu_nuisance=True,
                        fixed_cr=cr_cfg,
                        output_views=bs_sim,
                        scales=scales,
                    )
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred_s = model(data["image"], data["valid"])
                    l_pair, pp = pair_loss(
                        pred_s,
                        -data["target"],
                        data["valid"],
                        data["spacing"],
                        m_eff_gt=data["ink"],
                    )
                    l_pair.backward()
                    if do_real:
                        g_pair = model.depth_head.weight.grad.detach().clone()
                    total_loss = total_loss + l_pair.detach()
                    parts_out.update({f"p_{k}": round(v, 5) for k, v in pp.items()})
                    synth_seen += bs_sim

                if do_real:
                    p_img, p_val, r_img, r_val, _ctx, _ = sampler_fn(
                        "train",
                        key(data_seed, "real", step),
                        bs_real,
                        parent_size=parent_sz,
                        roi_size=size,
                        device=device,
                        balanced_kinds=True,
                    )
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred_r = model(p_img, p_val)
                    l_real, rp, _ = real_obs_loss(
                        pred_r, r_img, r_val, renderer_bwd, scales=scales
                    )
                    (lam_real * l_real).backward()
                    if use_pairs:
                        ratio = float(
                            (model.depth_head.weight.grad - g_pair).norm()
                            / g_pair.norm().clamp_min(1e-8)
                        )
                        parts_out["depth_grad_ratio"] = ratio
                        dominance = dominance + 1 if ratio > 1.5 else 0
                        if dominance >= 50:
                            grad_guard = max(0.25, grad_guard * 0.75)
                            dominance = 0
                    total_loss = total_loss + lam_real * l_real.detach()
                    parts_out.update({f"r_{k}": round(v, 5) for k, v in rp.items()})
                    real_seen += bs_real
                    parts_out["real_coverage"] = float(r_val.mean())

                gn = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                with torch.no_grad():
                    for a_p, w_p in zip(ema.parameters(), model.parameters()):
                        a_p.lerp_(w_p, 1.0 - ema_d)

                torch.cuda.synchronize()
                intervals.append(time.monotonic() - t_step)
                waits.append(wait_s)
                updates += intervals[-1] - wait_s
                if step <= 3 or step % 50 == 0:
                    usage = protocol.resources(out)
                    usage.update(
                        throughput.forecast(
                            intervals,
                            waits,
                            step,
                            max_s - el,
                            min_updates - updates,
                            max_steps,
                            (bs_sim if use_pairs else 0) + (bs_real if do_real else 0),
                        )
                    )
                    usage["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
                    if (
                        usage["headroom"] < schedule["reserve_bytes"]
                        or usage["free_disk"] < 8 * 2**30
                    ):
                        save_ckpt("pressure")
                        raise RuntimeError("memory or disk headroom too low")
                row = {
                    "step": step,
                    "s_step": round(intervals[-1], 4),
                    "update_seconds": round(updates, 4),
                    "wait_s": round(wait_s, 4),
                    "identity": identity["id"],
                    "timestamp": time.strftime("%F %T"),
                    "real_batch": bs_real if do_real else 0,
                    "synth_batch": bs_sim if use_pairs else 0,
                    "elapsed_h": round(el / 3600.0, 3),
                    "loss": round(float(total_loss), 5),
                    "grad": round(float(gn), 3),
                    "lam_real": round(lam_real, 4),
                    "synth_seen": synth_seen,
                    "real_seen": real_seen,
                    "res_gib": round(torch.cuda.memory_reserved() / 2**30, 2),
                    **parts_out,
                }
                if step <= 3 or step % 50 == 0:
                    row.update(usage)
                    dump(out / "progress.json", dict(arm=arm_name, **row))
                logf.write(json.dumps(row, allow_nan=False) + "\n")
                logf.flush()
                if step <= 2 or step % (4 if smoke else 200) == 0:
                    print(f"[{arm_name}] {row}", flush=True)

                if not smoke and (time.monotonic() - last_val) >= val_every_s:
                    vi = run_val(f"step{step:06d}")
                    last_val = time.monotonic()
                    ood_mae = vi["ood"]["mae"]
                    if (
                        ood_rollback_baseline is not None
                        and ood_mae > ood_rollback_baseline * 1.05
                    ):
                        print(f"[{arm_name}] OOD warning {ood_mae}", flush=True)
                    bad_ood_streak = (
                        bad_ood_streak + 1
                        if ood_rollback_baseline is not None
                        and ood_mae > ood_rollback_baseline * 1.08
                        else 0
                    )
                    if bad_ood_streak >= 2:
                        rolled_back = True
                        break
                    if ood_mae < best_ood:
                        best_ood = ood_mae
                        _atomic_torch_save(
                            arm_dir / "best_ood.pt",
                            {"step": step, "ema": ema.state_dict(), "val": vi},
                        )
                if (
                    step == 2
                    or step % 1000 == 0
                    or (time.monotonic() - last_ckpt) >= ckpt_every_s
                ):
                    save_ckpt("periodic")
                    if (
                        smoke
                        and step == 2
                        and arm_name == "B"
                        and os.getenv("V71_RESUME_TEST") == "1"
                    ):
                        print("[B] controlled resume test", flush=True)
                        raise SystemExit(42)
                    last_ckpt = time.monotonic()
    finally:
        if pref is not None:
            pref.close()
        if pool_ctx is not None:
            pool_ctx.__exit__(None, None, None)

    if rolled_back:
        ema.load_state_dict(
            torch.load(init_ckpt, map_location="cpu", weights_only=True)["ema"]
        )
        model.load_state_dict(ema.state_dict())
    final_val = run_val("final")
    best_ood = min(best_ood, final_val["ood"]["mae"])
    _atomic_torch_save(
        arm_dir / "final.pt",
        {
            "step": step,
            "ema": ema.state_dict(),
            "model": model.state_dict(),
            "val": final_val,
        },
    )
    save_ckpt("complete")
    summary = {
        "arm": arm_name,
        "update_seconds": updates,
        "min_update_s": min_updates,
        "rolled_back": rolled_back,
        "step_s_p50_p95": np.percentile(intervals, [50, 95]).tolist()
        if intervals
        else [],
        "mean_wait_s": float(np.mean(waits)) if waits else None,
        "steps": step,
        "elapsed_h": round((elapsed_prev + (time.monotonic() - t0)) / 3600.0, 3),
        "synth_seen": synth_seen,
        "real_seen": real_seen,
        "best_ood_mae": best_ood,
        "final_val": final_val,
    }
    dump(done_file, summary)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    return summary


# ---------------------------------------------------------------------------
# P2: Damaged-domain blockwise DS0 -> DS1 Calibration
# ---------------------------------------------------------------------------
_W_KAI: KaiBank | None = None
_W_SIZE = 256


def _w_init(kai_dir: str, size: int) -> None:
    global _W_KAI, _W_SIZE
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _W_KAI = KaiBank(Path(kai_dir))
    _W_SIZE = size


def _w_job(args: tuple[str, dict | None, str, str]) -> tuple[np.ndarray, dict]:
    sid, ovr, mode, split = args
    data = scene(
        _W_KAI, sid, _W_SIZE, split, mode=mode, overrides=ovr, background=False
    )
    return data["Hd"], data["meta"]


def run_p2_ds_calibration(
    cfg: dict,
    kai: KaiBank,
    rb: RealFullBank,
    renderer: Renderer,
    cr_cfg: dict | None,
    device: torch.device,
    out: Path,
    smoke: bool = False,
) -> dict | None:
    ds_dir = out / "ds"
    ds_dir.mkdir(parents=True, exist_ok=True)
    done_file = ds_dir / "stage_done.json"
    if done_file.exists():
        print("[P2] Loading previous decision.", flush=True)
        return (
            read(ds_dir / "candidate.json")
            if read(done_file)["status"] == "candidate"
            else None
        )

    dcfg = cfg["ds"]
    # P2 DS calibration stays completely independent as a single-character synthesizer (256 ROI).
    size = int(dcfg.get("central_roi", 256))
    scales = tuple(int(x) for x in dcfg.get("scales", (7, 21)))
    particles = 16 if smoke else int(dcfg["particles"])
    n_anc = 4 if smoke else int(dcfg["common_anchors"])
    c_base = int(dcfg["critic_base_channels"])
    c_init = 20 if smoke else int(dcfg["critic_steps_initial"])
    c_rnd = 15 if smoke else int(dcfg["critic_steps_round"])
    workers = 4 if smoke else int(cfg["hardware"]["calibration_workers"])

    fit_depth = bool(dcfg.get("fit_depth_prior", False))
    beta_s, beta_e = float(dcfg["beta_start"]), float(dcfg["beta_end"])
    lr_s, lr_e = float(dcfg["lr_mu_start"]), float(dcfg["lr_mu_end"])
    max_step = float(dcfg["max_mu_step"])
    min_ess = float(dcfg["min_ess_fraction"])

    limit = min(
        time.time() + dcfg["max_calibration_hours"] * 3600,
        read(out / "schedule.json")["deadline"] - 3600,
    )
    dump(
        out / "progress.json",
        {"arm": "P2", "status": "damaged crops", "time": time.strftime("%F %T")},
    )

    def fallback(reason):
        info = {
            "status": "DS0_fallback",
            "reason": reason,
            "run_C": False,
            "history": history,
        }
        dump(ds_dir / "calibration_report.json", info)
        dump(done_file, info)
        print("[P2]", info, flush=True)

    # Damaged domain calibration: Cg-A (spatial) then Cg-B (granularity/edge/texture/micro)
    real_dm_tr = _sample_real_256(
        rb, "train", ("partial", "severe"), 64 if smoke else 4096, size, 301
    )
    real_dm_va = _sample_real_256(
        rb, "val", ("partial", "severe"), 32 if smoke else 512, size, 302
    )
    anc_modes = (
        "shallow",
        "spall",
        "crack",
        "composite",
        "spall",
        "composite",
        "spall",
        "shallow",
    )

    tr_n = 32 if smoke else 4096
    va_n = 16 if smoke else 256
    tr_ids = [f"p2-tr/{i}" for i in range(tr_n)]
    va_ids = [f"p2-va/{i}" for i in range(va_n)]
    tr_modes = [("shallow", "spall", "crack", "composite")[i % 4] for i in range(tr_n)]
    va_modes = [("shallow", "spall", "crack", "composite")[i % 4] for i in range(va_n)]
    # DS0 uses the verified recipe with no override. Only candidates use the GMM.
    state = prior("Cg", components=3, wide_mass=0.0)
    init_state = copy.deepcopy(state)
    rng = np.random.default_rng(cfg["seed"] + 55)
    blocks = [
        ("Cg-A", CG_A_KEYS, 1 if smoke else int(dcfg["cg_a_rounds"])),
        (
            "Cg-B",
            CG_B_KEYS + (DEPTH_KEYS if fit_depth else ()),
            1 if smoke else int(dcfg["cg_b_rounds"]),
        ),
    ]
    total_rounds = sum(r for _, _, r in blocks)
    done_r = 0
    history = []
    warm_critic_sd = None
    torch.cuda.empty_cache()

    with cf.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_w_init,
        initargs=(str(cfg["data"]["kai_bank"]), size),
    ) as ex:

        def build(ids, ovrs, mods, split="train"):
            return zip(
                *ex.map(_w_job, zip(ids, ovrs, mods, [split] * len(ids)), chunksize=4)
            )

        def make(ids, ovrs, mods, split="train"):
            imgs = []
            for z in range(0, len(ids), 256):
                sl = slice(z, z + 256)
                hd, meta = build(ids[sl], ovrs[sl], mods[sl], split)
                imgs.append(
                    _render_hds(renderer, hd, meta, size, scales, device, cr_cfg)
                )
            return torch.cat(imgs)

        base_img = make(va_ids, [None] * va_n, va_modes, "val")
        wide_va_img = make(
            va_ids,
            protocol.params(protocol.WIDE, np.random.default_rng(19), va_n)[0],
            va_modes,
            "val",
        )
        base_train = make(tr_ids, [None] * tr_n, tr_modes)
        judge, auc_before = _fit_critic(
            real_dm_tr,
            base_train,
            real_dm_va,
            base_img,
            device,
            c_base,
            c_init,
            seed=310,
            batch=dcfg.get("critic_batch_per_domain", 32),
        )
        del base_train
        print(f"[P2] Baseline damaged Critic AUC={auc_before:.4f}", flush=True)

        for blk_name, active_keys, n_rounds in blocks:
            for ri in range(n_rounds):
                frac = done_r / max(1, total_rounds - 1) if total_rounds > 1 else 0.0
                beta = beta_s + (beta_e - beta_s) * frac
                lr_mu = lr_s + (lr_e - lr_s) * frac
                if time.time() >= limit - 600:
                    return fallback("calibration time budget")
                fake_tr = make(tr_ids, protocol.params(state, rng, tr_n)[0], tr_modes)
                fake_va = make(
                    va_ids,
                    protocol.params(state, np.random.default_rng(400 + done_r), va_n)[
                        0
                    ],
                    va_modes,
                    "val",
                )
                critic, r_auc = _fit_critic(
                    real_dm_tr,
                    fake_tr,
                    real_dm_va,
                    fake_va,
                    device,
                    c_base,
                    c_rnd,
                    seed=500 + done_r,
                    batch=dcfg.get("critic_batch_per_domain", 32),
                    init_state=warm_critic_sd,
                )
                warm_critic_sd = critic.state_dict()

                cand_p, draws = protocol.params(state, rng, particles)
                anc_ids = [f"p2-anc/{done_r}/{i}" for i in range(n_anc)]
                cand_p = [
                    {k: v for k, v in row.items() if k in active_keys} for row in cand_p
                ]
                jobs_ids = [anc_ids[j] for _ in range(particles) for j in range(n_anc)]
                jobs_ovr = [cand_p[i] for i in range(particles) for j in range(n_anc)]
                jobs_mod = [
                    anc_modes[j % len(anc_modes)]
                    for _ in range(particles)
                    for j in range(n_anc)
                ]

                t_g = time.monotonic()
                flat_hd, jobs_met = build(jobs_ids, jobs_ovr, jobs_mod)
                flat_img = _render_hds(
                    renderer,
                    flat_hd,
                    jobs_met,
                    size,
                    scales,
                    device,
                    cr_cfg,
                    bs=n_anc,
                    common_seed=404 + done_r,
                )
                del flat_hd, jobs_met
                logits = _score_critic(critic, flat_img, device).reshape(
                    particles, n_anc
                )

                # Conservative EM fit, then apply update ONLY to active block keys!
                prop_state, stat = fit(
                    state,
                    draws,
                    logits,
                    beta=beta,
                    lr_mu=lr_mu,
                    lr_std=lr_mu * 1.2,
                    lr_weight=lr_mu,
                    max_mu_step=max_step,
                    max_std_step=max_step,
                    min_ess_fraction=min_ess,
                )
                if not stat["rollback"]:
                    keys_all = list(CG_CONTINUOUS.keys())
                    new_mean = copy.deepcopy(state["mean"])
                    new_std = copy.deepcopy(state["std"])
                    for ki, kn in enumerate(keys_all):
                        if kn in active_keys:
                            for comp in range(len(new_mean)):
                                new_mean[comp][ki] = prop_state["mean"][comp][ki]
                                new_std[comp][ki] = prop_state["std"][comp][ki]
                    state = {
                        **state,
                        "version": state["version"] + 1,
                        "mean": new_mean,
                        "std": new_std,
                    }
                jf = _score_critic(judge, fake_va, device)
                jr = _score_critic(judge, real_dm_va, device)
                rec = {
                    "block": blk_name,
                    "round": done_r,
                    "gen_s": round(time.monotonic() - t_g, 1),
                    "round_auc": round(r_auc, 4),
                    "judge_auc": round(_auc(jr, jf), 4),
                    "judge_fake_mean": round(float(jf.mean()), 4),
                    **stat,
                }
                history.append(rec)
                dump(
                    ds_dir / f"round_{done_r}.json",
                    {
                        "state": state,
                        "stats": rec,
                        "anchors": anc_ids,
                        "active": active_keys,
                    },
                )
                np.savez_compressed(
                    ds_dir / f"round_{done_r}.npz", z=draws["z"], scores=logits
                )
                Image.fromarray(
                    (torch.cat(list(flat_img[:6, 0]), 1) * 255).byte().numpy()
                ).save(ds_dir / f"round_{done_r}.png")
                if stat["rollback"]:
                    return fallback(stat["reason"])
                print(f"[P2:{blk_name}] {rec}", flush=True)
                done_r += 1

        after_va_img = make(
            va_ids,
            protocol.params(state, np.random.default_rng(19), va_n)[0],
            va_modes,
            "val",
        )
    auc_after = _auc(
        _score_critic(judge, real_dm_va, device),
        _score_critic(judge, after_va_img, device),
    )
    review = damage_review(ds_dir, real_dm_va, wide_va_img, base_img, after_va_img)
    if not history or state["version"] == 0:
        return fallback("no calibrated distribution")
    # The held-out critic is diagnostic. Downstream geometry is tested in P3.
    report = {
        "status": "candidate",
        "review": "unreviewed",
        "domain": ["partial", "severe"],
        "auc_before": auc_before,
        "auc_after": auc_after,
        "morphology": review,
        "fit_depth_prior": fit_depth,
        "history": history,
        "init_summary": summarize(init_state),
        "candidate_summary": summarize(state),
    }
    dump(ds_dir / "candidate.json", state)
    dump(ds_dir / "calibration_report.json", report)
    dump(
        done_file,
        {"phase": "P2", "status": "candidate", "review": "unreviewed", "run_C": True},
    )
    return state


def damage_review(folder, real, wide, base, candidate):
    """Held-out appearance diagnostics and anonymous damaged-only comparisons."""

    def describe(x):
        x = x.float()
        return {
            "gray_quantiles": np.percentile(
                x[..., ::4, ::4].numpy(), [10, 50, 90]
            ).tolist(),
            "horizontal_gradient": float(x.diff(dim=-1).abs().mean()),
            "vertical_gradient": float(x.diff(dim=-2).abs().mean()),
        }

    gallery = folder / "blind"
    gallery.mkdir(exist_ok=True)
    rng = np.random.default_rng(7103)
    order = []
    for i in range(min(96, len(real), len(base))):
        which = int(rng.integers(2))
        pair = (base, candidate)
        row = torch.cat([real[i, 0], pair[which][i, 0], pair[1 - which][i, 0]], 1)
        Image.fromarray((row.clamp(0, 1) * 255).byte().numpy()).save(
            gallery / f"{i:03}.png"
        )
        order.append({"index": i, "candidate_side": "left" if which else "right"})
    dump(folder / "blind_key.json", order)
    wall = torch.cat(
        [
            torch.cat([x[i, 0] for x in (real, wide, base, candidate)], 1)
            for i in range(min(8, len(order)))
        ],
        0,
    )
    Image.fromarray((wall * 255).byte().numpy()).save(folder / "DS1_gallery.png")
    return {
        name: describe(x)
        for name, x in (
            ("real", real),
            ("DSwide", wide),
            ("DS0", base),
            ("candidate", candidate),
        )
    }


def p3_comparison(train, candidate):
    """No synthetic C result is manufactured when P2 does not yield a candidate."""
    result = train("C", candidate) if candidate else None
    return result, train("B-cont", None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/v71_yd_ds_64h.yaml"))
    ap.add_argument("--out", type=Path, default=Path("runs/yd_ds_v71_64h"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")

    out = args.out
    if args.smoke and out.name == cfg["experiment"]:
        out = out.with_name(out.name + "_smoke")
    out.mkdir(parents=True, exist_ok=True)
    schedule = protocol.start_run(cfg, out, args.smoke)
    if (out / "complete.json").exists():
        return
    remaining = schedule["deadline"] - time.time()
    if remaining < 600:
        raise SystemExit("run deadline reached")
    signal.alarm(int(remaining))
    torch.manual_seed(cfg["seed"])
    print(
        "Started",
        schedule["started"],
        "deadline",
        time.ctime(schedule["deadline"]),
        flush=True,
    )

    kai = KaiBank(Path(cfg["data"]["kai_bank"]))
    rb = RealFullBank(Path(cfg["data"]["real_bank"]), preload=False)
    integrity = protocol.verify_assets(cfg, kai, rb)
    if (out / "data_integrity.json").exists() and read(
        out / "data_integrity.json"
    ) != integrity:
        raise RuntimeError("data changed on resume")
    dump(out / "data_integrity.json", integrity)
    r_cfg = cfg["renderer"]
    renderer_fwd = (
        Renderer(
            mode=r_cfg["mode"],
            eps=r_cfg["eps"],
            drop=r_cfg["drop"],
            chunk=int(r_cfg["fwd_chunk"]),
            fast=r_cfg["fast"],
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    renderer_bwd = (
        Renderer(
            mode=r_cfg["mode"],
            eps=r_cfg["eps"],
            drop=r_cfg["drop"],
            chunk=int(r_cfg["bwd_chunk"]),
            fast=r_cfg["fast"],
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    h = cfg["stages_hours"]
    lr = float(cfg["yd"]["lr"])
    lr_ref = float(cfg["yd"]["lr_refine"])

    # P0
    if (out / "p0/stage_done.json").exists():
        cr_cfg = read(out / "rubbing/accepted.json")
    else:
        cr_cfg = run_p0(cfg, kai, rb, renderer_fwd, device, out, smoke=args.smoke)
    dump(
        out / "ds/DS0.json",
        {
            "type": "fixed_enriched_v3_kai_sw1",
            "source": digest(Path(__file__).with_name("geometry.py")),
        },
    )
    dump(out / "ds/DSwide.json", protocol.WIDE)
    dump(
        out / "p0/validation_protocol.json",
        {
            "operators": ["v3", "holdout"],
            "seed": 8000,
            "real_seed": 9473,
            "glyph_split": "val",
            "controlled_contact": cr_cfg,
            "final_split": "test",
        },
    )

    # Shared init checkpoint for fair A vs B comparison
    init_pt = out / "yd" / "init_seed1.pt"
    if not init_pt.exists():
        torch.manual_seed(cfg["seed"])
        m0 = YDNet(
            tuple(cfg["yd"]["channels"]),
            attention=bool(cfg["yd"]["attention"]),
            use_grid=bool(cfg["yd"]["use_grid"]),
            grid_amp=float(cfg["yd"]["grid_amp"]),
            grid_size=int(cfg["yd"].get("grid_size", 4)),
        )
        _atomic_torch_save(init_pt, {"model": m0.state_dict(), "ema": m0.state_dict()})
        del m0

    # P1: B (DS0+DSwide + real) and A (pure real only)
    res_B = train_yd_arm(
        "B",
        cfg,
        kai,
        rb,
        renderer_fwd,
        renderer_bwd,
        cr_cfg,
        None,
        device,
        out,
        h["P1_B"],
        True,
        True,
        lr,
        init_pt,
        warmup_pair_minutes=20.0,
        smoke=args.smoke,
    )
    res_A = train_yd_arm(
        "A",
        cfg,
        kai,
        rb,
        renderer_fwd,
        renderer_bwd,
        cr_cfg,
        None,
        device,
        out,
        h["P1_A"],
        False,
        True,
        lr,
        init_pt,
        smoke=args.smoke,
    )

    torch.cuda.empty_cache()
    # P2: Critic calibration DS0 -> DS1 (independent single-char 256 synthesizer!)
    ds_r_cfg = cfg["ds"]
    renderer_ds = (
        Renderer(
            mode=r_cfg["mode"],
            eps=r_cfg["eps"],
            drop=r_cfg["drop"],
            chunk=int(r_cfg["fwd_chunk"]),
            fast=r_cfg["fast"],
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    ds1_state = run_p2_ds_calibration(
        cfg, kai, rb, renderer_ds, cr_cfg, device, out, smoke=args.smoke
    )
    del renderer_ds

    torch.cuda.empty_cache()
    # P3: C (DS1) vs B-cont (DS0) forked from exact B_base (B/final.pt)
    b_base = out / "yd" / "B" / "final.pt"

    def continuation(name, state):
        return train_yd_arm(
            name,
            cfg,
            kai,
            rb,
            renderer_fwd,
            renderer_bwd,
            cr_cfg,
            state,
            device,
            out,
            h["P3_C" if name == "C" else "P3_Bcont"],
            True,
            True,
            lr * 0.5,
            b_base,
            ood_rollback_baseline=res_B["final_val"]["ood"]["mae"],
            smoke=args.smoke,
        )

    res_C, res_Bc = p3_comparison(continuation, ds1_state)
    cv = res_C["final_val"] if res_C else None
    bv = res_Bc["final_val"]
    if (
        cv is not None
        and not res_C["rolled_back"]
        and cv["ood"]["mae"] < bv["ood"]["mae"]
        and cv["ood"]["multi_ink_mae_diff"] <= 1.05 * bv["ood"]["multi_ink_mae_diff"]
        and cv["real_val"]["real_obs_err"] <= 1.05 * bv["real_val"]["real_obs_err"]
    ):
        winner_name, winner_ds, pre_refine = (
            "C",
            ds1_state,
            out / "yd" / "C" / "final.pt",
        )
    else:
        winner_name, winner_ds, pre_refine = (
            "B-cont",
            None,
            out / "yd" / "B-cont" / "final.pt",
        )
    dump(out / "ds/DS1.json", winner_ds)
    dump(
        out / "ds/downstream.json",
        {
            "C_ran": cv is not None,
            "winner": winner_name,
            "review": "unreviewed" if cv is not None else "no candidate",
            "candidate_ood": cv["ood"] if cv else None,
            "baseline_ood": bv["ood"],
        },
    )
    print(f"[P3] Winner={winner_name}, C ran={cv is not None}", flush=True)

    # P4: C-joint (real>0) vs C-pair (real=0) forked from exact YD_pre_refine
    res_Cj = train_yd_arm(
        "C-joint",
        cfg,
        kai,
        rb,
        renderer_fwd,
        renderer_bwd,
        cr_cfg,
        winner_ds,
        device,
        out,
        h["P4_Cjoint"],
        True,
        True,
        lr_ref,
        pre_refine,
        ood_rollback_baseline=(cv if winner_ds else bv)["ood"]["mae"],
        smoke=args.smoke,
    )
    res_Cp = train_yd_arm(
        "C-pair",
        cfg,
        kai,
        rb,
        renderer_fwd,
        renderer_bwd,
        cr_cfg,
        winner_ds,
        device,
        out,
        h["P4_Cpair"],
        True,
        False,
        lr_ref,
        pre_refine,
        ood_rollback_baseline=(cv if winner_ds else bv)["ood"]["mae"],
        smoke=args.smoke,
    )

    if not res_Cj["rolled_back"] and protocol.prefer_joint(
        res_Cj["final_val"], res_Cp["final_val"]
    ):
        best_p4_ckpt, best_use_real = out / "yd" / "C-joint" / "final.pt", True
    else:
        best_p4_ckpt, best_use_real = out / "yd" / "C-pair" / "final.pt", False

    # P5: Final refinement with OOD >8% rollback guard
    base_ood = min(res_Cj["final_val"]["ood"]["mae"], res_Cp["final_val"]["ood"]["mae"])
    res_fin = train_yd_arm(
        "final_refine",
        cfg,
        kai,
        rb,
        renderer_fwd,
        renderer_bwd,
        cr_cfg,
        winner_ds,
        device,
        out,
        h["P5"],
        True,
        best_use_real,
        lr_ref,
        best_p4_ckpt,
        ood_rollback_baseline=base_ood,
        smoke=args.smoke,
    )

    # P6: Final frozen evaluation & REPORT.md
    final_dir = out / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = out / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    minimum = 0.0 if args.smoke else cfg["minimum_yd_hours"] * 3600
    if not args.smoke and (
        throughput.completed_seconds(out) < minimum
        or time.time() + 4.5 * 3600 < schedule["deadline"]
    ):
        second = copy.deepcopy(cfg)
        second["seed"] += 1
        torch.manual_seed(second["seed"])
        second_init = out / "yd/init_seed2.pt"
        if not second_init.exists():
            fresh = YDNet(
                tuple(cfg["yd"]["channels"]),
                attention=cfg["yd"]["attention"],
                use_grid=cfg["yd"]["use_grid"],
                grid_amp=float(cfg["yd"]["grid_amp"]),
                grid_size=int(cfg["yd"].get("grid_size", 4)),
            )
            _atomic_torch_save(second_init, {"ema": fresh.state_dict()})
        for name, paired in [("B2", True), ("A2", False)]:
            train_yd_arm(
                name,
                second,
                kai,
                rb,
                renderer_fwd,
                renderer_bwd,
                cr_cfg,
                None,
                device,
                out,
                1.5,
                paired,
                True,
                lr,
                second_init,
                warmup_pair_minutes=15,
            )
    trained = throughput.completed_seconds(out)
    dump(
        out / "training_time.json",
        {
            "required_seconds": minimum,
            "update_seconds": trained,
            "by_arm": {
                p.parent.name: read(p)["update_seconds"]
                for p in (out / "yd").glob("*/stage_done.json")
            },
        },
    )
    if trained < minimum:
        raise RuntimeError("YD update budget incomplete; refusing to freeze")
    dump(
        out / "progress.json",
        {"arm": "P6", "status": "freeze", "time": time.strftime("%F %T")},
    )
    weights = final_dir / "yd_ema.pt"
    candidates = [best_p4_ckpt]
    refine = out / "yd/final_refine"
    if not res_fin["rolled_back"]:
        candidates.extend(
            x for x in (refine / "final.pt", refine / "best_ood.pt") if x.exists()
        )

    def score(path):
        return torch.load(path, map_location="cpu", weights_only=True)["val"]["ood"][
            "mae"
        ]

    best_pt = min(candidates, key=score)
    if not (final_dir / "frozen.json").exists():
        best = torch.load(best_pt, map_location="cpu", weights_only=True)
        _atomic_torch_save(weights, {"ema": best["ema"], "config": cfg, "cr": cr_cfg})
        dump(final_dir / "ds_sampler.json", winner_ds or {"type": "DS0_fixed_v3"})
        dump(final_dir / "rubbing.json", cr_cfg)
        (final_dir / "config.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False), encoding="utf8"
        )
        dump(
            final_dir / "frozen.json",
            {
                "weights": digest(weights),
                "source": str(best_pt),
                "source_sha": digest(best_pt),
                "ds": digest(final_dir / "ds_sampler.json"),
                "rubbing": digest(final_dir / "rubbing.json"),
            },
        )
    if digest(weights) != read(final_dir / "frozen.json")["weights"]:
        raise RuntimeError("frozen checkpoint mismatch")
    m_fin = (
        YDNet(
            tuple(cfg["yd"]["channels"]),
            attention=cfg["yd"]["attention"],
            use_grid=cfg["yd"]["use_grid"],
            grid_amp=cfg["yd"]["grid_amp"],
            grid_size=int(cfg["yd"].get("grid_size", 4)),
            eta_defaults={"fixed_psf": cr_cfg["psf"], "fixed_gamma": cr_cfg["gamma"]},
        )
        .to(device)
        .eval()
    )
    m_fin.load_state_dict(
        torch.load(weights, map_location=device, weights_only=True)["ema"]
    )

    size = int(r_cfg["central_roi"])
    parent_sz = int(r_cfg["parent_crop"])
    scales = tuple(int(x) for x in r_cfg["scales"])
    native_scale = bool(r_cfg.get("native_scale", False))
    nv = 8 if args.smoke else 128
    ev_sim = evaluate_synth_split(
        m_fin,
        renderer_fwd,
        kai,
        cr_cfg,
        None,
        size,
        device,
        "v3",
        nv,
        scales,
        multi_ink_views=3,
        split="val" if args.smoke else "test",
        parent_size=parent_sz,
        native_scale=native_scale,
    )
    ev_ood = evaluate_synth_split(
        m_fin,
        renderer_fwd,
        kai,
        cr_cfg,
        None,
        size,
        device,
        "holdout",
        nv,
        scales,
        multi_ink_views=3,
        split="val" if args.smoke else "test",
        parent_size=parent_sz,
        native_scale=native_scale,
    )
    ev_ph = evaluate_phantom_suite(
        m_fin,
        renderer_fwd,
        cr_cfg,
        size,
        device,
        scales,
        parent_size=parent_sz,
        native_scale=native_scale,
    )
    ev_rval = evaluate_real_split(
        m_fin,
        renderer_bwd,
        rb,
        "val",
        size,
        parent_sz,
        device,
        out_gallery=eval_dir / "real_val_final.png",
        n_samples=8 if args.smoke else 64,
        gallery_rows=10,
        scales=scales,
        native_scale=native_scale,
    )
    ev_rtest = None
    ev490 = None
    if not args.smoke:
        test_file = eval_dir / "vol21.json"
        if not test_file.exists():
            dump(
                test_file,
                evaluate_real_split(
                    m_fin,
                    renderer_bwd,
                    rb,
                    "test",
                    size,
                    parent_sz,
                    device,
                    out_gallery=eval_dir / "real_test_vol21.png",
                    n_samples=512,
                    gallery_rows=10,
                    scales=scales,
                    native_scale=native_scale,
                ),
            )
        ev_rtest = read(test_file)
        ev490 = evaluate_real490_locked(out, m_fin, renderer_bwd, rb, device, scales)
    blind_panels(
        out,
        rb,
        m_fin,
        device,
        size,
        parent_sz,
        args.smoke,
        include_candidate=cv is not None,
        native_scale=native_scale,
    )
    arms = {
        x["arm"]: x
        for x in (res_A, res_B, res_Bc, res_C, res_Cj, res_Cp, res_fin)
        if x is not None
    }
    comparisons = {}
    for left, right in [("B", "A"), ("C", "B-cont"), ("C-joint", "C-pair")]:
        if left not in arms:
            continue
        x, y = [arms[k]["final_val"] for k in (left, right)]
        u, v = [z["real_val"]["page_mae"] for z in (x, y)]
        comparisons[left + " minus " + right] = {
            "OOD": protocol.bootstrap(np.subtract(x["ood"]["maes"], y["ood"]["maes"])),
            "real_observation": protocol.bootstrap(
                [u[i] - v[i] for i in sorted(u.keys() & v.keys())]
            ),
        }
    dump(eval_dir / "paired_bootstrap.json", comparisons)
    ds_status = (
        "破损域候选已进行 C 组对照，人工盲评尚未完成。"
        if cv
        else "没有可用的校准候选，未运行 C 组，仅保留 B-cont。"
    )
    test_note = (
        "Validation only"
        if args.smoke
        else f"Vol21 obs {ev_rtest['real_obs_err']:.4f}, real490 obs L1 {ev490['mean']:.4f}"
    )
    summary_all = {
        "A": res_A["final_val"],
        "B": res_B["final_val"],
        "B-cont": res_Bc["final_val"],
        "C": cv,
        "C-joint": res_Cj["final_val"],
        "C-pair": res_Cp["final_val"],
        "final_refine": res_fin["final_val"],
        "second_seed_short": {
            k: read(out / "yd" / k / "stage_done.json")
            for k in ("A2", "B2")
            if (out / "yd" / k / "stage_done.json").exists()
        },
        "matched_steps": {k: arms[k]["steps"] for k in arms},
        "winner_p3": winner_name,
        "best_use_real_p4": best_use_real,
        "final_eval": {
            "fixed_sim": ev_sim,
            "ood": ev_ood,
            "phantom": ev_ph,
            "real_val": ev_rval,
            "real_test_vol21": ev_rtest,
            "real490": ev490,
            "ds_status": ds_status,
        },
    }
    dump(eval_dir / "summary.json", summary_all)
    for arm_name, arm in arms.items():
        if arm["synth_seen"] == 0 and arm["real_seen"] == 0:
            raise RuntimeError(f"empty arm {arm_name}")

    candidate_row = (
        f"""| C（候选续训） | `{cv["v3"]["mae"]:.4f}` / `{cv["v3"]["normal_deg"]:.2f}°` | `{cv["ood"]["mae"]:.4f}` / `{cv["ood"]["normal_deg"]:.2f}°` | `{cv["phantom"]["mae"]:.4f}` | `{cv["real_val"]["real_obs_err"]:.4f}` |"""
        if cv
        else "| C（未运行） | — | — | — | — |"
    )
    report_md = f"""# YD-Net × DS V7.1 训练报告

- P3 后采用 `{winner_name}` 的权重。
- **P4 胜出损失**：`{"C-joint (含真实回渲染)" if best_use_real else "C-pair (纯合成配对)"}`（`C-joint` OOD={res_Cj["final_val"]["ood"]["mae"]:.4f} vs `C-pair` OOD={res_Cp["final_val"]["ood"]["mae"]:.4f}）

{ds_status}

## 三个核心因果对照

| 实验臂 | V3 `val` MAE / ° | OOD `holdout` MAE / ° | Phantom MAE | 真实 `val` obs err |
| :--- | :---: | :---: | :---: | :---: |
| A（纯真实） | `{res_A["final_val"]["v3"]["mae"]:.4f}` / `{res_A["final_val"]["v3"]["normal_deg"]:.2f}°` | `{res_A["final_val"]["ood"]["mae"]:.4f}` / `{res_A["final_val"]["ood"]["normal_deg"]:.2f}°` | `{res_A["final_val"]["phantom"]["mae"]:.4f}` | `{res_A["final_val"]["real_val"]["real_obs_err"]:.4f}` |
| B（DS0+真实） | `{res_B["final_val"]["v3"]["mae"]:.4f}` / `{res_B["final_val"]["v3"]["normal_deg"]:.2f}°` | `{res_B["final_val"]["ood"]["mae"]:.4f}` / `{res_B["final_val"]["ood"]["normal_deg"]:.2f}°` | `{res_B["final_val"]["phantom"]["mae"]:.4f}` | `{res_B["final_val"]["real_val"]["real_obs_err"]:.4f}` |
| B-cont（DS0 续训） | `{res_Bc["final_val"]["v3"]["mae"]:.4f}` / `{res_Bc["final_val"]["v3"]["normal_deg"]:.2f}°` | `{res_Bc["final_val"]["ood"]["mae"]:.4f}` / `{res_Bc["final_val"]["ood"]["normal_deg"]:.2f}°` | `{res_Bc["final_val"]["phantom"]["mae"]:.4f}` | `{res_Bc["final_val"]["real_val"]["real_obs_err"]:.4f}` |
{candidate_row}
| C-pair（纯合成） | `{res_Cp["final_val"]["v3"]["mae"]:.4f}` / `{res_Cp["final_val"]["v3"]["normal_deg"]:.2f}°` | `{res_Cp["final_val"]["ood"]["mae"]:.4f}` / `{res_Cp["final_val"]["ood"]["normal_deg"]:.2f}°` | `{res_Cp["final_val"]["phantom"]["mae"]:.4f}` | `{res_Cp["final_val"]["real_val"]["real_obs_err"]:.4f}` |
| C-joint（联合） | `{res_Cj["final_val"]["v3"]["mae"]:.4f}` / `{res_Cj["final_val"]["v3"]["normal_deg"]:.2f}°` | `{res_Cj["final_val"]["ood"]["mae"]:.4f}` / `{res_Cj["final_val"]["ood"]["normal_deg"]:.2f}°` | `{res_Cj["final_val"]["phantom"]["mae"]:.4f}` | `{res_Cj["final_val"]["real_val"]["real_obs_err"]:.4f}` |

## 最终模型评估
- 固定 V3（`n={nv}`）：MAE=`{ev_sim["mae"]:.4f}`（naive 反相灰度=`{ev_sim["naive_inv_gray_mae"]:.4f}`），法线=`{ev_sim["normal_deg"]:.2f}°`，多水墨差异=`{ev_sim.get("multi_ink_mae_diff", 0):.4f}`
- OOD `holdout`（`n={nv}`）：MAE=`{ev_ood["mae"]:.4f}`，法线=`{ev_ood["normal_deg"]:.2f}°`，多水墨差异=`{ev_ood.get("multi_ink_mae_diff", 0):.4f}`
- 非文字几何测试体（Phantom）：MAE=`{ev_ph["mae"]:.4f}`，纯墨斑假坑 MAE=`{ev_ph["pure_ink_spot_mae"]:.4f}`
- 真实 `val vol2` obs err=`{ev_rval["real_obs_err"]:.4f}`  {test_note}
"""
    (out / "REPORT.md").write_text(report_md, encoding="utf8")
    dump(
        out / "complete.json",
        {
            "elapsed_hours": (time.time() - schedule["epoch"]) / 3600,
            "yd_update_hours": trained / 3600,
            "smoke": args.smoke,
        },
    )
    signal.alarm(0)
    dump(out / "progress.json", {"arm": "P6", "status": "complete"})
    print("[P6] ALL PHASES COMPLETE -> REPORT.md saved.", flush=True)


if __name__ == "__main__":
    main()
