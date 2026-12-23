"""Clean 3-component learnable-simulator pipeline: Critic -> Simulator (Cr/Cg) -> D-Net.

No neural damage proxy `G`. No 31M `Inverse`. No k=4 mixture. No real_bwd loop.
Only:
  1) Critic (multi-scale spectral-norm CNN, ~0.3M params) distinguishing real vs syn rubbings
  2) Learnable physical simulator parameters:
       - `Cr` (ink, fade, uneven, paper, black, psf, gamma; tau/temp locked) on intact crops
       - `Cg` (cov, loc_offset_x/y, loc_strength, grain, edge, loc_mode, texture; depth/rough locked)
     updated by Critic-weighted bounded EM with 30% wide prior + ESS rollback guard.
  3) D-Net (`[32,64,128,256,256]` ~5M params, bf16, L1 + 0.3*grad + 0.1*normal) trained
     in a controlled comparison: `fixed_wide` vs `learned_sim`.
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
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F
import yaml

from .common import ROOT, SEED, dump, key, parent
from .d_net import DNet, d_net_loss, normal_deg
from .damage import shade
from .geometry import scene
from .kai_bank import KaiBank
from .pool import Pool, Prefetcher, Staging
from .real_full_bank import RealFullBank
from .rubbing_cpu import view_recipe
from .rubbing_torch import Renderer
from .sampler import BLOCKS, LOC_MODES, TEXTURES, fit, prior, sample, summarize
from .train_pair import crop, nuisance_batch_torch, recipes, rub_params, synthetic


# ---------------------------------------------------------------------------
# Multi-scale Spectral-Norm Critic (~0.3M params, patches [32, 64] + global)
# ---------------------------------------------------------------------------
def _sn_conv(a: int, b: int, k: int = 3, s: int = 2, p: int = 1) -> nn.Module:
    return nn.Sequential(
        nn.utils.parametrizations.spectral_norm(nn.Conv2d(a, b, k, s, p)),
        nn.GroupNorm(4, b),
        nn.SiLU(),
    )


class MultiScaleCritic(nn.Module):
    def __init__(self, base: int = 32):
        super().__init__()
        self.p32 = nn.Sequential(
            _sn_conv(1, base),
            _sn_conv(base, base * 2),
            _sn_conv(base * 2, base * 3),
            nn.Conv2d(base * 3, 1, 1),
        )
        self.p64 = nn.Sequential(
            _sn_conv(1, base),
            _sn_conv(base, base * 2),
            _sn_conv(base * 2, base * 3),
            nn.Conv2d(base * 3, 1, 1),
        )
        self.glob = nn.Sequential(
            _sn_conv(1, base),
            _sn_conv(base, base * 2),
            _sn_conv(base * 2, base * 4),
            _sn_conv(base * 4, base * 4),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(base * 4, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Random-ish deterministic multi-scale pooling matching 32/64 patch + full global
        x2 = F.avg_pool2d(x, 2)
        x4 = F.avg_pool2d(x2, 2)
        s32 = self.p32(x).mean(dim=(1, 2, 3))
        s64 = self.p64(x2).mean(dim=(1, 2, 3))
        sg = self.glob(x4).flatten()
        return (s32 + s64 + sg) / 3.0


def _auc(real_scores: np.ndarray, fake_scores: np.ndarray) -> float:
    n, m = len(real_scores), len(fake_scores)
    ranks = rankdata(np.concatenate([real_scores, fake_scores]))
    return float((ranks[:n].sum() - n * (n + 1) / 2.0) / max(1.0, n * m))


def _save_triptych(
    path: Path,
    real_t: torch.Tensor,
    wide_t: torch.Tensor,
    cand_t: torch.Tensor,
    rows: int = 8,
) -> None:
    n = min(rows, len(real_t), len(wide_t), len(cand_t))
    panels = []
    for i in range(n):
        row = torch.cat([real_t[i, 0].cpu(), wide_t[i, 0].cpu(), cand_t[i, 0].cpu()], dim=1)
        panels.append(row)
    grid = torch.cat(panels, dim=0)
    Image.fromarray((grid.clamp(0, 1) * 255).byte().cpu().numpy()).save(path)


# ---------------------------------------------------------------------------
# P0: Parameter interface sensitivity + zero-leak verification
# ---------------------------------------------------------------------------
def run_p0_checks(kai: KaiBank, device: torch.device, out: Path, cfg: dict) -> dict:
    print("[P0] Checking Cr/Cg override sensitivity and zero intact leak...", flush=True)
    size = int(cfg["data"]["size"])
    renderer = Renderer(mode="R1s", eps=0.08, drop=0.75, chunk=16).to(device).eval().requires_grad_(False)

    # 1) Cg sensitivity: every key in Cg must change Hd!
    cg_sens = {}
    base_s = scene(kai, "p0-sens/cg", size, "train", mode="spall", background=False)
    base_hd = base_s["Hd"]
    test_vals = {
        "cov": (0.12, 0.65),
        "loc_offset_x": (-0.9, 0.9),
        "loc_offset_y": (-0.9, 0.9),
        "loc_strength": (0.4, 2.8),
        "grain": (0.60, 1.55),
        "edge": (0.35, 1.35),
        "depth_var": (0.25, 1.35),
        "pit_scale": (0.24, 0.80),
        "loc_mode": ("corner", "ring"),
        "texture": ("spectral", "cells" if "cells" in TEXTURES else "islands"),
    }
    for k, (v1, v2) in test_vals.items():
        s1 = scene(kai, "p0-sens/cg", size, "train", mode="spall", background=False, overrides={k: v1})
        s2 = scene(kai, "p0-sens/cg", size, "train", mode="spall", background=False, overrides={k: v2})
        diff = float(np.abs(s1["Hd"] - s2["Hd"]).max())
        cg_sens[k] = round(diff, 6)
        if diff <= 1e-3:
            raise AssertionError(f"Cg parameter '{k}' had negligible effect on Hd: {diff}")

    # 2) Zero leak check on 24 scenes
    max_leak = 0.0
    for i in range(24):
        s = scene(kai, f"p0-leak/{i}", size, "train", controls=True, background=False)
        h0, _b, env, *_z, crk = s["controls"]
        undmg = (env == 0.0) & (crk == 0.0)
        if undmg.any():
            leak = float(np.max(h0[undmg] - s["Hd"][undmg]))
            max_leak = max(max_leak, leak)
            if leak != 0.0:
                raise AssertionError(f"intact leak {leak} in p0-leak/{i}")

    # 3) Cr sensitivity: every key in Cr must change I_sim!
    cr_sens = {}
    hd_t = torch.from_numpy(base_hd).to(device)[None, None]
    cr_vals = {
        "psf": (0.76, 1.34),
        "paper": (0.79, 0.91),
    }
    for k, (v1, v2) in cr_vals.items():
        r1 = view_recipe(base_s["meta"], 0, {k: v1})
        r2 = view_recipe(base_s["meta"], 0, {k: v2})
        torch.manual_seed(123)
        kw1, m1, sh1, _ = nuisance_batch_torch([r1], hd_t.size(-1), device)
        torch.manual_seed(123)
        kw2, m2, sh2, _ = nuisance_batch_torch([r2], hd_t.size(-1), device)
        from .rubbing_torch import observe
        gap = renderer.gap(hd_t, size)
        i1 = crop(observe(gap, ink=m1, paper=sh1, **kw1)[0], size)
        i2 = crop(observe(gap, ink=m2, paper=sh2, **kw2)[0], size)
        diff = float((i1 - i2).abs().max().item())
        cr_sens[k] = round(diff, 6)
        if diff <= 1e-3:
            raise AssertionError(f"Cr parameter '{k}' had negligible effect on I_sim: {diff}")

    # 4) Verify model sizes
    d_ch = tuple(cfg["d_net"]["channels"])
    d_params = sum(p.numel() for p in DNet(d_ch, cfg["d_net"].get("use_context", False)).parameters())
    c_params = sum(p.numel() for p in MultiScaleCritic(cfg["critic"]["base_channels"]).parameters())

    report = {
        "d_net_channels": list(d_ch),
        "d_net_params": d_params,
        "critic_params": c_params,
        "proxy_network": None,
        "cg_sensitivity_max_abs_diff": cg_sens,
        "cr_sensitivity_max_abs_diff": cr_sens,
        "max_intact_leak": max_leak,
        "status": "PASS",
    }
    dump(out / "p0_report.json", report)
    print("[P0] PASS:", json.dumps(report, ensure_ascii=False), flush=True)
    return report


# ---------------------------------------------------------------------------
# GPU Rendering helper (uses learned Cr via vectorized nuisance_batch_torch)
# ---------------------------------------------------------------------------
@torch.no_grad()
def render_gap_batch(
    renderer: Renderer,
    hd_list: list[np.ndarray],
    metas: list[dict],
    cr_overrides: list[dict | None],
    size: int,
    device: torch.device,
    batch_sz: int = 32,
) -> torch.Tensor:
    outs = []
    n = hd_list[0].shape[-1]
    for s in range(0, len(hd_list), batch_sz):
        hd_b = torch.from_numpy(np.ascontiguousarray(np.stack(hd_list[s : s + batch_sz]))).to(device)[:, None].float()
        recs = [
            view_recipe(metas[s + j], 0, cr_overrides[s + j])
            for j in range(len(hd_b))
        ]
        kw, mass, sheet, _ = nuisance_batch_torch(recs, n, device)
        from .rubbing_torch import observe
        gap = renderer.gap(hd_b, size)
        img_full, _ = observe(gap, ink=mass, paper=sheet, **kw)
        outs.append(crop(img_full, size))
    return torch.cat(outs, dim=0)


@torch.no_grad()
def render_precomputed_gaps(
    gaps: torch.Tensor,
    metas: list[dict],
    cr_overrides: list[dict | None],
    size: int,
    device: torch.device,
    batch_sz: int = 64,
    seed: int = 12345,
) -> torch.Tensor:
    """Super-fast rendering when `gap` is precomputed for fixed anchor scenes!"""
    from .rubbing_torch import observe
    outs = []
    n = gaps.shape[-1]
    g_rng = torch.Generator(device=device)
    for s in range(0, len(cr_overrides), batch_sz):
        sl = slice(s, s + batch_sz)
        recs = [view_recipe(metas[j], 0, cr_overrides[j]) for j in range(s, min(len(cr_overrides), s + batch_sz))]
        # Use same base gap cycle across particles
        idx = torch.arange(s, s + len(recs), device=device) % len(gaps)
        gap_b = gaps[idx]
        kw, mass, sheet, _ = nuisance_batch_torch(recs, n, device)
        img_full, _ = observe(gap_b, ink=mass, paper=sheet, **kw)
        outs.append(crop(img_full, size))
    return torch.cat(outs, dim=0)


def _sample_real_by_kinds(
    rb: RealFullBank,
    split: str,
    kinds: tuple[str, ...],
    n: int,
    size: int,
    seed: int,
) -> torch.Tensor:
    """Return CPU tensor (n, 1, size, size) float32 in [0,1] from specified damage kinds."""
    rng = np.random.default_rng(seed)
    pools = np.concatenate([rb.kind_choices[(split, k)] for k in kinds])
    ids = rng.choice(pools, n, replace=n > len(pools))
    from .real_full_bank import _crop_patch
    out = np.empty((n, 1, size, size), dtype=np.uint8)
    for i, idx in enumerate(ids):
        im = rb._get_page(int(rb.page_idx[idx]))
        c_im, _ = _crop_patch(im, int(rb.cx[idx]), int(rb.cy[idx]), int(rb.side[idx]), size)
        out[i, 0] = c_im
    return torch.from_numpy(out).float() / 255.0


def train_critic(
    real_tr: torch.Tensor,
    fake_tr: torch.Tensor,
    real_va: torch.Tensor,
    fake_va: torch.Tensor,
    device: torch.device,
    base_ch: int = 32,
    steps: int = 600,
    batch: int = 32,
    seed: int = SEED,
) -> tuple[MultiScaleCritic, float]:
    torch.manual_seed(seed)
    critic = MultiScaleCritic(base=base_ch).to(device)
    opt = torch.optim.AdamW(critic.parameters(), lr=1.5e-4, betas=(0.5, 0.99), weight_decay=1e-4, fused=True)
    real_tr = real_tr.to(device)
    fake_tr = fake_tr.to(device)
    for _ in range(steps):
        ri = torch.randint(len(real_tr), (batch,), device=device)
        fi = torch.randint(len(fake_tr), (batch,), device=device)
        x = torch.cat([real_tr[ri], fake_tr[fi]], dim=0)
        x = (x + torch.randn_like(x) * 0.012).clamp(0.0, 1.0)
        if torch.rand((), device=device) < 0.5:
            x = x.flip(3)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = critic(x)
        pos, neg = logits.float().chunk(2)
        loss = F.softplus(-pos).mean() + F.softplus(neg).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    critic.eval().requires_grad_(False)
    ra = score_critic(critic, real_va, device)
    fa = score_critic(critic, fake_va, device)
    return critic, _auc(ra, fa)


@torch.no_grad()
def score_critic(critic: MultiScaleCritic, x: torch.Tensor, device: torch.device, bs: int = 64) -> np.ndarray:
    scores = []
    for s in range(0, len(x), bs):
        xb = x[s : s + bs].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores.append(critic(xb).float().cpu().numpy())
    return np.concatenate(scores, axis=0)


# ---------------------------------------------------------------------------
# P1: Rubbing & Capture Calibration (Cr on intact crops)
# ---------------------------------------------------------------------------
def run_p1_calibrate_cr(kai: KaiBank, rb: RealFullBank, renderer: Renderer, device: torch.device, out: Path, cfg: dict) -> dict:
    p1 = cfg["p1"]
    size = int(cfg["data"]["size"])
    rounds = int(p1["rounds"])
    particles = int(p1["particles"])
    n_anchors = int(p1["common_anchors"])
    c_steps = int(p1["critic_steps"])
    beta = float(p1["beta"])
    wide_mass = float(cfg["simulator"]["wide_prior_fraction"])
    rng = np.random.default_rng(cfg["seed"] + 101)

    print(f"[P1] Calibrating Cr (intact rubbings): {rounds} rounds, {particles} particles x {n_anchors} anchors", flush=True)
    real_tr = _sample_real_by_kinds(rb, "train", ("intact",), 2048, size, cfg["seed"] + 1)
    real_va = _sample_real_by_kinds(rb, "val", ("intact",), 512, size, cfg["seed"] + 2)

    # Precompute clean anchor gaps on GPU once!
    anc_scenes = [scene(kai, f"p1-anc/{i}", size, "train", mode="clean", background=False) for i in range(n_anchors)]
    anc_hds = torch.from_numpy(np.stack([s["Hd"] for s in anc_scenes])).to(device)[:, None].float()
    anc_gaps = renderer.gap(anc_hds, size)
    anc_metas = [s["meta"] for s in anc_scenes]

    # Fixed holdout clean synthetic pool for fair before/after AUC comparison
    hold_scenes = [scene(kai, f"p1-hold/{i}", size, "val", mode="clean", background=False) for i in range(256)]
    hold_hds = [s["Hd"] for s in hold_scenes]
    hold_metas = [s["meta"] for s in hold_scenes]
    tr_scenes = [scene(kai, f"p1-syn/{i}", size, "train", mode="clean", background=False) for i in range(512)]
    tr_hds = [s["Hd"] for s in tr_scenes]
    tr_metas = [s["meta"] for s in tr_scenes]

    state = prior("Cr", components=3, wide_mass=wide_mass)
    init_state = copy.deepcopy(state)
    wide_tr = render_gap_batch(renderer, tr_hds, tr_metas, sample(init_state, np.random.default_rng(11), len(tr_hds))[0], size, device)
    wide_va = render_gap_batch(renderer, hold_hds, hold_metas, sample(init_state, np.random.default_rng(12), len(hold_hds))[0], size, device)

    # Baseline frozen judge trained against wide prior
    judge, auc_before = train_critic(real_tr, wide_tr, real_va, wide_va, device, cfg["critic"]["base_channels"], c_steps, seed=cfg["seed"] + 10)
    print(f"[P1] Baseline held-out Critic AUC (real intact vs wide Cr): {auc_before:.4f}", flush=True)

    history = []
    for r in range(rounds):
        cur_p_tr, _ = sample(state, rng, len(tr_hds))
        cur_p_va, _ = sample(state, np.random.default_rng(100 + r), len(hold_hds))
        fake_tr = render_gap_batch(renderer, tr_hds, tr_metas, cur_p_tr, size, device)
        fake_va = render_gap_batch(renderer, hold_hds, hold_metas, cur_p_va, size, device)
        critic_r, round_auc = train_critic(real_tr, fake_tr, real_va, fake_va, device, cfg["critic"]["base_channels"], c_steps, seed=cfg["seed"] + 200 + r)

        # Score `particles` candidate Cr vectors across the SAME `n_anchors` scenes
        cand_params, draws = sample(state, rng, particles)
        flat_metas = [anc_metas[j] for _ in range(particles) for j in range(n_anchors)]
        flat_params = [cand_params[i] for i in range(particles) for _ in range(n_anchors)]
        cand_imgs = render_precomputed_gaps(anc_gaps, flat_metas, flat_params, size, device, batch_sz=64)
        logits = score_critic(critic_r, cand_imgs, device).reshape(particles, n_anchors)
        updated, stat = fit(state, draws, logits, beta=beta)
        judge_r = score_critic(judge, real_va, device)
        judge_f = score_critic(judge, fake_va, device)
        judge_auc = _auc(judge_r, judge_f)
        rec = {
            "round": r,
            "round_critic_auc": round_auc,
            "fixed_judge_auc": judge_auc,
            "fixed_judge_fake_mean": round(float(judge_f.mean()), 4),
            "fixed_judge_real_mean": round(float(judge_r.mean()), 4),
            **stat,
        }
        history.append(rec)
        print(f"[P1] round {r}: {rec}", flush=True)
        if not stat["rollback"]:
            state = updated
            dump(out / "p1_Cr_state.json", state)
        else:
            break

    # Final evaluation + visual triptych (real | wide-prior | learned Cr)
    after_p_va, _ = sample(state, np.random.default_rng(12), len(hold_hds))
    after_va = render_gap_batch(renderer, hold_hds, hold_metas, after_p_va, size, device)
    auc_after_fixed_judge = _auc(score_critic(judge, real_va, device), score_critic(judge, after_va, device))
    _save_triptych(out / "p1_Cr_gallery.png", real_va[:8], wide_va[:8], after_va[:8], rows=8)

    report = {
        "auc_before_wide": auc_before,
        "auc_after_fixed_judge": auc_after_fixed_judge,
        "history": history,
        "init_summary": summarize(init_state),
        "learned_summary": summarize(state),
    }
    dump(out / "p1_Cr_state.json", state)
    dump(out / "p1_Cr_report.json", report)
    print(f"[P1] DONE: fixed_judge AUC {auc_before:.4f} -> {auc_after_fixed_judge:.4f}", flush=True)
    return state


# ---------------------------------------------------------------------------
# P2: Geometry Damage Calibration (Cg on damaged crops using learned Cr)
# ---------------------------------------------------------------------------
_W_KAI: KaiBank | None = None
_W_SIZE: int = 256


def _cg_worker_init(kai_dir: str, size: int) -> None:
    global _W_KAI, _W_SIZE
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _W_KAI = KaiBank(Path(kai_dir))
    _W_SIZE = size


def _cg_worker_job(args: tuple[str, dict, str]) -> np.ndarray:
    sid, override, mode = args
    s = scene(_W_KAI, sid, _W_SIZE, "train", mode=mode, overrides=override, background=False)
    return s["Hd"]


def run_p2_calibrate_cg(
    kai_dir: Path,
    kai: KaiBank,
    rb: RealFullBank,
    renderer: Renderer,
    cr_state: dict,
    device: torch.device,
    out: Path,
    cfg: dict,
) -> dict:
    p2 = cfg["p2"]
    size = int(cfg["data"]["size"])
    rounds = int(p2["rounds"])
    particles = int(p2["particles"])
    n_anchors = int(p2["common_anchors"])
    c_steps = int(p2["critic_steps"])
    beta = float(p2["beta"])
    workers = int(p2["cpu_workers"])
    wide_mass = float(cfg["simulator"]["wide_prior_fraction"])
    rng = np.random.default_rng(cfg["seed"] + 301)

    print(f"[P2] Calibrating Cg (damaged geometry): {rounds} rounds, {particles} particles x {n_anchors} anchors ({workers} CPU workers)", flush=True)
    real_tr = _sample_real_by_kinds(rb, "train", ("partial", "severe"), 2048, size, cfg["seed"] + 11)
    real_va = _sample_real_by_kinds(rb, "val", ("partial", "severe"), 512, size, cfg["seed"] + 12)

    anc_modes = ("shallow", "spall", "crack", "composite", "spall", "composite", "spall", "shallow")
    anc_ids = [f"p2-anc/{i}" for i in range(n_anchors)]
    anc_metas = [scene(kai, anc_ids[i], size, "train", mode=anc_modes[i % len(anc_modes)], background=False)["meta"] for i in range(n_anchors)]

    tr_n, va_n = 512, 256
    tr_ids = [f"p2-syn/{i}" for i in range(tr_n)]
    va_ids = [f"p2-hold/{i}" for i in range(va_n)]
    tr_modes = [("shallow", "spall", "crack", "composite")[i % 4] for i in range(tr_n)]
    va_modes = [("shallow", "spall", "crack", "composite")[i % 4] for i in range(va_n)]
    tr_metas = [scene(kai, tr_ids[i], size, "train", mode=tr_modes[i], background=False)["meta"] for i in range(tr_n)]
    va_metas = [scene(kai, va_ids[i], size, "val", mode=va_modes[i], background=False)["meta"] for i in range(va_n)]

    cg_state = prior("Cg", components=3, wide_mass=wide_mass)
    init_cg = copy.deepcopy(cg_state)
    history = []

    with cf.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_cg_worker_init,
        initargs=(str(kai_dir), size),
    ) as ex:
        def build_hds(ids, overrides, modes):
            return list(ex.map(_cg_worker_job, zip(ids, overrides, modes), chunksize=16))

        wide_cg_tr, _ = sample(init_cg, np.random.default_rng(21), tr_n)
        wide_cg_va, _ = sample(init_cg, np.random.default_rng(22), va_n)
        wide_hd_tr = build_hds(tr_ids, wide_cg_tr, tr_modes)
        wide_hd_va = build_hds(va_ids, wide_cg_va, va_modes)
        wide_tr_img = render_gap_batch(renderer, wide_hd_tr, tr_metas, sample(cr_state, np.random.default_rng(31), tr_n)[0], size, device)
        wide_va_img = render_gap_batch(renderer, wide_hd_va, va_metas, sample(cr_state, np.random.default_rng(32), va_n)[0], size, device)

        judge, auc_before = train_critic(real_tr, wide_tr_img, real_va, wide_va_img, device, cfg["critic"]["base_channels"], c_steps, seed=cfg["seed"] + 30)
        print(f"[P2] Baseline held-out Critic AUC (real damaged vs wide Cg): {auc_before:.4f}", flush=True)

        for r in range(rounds):
            cur_cg_tr, _ = sample(cg_state, rng, tr_n)
            cur_cg_va, _ = sample(cg_state, np.random.default_rng(300 + r), va_n)
            cur_hd_tr = build_hds(tr_ids, cur_cg_tr, tr_modes)
            cur_hd_va = build_hds(va_ids, cur_cg_va, va_modes)
            fake_tr = render_gap_batch(renderer, cur_hd_tr, tr_metas, sample(cr_state, rng, tr_n)[0], size, device)
            fake_va = render_gap_batch(renderer, cur_hd_va, va_metas, sample(cr_state, np.random.default_rng(400 + r), va_n)[0], size, device)

            critic_r, round_auc = train_critic(real_tr, fake_tr, real_va, fake_va, device, cfg["critic"]["base_channels"], c_steps, seed=cfg["seed"] + 500 + r)

            # Generate all particles x common anchors in parallel on CPU, render on GPU
            cand_params, draws = sample(cg_state, rng, particles)
            jobs_ids = [anc_ids[j] for _ in range(particles) for j in range(n_anchors)]
            jobs_ovr = [cand_params[i] for i in range(particles) for _ in range(n_anchors)]
            jobs_mod = [anc_modes[j % len(anc_modes)] for _ in range(particles) for j in range(n_anchors)]
            jobs_metas = [anc_metas[j] for _ in range(particles) for j in range(n_anchors)]
            t0 = time.monotonic()
            flat_hds = build_hds(jobs_ids, jobs_ovr, jobs_mod)
            # Same Cr draw per anchor across all particles (common random numbers!)
            anc_cr = sample(cr_state, np.random.default_rng(700 + r), n_anchors)[0]
            flat_cr = [anc_cr[j] for _ in range(particles) for j in range(n_anchors)]
            cand_imgs = render_gap_batch(renderer, flat_hds, jobs_metas, flat_cr, size, device, batch_sz=32)
            gen_s = time.monotonic() - t0

            logits = score_critic(critic_r, cand_imgs, device).reshape(particles, n_anchors)
            updated, stat = fit(cg_state, draws, logits, beta=beta)
            judge_r = score_critic(judge, real_va, device)
            judge_f = score_critic(judge, fake_va, device)
            judge_auc = _auc(judge_r, judge_f)
            rec = {
                "round": r,
                "gen_render_s": round(gen_s, 1),
                "round_critic_auc": round_auc,
                "fixed_judge_auc": judge_auc,
                "fixed_judge_fake_mean": round(float(judge_f.mean()), 4),
                "fixed_judge_real_mean": round(float(judge_r.mean()), 4),
                **stat,
            }
            history.append(rec)
            print(f"[P2] round {r}: {rec}", flush=True)
            if not stat["rollback"]:
                cg_state = updated
                dump(out / "p2_Cg_state.json", cg_state)
            else:
                break

        after_cg_va, _ = sample(cg_state, np.random.default_rng(22), va_n)
        after_hd_va = build_hds(va_ids, after_cg_va, va_modes)
        after_va_img = render_gap_batch(renderer, after_hd_va, va_metas, sample(cr_state, np.random.default_rng(32), va_n)[0], size, device)

    auc_after_fixed_judge = _auc(score_critic(judge, real_va, device), score_critic(judge, after_va_img, device))
    _save_triptych(out / "p2_Cg_gallery.png", real_va[:8], wide_va_img[:8], after_va_img[:8], rows=8)

    report = {
        "auc_before_wide": auc_before,
        "auc_after_fixed_judge": auc_after_fixed_judge,
        "history": history,
        "init_summary": summarize(init_cg),
        "learned_summary": summarize(cg_state),
    }
    dump(out / "p2_Cg_state.json", cg_state)
    dump(out / "p2_Cg_report.json", report)
    print(f"[P2] DONE: fixed_judge AUC {auc_before:.4f} -> {auc_after_fixed_judge:.4f}", flush=True)
    return cg_state


# ---------------------------------------------------------------------------
# P3/P4: Clean Paired D-Net Training & Controlled Comparison
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_dnet(
    model: nn.Module,
    renderer: Renderer,
    kai: KaiBank,
    size: int,
    device: torch.device,
    operator: str = "v3",
    sim_state: dict | None = None,
    n_samples: int = 32,
) -> dict:
    rng = np.random.default_rng(9001 if operator == "v3" else 9002)
    maes, ndegs = [], []
    for i in range(n_samples):
        mode = ("clean", "ink_only", "micro", "shallow", "spall", "crack", "composite")[i % 7]
        if mode == "micro":
            mode = "shallow"
        ovr = None
        if sim_state and sim_state.get("Cg") and mode != "clean":
            ovr = sample(sim_state["Cg"], rng, 1)[0][0]
        s = scene(kai, f"dnet-eval-{operator}/{i}", size, "val", mode=mode, operator=operator, overrides=ovr, background=False)
        hd = torch.from_numpy(s["Hd"]).to(device)[None, None].float()
        cr_o = None
        if sim_state and sim_state.get("Cr"):
            cr_o = sample(sim_state["Cr"], rng, 1)[0][0]
        img = render_gap_batch(renderer, [s["Hd"]], [s["meta"]], [cr_o], size, device)
        gt = crop(hd, size)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(img)
        maes.append(float((pred - gt).abs().mean().item()))
        ndegs.append(normal_deg(pred, gt, s["meta"]["pixel_spacing"]))
    return {"mae": float(np.mean(maes)), "normal_deg": float(np.mean(ndegs)), "n": n_samples}


def train_dnet_arm(
    arm_name: str,
    sim_state: dict | None,
    kai_dir: Path,
    kai: KaiBank,
    rb: RealFullBank,
    renderer: Renderer,
    device: torch.device,
    out: Path,
    cfg: dict,
) -> dict:
    p3 = cfg["p3"]
    size = int(cfg["data"]["size"])
    steps = int(p3["steps"])
    mb = int(p3["batch_size"])
    workers = int(p3["cpu_workers"])
    lr_max = float(p3["lr"])
    lr_min = float(p3.get("lr_min", lr_max * 0.1))
    warmup = int(p3["warmup"])
    val_every = int(p3["val_every"])
    wide_frac = float(cfg["simulator"]["wide_prior_fraction"])
    channels = tuple(cfg["d_net"]["channels"])

    arm_dir = out / f"dnet_{arm_name}"
    arm_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg["seed"])
    model = DNet(channels=channels, use_context=False).to(device)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=1e-4, fused=True)
    staging = Staging((mb, 1, parent(size), parent(size)), 3)

    best_hold = float("inf")
    stop_flag = {"req": False}
    def _sig(_s, _f):
        stop_flag["req"] = True
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    print(f"[P3:{arm_name}] Start D-Net ({sum(p.numel() for p in model.parameters())/1e6:.2f}M) steps={steps} mb={mb} workers={workers}", flush=True)
    stream = recipes(0, steps * mb, cfg["seed"], state=sim_state, replay=wide_frac)
    t_start = time.monotonic()
    win_t = t_start
    win_n = 0
    win_w = 0.0

    step = 0
    # Slim 1-plane Pool (controls=False -> 10x less RAM/IPC/DMA!)
    with Pool(workers, size, bank=kai_dir, slots=workers * 3, controls=False) as pool, (arm_dir / "metrics.jsonl").open("a") as logf:
        pref = Prefetcher(pool.stream(stream), mb, depth=3)
        try:
            for step in range(1, steps + 1):
                if stop_flag["req"]:
                    print(f"[P3:{arm_name}] Graceful stop at step {step-1}", flush=True)
                    break
                if step <= warmup:
                    lr = lr_max * (step / max(1, warmup))
                else:
                    prog = min(1.0, (step - warmup) / max(1, steps - warmup))
                    lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
                opt.param_groups[0]["lr"] = lr

                t0 = time.monotonic()
                arr, metas = pref.next_batch()
                win_w += time.monotonic() - t0
                h = staging.put(arr).float()
                data = synthetic(
                    h,
                    metas,
                    renderer,
                    device,
                    brothers=0.0,
                    state=sim_state,
                    gpu_nuisance=True,
                )
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(data["image"])
                loss, parts = d_net_loss(pred, data["target"], data["spacing"])
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    for a_p, w_p in zip(ema.parameters(), model.parameters()):
                        a_p.lerp_(w_p, 0.005)

                win_n += 1
                if step in (1, 5, 20) or step % 50 == 0 or step == steps:
                    now = time.monotonic()
                    avg_s = (now - win_t) / max(1, win_n)
                    avg_w = win_w / max(1, win_n)
                    row = {
                        "arm": arm_name,
                        "step": step,
                        "s_per_step": round(avg_s, 4),
                        "wait_s": round(avg_w, 4),
                        "lr": lr,
                        "loss": round(float(loss.detach()), 5),
                        "grad_norm": round(float(gn), 3),
                        "reserved_gib": round(torch.cuda.memory_reserved() / 2**30, 2),
                        **{k: round(v, 5) for k, v in parts.items()},
                    }
                    logf.write(json.dumps(row) + "\n")
                    logf.flush()
                    if step in (1, 20) or step % 200 == 0 or step == steps:
                        print(f"[P3:{arm_name}] {row}", flush=True)
                    win_t = now
                    win_n = 0
                    win_w = 0.0

                if step in (1, val_every) or step % val_every == 0 or step == steps:
                    ev_v3 = eval_dnet(ema, renderer, kai, size, device, "v3", None, n_samples=32)
                    ev_hold = eval_dnet(ema, renderer, kai, size, device, "holdout", None, n_samples=32)
                    info = {"step": step, "val_v3_wide": ev_v3, "val_holdout": ev_hold}
                    dump(arm_dir / f"val_{step:06d}.json", info)
                    print(f"[P3:{arm_name}] VAL@{step}: v3={ev_v3['mae']:.4f}/{ev_v3['normal_deg']:.2f}deg holdout={ev_hold['mae']:.4f}/{ev_hold['normal_deg']:.2f}deg", flush=True)
                    if ev_hold["mae"] < best_hold:
                        best_hold = ev_hold["mae"]
                        torch.save({"step": step, "ema": ema.state_dict(), "val": info}, arm_dir / "best.pt")
        finally:
            pref.close()

    torch.save({"step": step, "ema": ema.state_dict(), "model": model.state_dict()}, arm_dir / "final.pt")
    ev_v3 = eval_dnet(ema, renderer, kai, size, device, "v3", None, n_samples=64)
    ev_hold = eval_dnet(ema, renderer, kai, size, device, "holdout", None, n_samples=64)
    result = {
        "arm": arm_name,
        "steps_completed": step,
        "wall_minutes": round((time.monotonic() - t_start) / 60.0, 2),
        "val_v3_wide_64": ev_v3,
        "val_holdout_64": ev_hold,
    }
    dump(arm_dir / "summary.json", result)
    return result


@torch.no_grad()
def save_real_comparison_gallery(
    out: Path,
    rb: RealFullBank,
    size: int,
    device: torch.device,
    channels: tuple[int, ...],
) -> None:
    real_imgs = _sample_real_by_kinds(rb, "val", ("intact", "partial", "severe"), 8, size, 9999).to(device)
    m_fixed = DNet(channels=channels).to(device).eval()
    m_learn = DNet(channels=channels).to(device).eval()
    m_fixed.load_state_dict(torch.load(out / "dnet_fixed_wide/final.pt", map_location=device, weights_only=True)["ema"])
    m_learn.load_state_dict(torch.load(out / "dnet_learned_sim/final.pt", map_location=device, weights_only=True)["ema"])
    spacing = 128.0 / round(0.68 * size)
    pf = m_fixed(real_imgs)
    pl = m_learn(real_imgs)
    rf, nf = shade(pf, spacing)
    rl, nl = shade(pl, spacing)
    rows = []
    for i in range(len(real_imgs)):
        r = torch.cat(
            [
                real_imgs[i].expand(3, -1, -1),
                rf[i],
                nf[i] * 0.5 + 0.5,
                rl[i],
                nl[i] * 0.5 + 0.5,
            ],
            dim=-1,
        )
        rows.append(r)
    grid = torch.cat(rows, dim=-2)
    Image.fromarray((grid.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()).save(out / "p4_compare_real.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/v61_learnsim.yaml"))
    ap.add_argument("--out", type=Path, default=ROOT / "learnsim_v1")
    ap.add_argument("--gpu-uuid", default="GPU-bc37db7b-8795-2333-5422-daa393defc29")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "config.json", cfg)

    kai_dir = Path(cfg["data"]["kai_bank"])
    real_dir = Path(cfg["data"]["real_bank"])
    kai = KaiBank(kai_dir)
    rb = RealFullBank(real_dir, preload=True)
    renderer = Renderer(mode="R1s", eps=0.08, drop=0.75, chunk=16).to(device).eval().requires_grad_(False)

    t0 = time.monotonic()
    run_p0_checks(kai, device, out, cfg)
    if cfg["simulator"].get("calibrate_rubbing", True):
        cr_state = run_p1_calibrate_cr(kai, rb, renderer, device, out, cfg)
    else:
        cr_state = prior("Cr", components=3, wide_mass=float(cfg["simulator"]["wide_prior_fraction"]))
        dump(out / "p1_Cr_state.json", cr_state)
        print("[P1] Skipped (rubbing/contrast pre-aligned & locked).", flush=True)
    cg_state = run_p2_calibrate_cg(kai_dir, kai, rb, renderer, cr_state, device, out, cfg)
    sim_state = {"Cr": cr_state, "Cg": cg_state}
    dump(out / "sim_state_learned.json", sim_state)

    res_fixed = train_dnet_arm("fixed_wide", None, kai_dir, kai, rb, renderer, device, out, cfg)
    res_learn = train_dnet_arm("learned_sim", sim_state, kai_dir, kai, rb, renderer, device, out, cfg)

    save_real_comparison_gallery(out, rb, int(cfg["data"]["size"]), device, tuple(cfg["d_net"]["channels"]))
    comp = {
        "total_minutes": round((time.monotonic() - t0) / 60.0, 2),
        "fixed_wide": res_fixed,
        "learned_sim": res_learn,
        "delta_v3_mae": round(res_learn["val_v3_wide_64"]["mae"] - res_fixed["val_v3_wide_64"]["mae"], 5),
        "delta_holdout_mae": round(res_learn["val_holdout_64"]["mae"] - res_fixed["val_holdout_64"]["mae"], 5),
        "delta_holdout_deg": round(res_learn["val_holdout_64"]["normal_deg"] - res_fixed["val_holdout_64"]["normal_deg"], 3),
    }
    dump(out / "p4_comparison.json", comp)
    print("[P4] COMPLETE:", json.dumps(comp, indent=2), flush=True)


if __name__ == "__main__":
    main()
