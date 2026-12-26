"""Phase-1 24H (4090 GPU 0): Unified YD x DS x Parametric-Renderer Controlled Runner.

Short-run screening protocol. See docs/exp/phase1-progress.md for differences from the plan.
  - Fixed SHA-256 verified split: 106 DS proposal pages, 10 Qwen dev pages, 946 YD update pages, 38 val2 pages
  - Support radii (3, 9, 17) with a replicated 48px halo around a 512px crop.
  - Starts every arm from the exact same frozen P5 `final/yd_ema.pt` (sha256: 16e4afea...)
  - Arms:
      J0        : DS0 + R1s legacy frozen
      J1P       : DS0 + P3 frozen (bridge + local_tau + mod_blur psf=0.75/sig=0.55)
      J1L       : DS0 + L0 frozen (bridge + local_tau + strong psf=0.60/sig=0.44 + tone)
      J2        : static H1 (50% of med/severe samples, 60/25/15) + winner R
      J3        : online DS minimizing structure distance only (no YD error feedback)
      J4        : online DS maximizing current EMA paired depth error among trusted structure candidates
      J4-static : fixed mean of J4's actual training mixture probs across all rounds
      J5        : replays J4 mixture + 50-step frozen-YD 7-scalar physics calibration per round
      J6        : online DS (like J4) + 50-step frozen-YD 7-scalar physics calibration per round
  - Also supports `--mode smoke100` (all §2.6 invariants) and `--steps 12000` paired long runs!

Evaluates every 1k steps on:
  - 32 examples per synthetic probe. The "ood" key is FBM/jagged, also used in H1 training.
  - Fixed reference-R real val2 obs L1 (38 random crops) + real_corr(Y, D) + eta_edge_touch
  - Frozen O1 damaged/severe OCR on the first 12 val2 pages with approximate feature maps.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

PKG_ROOT = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg")
DATA_ROOT = Path("/root/Workspace/phase1_24h_data")
for p in (str(PKG_ROOT), "/root/Workspace/3D-Lookup", str(DATA_ROOT / "ocr_frozen")):
    if p not in sys.path:
        sys.path.insert(0, p)

import types
if "benchmarks.stele_joint_eval.degradation_sim.simulator_v3" not in sys.modules:
    for _mod in (
        "benchmarks",
        "benchmarks.stele_joint_eval",
        "benchmarks.stele_joint_eval.degradation_sim",
        "benchmarks.stele_joint_eval.degradation_sim.simulator_v3",
    ):
        sys.modules.setdefault(_mod, types.ModuleType(_mod))
    class _Meta(type):
        def __getattr__(cls, _n):
            return None

    class _Stub(metaclass=_Meta):
        pass
    sys.modules["benchmarks.stele_joint_eval.degradation_sim.simulator_v3"].FractureFloorScene = _Stub
    sys.modules["benchmarks.stele_joint_eval.degradation_sim.simulator_v3"]._field = None

from stele_train.rubbing_torch import separable_close
from stele_train.yd_net import YDNet
import stele3d_ocr as s3o

EXPECTED_YD_SHA = "16e4afea61546c1d10afc44d06963f88e2269f4da38b0d980b0cfb878e2409ae"
SCALES_NATIVE = (3, 9, 17)
PARENT_SZ = 608
ROI_SZ = 512
PAD_SZ = (PARENT_SZ - ROI_SZ) // 2  # 48 px (>= 2*17+7=41)
FAMILIES = ("fbm_v42", "jagged_oval", "smooth")
H1_INIT = (0.60, 0.25, 0.15)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Parametric Deterministic R1s Renderer (EXPLICIT scales=(3, 9, 17)!)
# ---------------------------------------------------------------------------
def _gauss_1d(x: torch.Tensor, sigma: float | torch.Tensor, r: int = 3) -> torch.Tensor:
    dev, dt = x.device, x.dtype
    axis = torch.arange(-r, r + 1, device=dev, dtype=dt)
    sig = torch.as_tensor(sigma, device=dev, dtype=dt).clamp_min(0.15)
    k = torch.softmax(-0.5 * (axis / sig) ** 2, dim=0)
    k_h = k.view(1, 1, 1, -1)
    k_v = k.view(1, 1, -1, 1)
    y = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k_h)
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k_v)


class ParametricR1sNative(nn.Module):
    """Deterministic R1s renderer with explicit native radii (3,9,17) & 7/11 physical params."""

    def __init__(self, cr: dict, preset: str = "J0", scales=SCALES_NATIVE):
        super().__init__()
        self.scales = tuple(int(r) for r in scales)
        self.eps = 0.08
        self.tau0 = float(cr["tau"])
        self.temp0 = float(cr["temp"])
        self.psf0 = float(cr["psf"])
        self.gamma0 = float(cr["gamma"])
        # 7 calibratable analytic parameters (J5/J6)
        self.scale_logits = nn.Parameter(torch.zeros(3))
        self.drop_u = nn.Parameter(torch.tensor(0.0))
        self.c_depth = nn.Parameter(torch.tensor(0.0))
        self.c_slope = nn.Parameter(torch.tensor(0.0))
        self.c_gap2 = nn.Parameter(torch.tensor(0.0))
        # Fixed per-preset constants (tau/temp/psf/gamma/sigma_ink/alpha_ink)
        self.tau_val = self.tau0
        self.temp_val = self.temp0
        self.psf_val = self.psf0
        self.gamma_val = self.gamma0
        self.sig_ink_val = 0.70
        self.alpha_ink_val = 1.00

        with torch.no_grad():
            if preset in ("P3", "J1P"):
                w = np.array([0.26, 0.26, 0.48], dtype=np.float32)
                self.scale_logits.copy_(torch.from_numpy(np.log(w / w.mean())))
                self.drop_u.fill_(float(np.arctanh(-0.16)))
                self.c_depth.fill_(float(np.arctanh(-0.010 / 0.08)))
                self.c_slope.fill_(float(np.arctanh(-0.008 / 0.08)))
                self.c_gap2.fill_(float(np.arctanh(-0.015 / 0.15)))
                self.psf_val = 0.75
                self.sig_ink_val = 0.55
            elif preset in ("L0", "J1L"):
                w = np.array([0.26, 0.26, 0.48], dtype=np.float32)
                self.scale_logits.copy_(torch.from_numpy(np.log(w / w.mean())))
                self.drop_u.fill_(float(np.arctanh(-0.16)))
                self.c_depth.fill_(float(np.arctanh(-0.010 / 0.08)))
                self.c_slope.fill_(float(np.arctanh(-0.008 / 0.08)))
                self.c_gap2.fill_(float(np.arctanh(-0.015 / 0.15)))
                self.psf_val = 0.60
                self.sig_ink_val = 0.44
                self.tau_val = 0.145
                self.temp_val = 0.072
                self.gamma_val = 1.46
                self.alpha_ink_val = 0.95

        # Pre-compute Sobel kernels
        kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8.0
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", kx.t().contiguous().view(1, 1, 3, 3))

    def effective_params(self) -> dict:
        w = torch.softmax(self.scale_logits, dim=0)
        drop = 0.75 * (1.0 + 0.40 * torch.tanh(self.drop_u))
        cd = 0.08 * torch.tanh(self.c_depth)
        cs = 0.08 * torch.tanh(self.c_slope)
        cg = 0.15 * torch.tanh(self.c_gap2)
        return {
            "scale_w": [round(float(v), 4) for v in w.detach().cpu().tolist()],
            "drop": round(float(drop.detach().cpu().item()), 4),
            "c_depth": round(float(cd.detach().cpu().item()), 5),
            "c_slope": round(float(cs.detach().cpu().item()), 5),
            "c_gap2": round(float(cg.detach().cpu().item()), 5),
            "tau": self.tau_val,
            "temp": self.temp_val,
            "psf": self.psf_val,
            "gamma": self.gamma_val,
            "sig_ink": self.sig_ink_val,
            "alpha_ink": self.alpha_ink_val,
        }

    def edge_touch_frac(self) -> float:
        hits = [
            abs(float(torch.tanh(self.drop_u))) > 0.92,
            abs(float(torch.tanh(self.c_depth))) > 0.92,
            abs(float(torch.tanh(self.c_slope))) > 0.92,
            abs(float(torch.tanh(self.c_gap2))) > 0.92,
        ]
        return float(sum(hits)) / len(hits)

    def render(self, d_roi: torch.Tensor, eta: dict, pad_to_parent: bool = True) -> torch.Tensor:
        """Render inward depth D [B,1,H,W] + eta dict -> rubbing gray I [B,1,H,W]."""
        with torch.autocast(device_type=d_roi.device.type, enabled=False):
            d_f = d_roi.float()
            h_f = -d_f
            if pad_to_parent and h_f.shape[-1] == ROI_SZ:
                h_pad = F.pad(h_f, (PAD_SZ, PAD_SZ, PAD_SZ, PAD_SZ), mode="replicate")
            else:
                h_pad = h_f
            drop = 0.75 * (1.0 + 0.40 * torch.tanh(self.drop_u))
            w = torch.softmax(self.scale_logits, dim=0)
            gap = torch.zeros_like(h_pad)
            for wi, r in zip(w, self.scales):
                k = torch.linspace(-1, 1, 2 * r + 1, device=h_pad.device, dtype=torch.float32)
                wt = torch.softmax(k.square() * (-drop / self.eps), 0).view(1, 1, 1, -1)
                x1 = h_pad / self.eps
                s1 = x1.detach().amax(dim=(-2, -1), keepdim=True)
                # Use smooth, numerically safe log-sum-exp with floor 1e-6 so backward never spikes
                v1 = F.conv2d(F.pad(torch.exp((x1 - s1).clamp(-40.0, 0.0)), (r, r, 0, 0), mode="replicate"), wt)
                inner = s1 + (F.conv2d(F.pad(v1, (0, 0, r, r), mode="replicate"), wt.transpose(-1, -2)) + 1e-6).log()
                x2 = -inner
                s2 = x2.detach().amax(dim=(-2, -1), keepdim=True)
                v2 = F.conv2d(F.pad(torch.exp((x2 - s2).clamp(-40.0, 0.0)), (r, r, 0, 0), mode="replicate"), wt)
                c_r = -self.eps * (s2 + (F.conv2d(F.pad(v2, (0, 0, r, r), mode="replicate"), wt.transpose(-1, -2)) + 1e-6).log())
                gap = gap + wi * (c_r - h_pad).clamp_min(0.0)
            if pad_to_parent and h_f.shape[-1] == ROI_SZ:
                gap = gap[..., PAD_SZ : PAD_SZ + ROI_SZ, PAD_SZ : PAD_SZ + ROI_SZ]

            # Analytic first/second-order local threshold modulation (zero MLP!)
            d_pad = F.pad(d_f, (1, 1, 1, 1), mode="replicate")
            gx = F.conv2d(d_pad, self.kx)
            gy = F.conv2d(d_pad, self.ky)
            slope = torch.sqrt(gx * gx + gy * gy + 1e-6)
            cd = 0.08 * torch.tanh(self.c_depth)
            cs = 0.08 * torch.tanh(self.c_slope)
            cg = 0.15 * torch.tanh(self.c_gap2)
            tau_loc = self.tau_val + cd * d_f.clamp(0.0, 2.0) + cs * slope.clamp(0.0, 2.0) + cg * (gap.clamp(0.0, 2.0) ** 2)
            contact = torch.sigmoid((tau_loc - gap) / self.temp_val)

            if "ink" in eta:
                ink = eta["ink"].float()
                if ink.ndim == 1:
                    ink = ink.view(-1, 1, 1, 1)
            else:
                m_eff = eta["m_eff"].float().view(-1, 1, 1, 1)
                if "grid" in eta and eta["grid"] is not None:
                    g_map = F.interpolate(eta["grid"].float(), size=d_f.shape[-2:], mode="bilinear", align_corners=False)
                    ink = m_eff * (1.0 + g_map).clamp(0.5, 1.5)
                else:
                    ink = m_eff
            black = eta["black"].float().view(-1, 1, 1, 1)
            paper = eta["paper"].float().view(-1, 1, 1, 1)

            mass = _gauss_1d(ink * contact, self.sig_ink_val, r=2)
            if abs(self.alpha_ink_val - 1.0) > 1e-4:
                mass = mass.clamp_min(1e-6) ** self.alpha_ink_val
            im = black + (paper - black) * torch.exp(-mass)
            im = _gauss_1d(im, self.psf_val, r=3).clamp(1e-6, 1.0) ** self.gamma_val
            return im


# ---------------------------------------------------------------------------
# Data Loading (946 YD Update Pages / 106 DS Proposal Pages / 38 Val2 Pages)
# ---------------------------------------------------------------------------
def load_split_manifest():
    pages_all = json.loads((DATA_ROOT / "runs/v61/real_full_fphdr/pages.json").read_text(encoding="utf-8"))
    by_stem = {r["stem"]: r for r in pages_all}
    tr_stems = sorted(
        [r["stem"] for r in pages_all if r["split"] == "train"],
        key=lambda s: hashlib.sha256(("phase1-24h:" + s).encode("utf-8")).hexdigest(),
    )
    assert len(tr_stems) == 1062
    ds_stems = tr_stems[:106]
    qwen_dev_stems = tr_stems[106:116]
    yd_stems = tr_stems[116:]
    val_stems = [r["stem"] for r in pages_all if r["split"] == "val"]
    assert len(ds_stems) == 106 and len(qwen_dev_stems) == 10 and len(yd_stems) == 946 and len(val_stems) == 38
    assert not (set(ds_stems) & set(yd_stems)) and not (set(qwen_dev_stems) & set(yd_stems))
    return by_stem, ds_stems, qwen_dev_stems, yd_stems, val_stems


def load_real_page_images(stems: list[str], preload_max: int | None = None) -> dict[str, np.ndarray]:
    use = stems if preload_max is None else stems[:preload_max]
    out = {}
    for st in use:
        p = DATA_ROOT / "fphdr/images" / f"{st}.jpg"
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(p)
        out[st] = im
    return out


def sample_native_real_crop(imgs: dict[str, np.ndarray], stems: list[str], rng: np.random.Generator, size: int = ROI_SZ) -> np.ndarray:
    st = stems[int(rng.integers(0, len(stems)))]
    im = imgs[st]
    H, W = im.shape
    y0 = int(rng.integers(0, max(1, H - size + 1)))
    x0 = int(rng.integers(0, max(1, W - size + 1)))
    crop = im[y0 : y0 + size, x0 : x0 + size]
    if crop.shape != (size, size):
        crop = cv2.copyMakeBorder(crop, 0, size - crop.shape[0], 0, size - crop.shape[1], cv2.BORDER_REFLECT)
    return crop.astype(np.float32) / 255.0


def apply_photometric_ramp(y: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    B, _C, H, W = y.shape
    yy = torch.linspace(-1, 1, H, device=y.device).view(1, 1, H, 1)
    xx = torch.linspace(-1, 1, W, device=y.device).view(1, 1, 1, W)
    out = []
    for i in range(B):
        gain = 1.0 + float(rng.uniform(-0.12, 0.12))
        bias = float(rng.uniform(-0.06, 0.06))
        ax = float(rng.uniform(-0.09, 0.09))
        ay = float(rng.uniform(-0.09, 0.09))
        ramp = (ax * xx + ay * yy).clamp(-0.18, 0.18)
        out.append((y[i : i + 1] * gain + bias + ramp).clamp(0.0, 1.0))
    return torch.cat(out, dim=0)


# ---------------------------------------------------------------------------
# Fast Native-Scale Synthetic Sheet Generator (using synced kai_sw1 masks.u8!)
# ---------------------------------------------------------------------------
def _sample_fbm(sz: int, octaves: tuple[tuple[int, float], ...], rng: np.random.Generator) -> np.ndarray:
    acc = np.zeros((sz, sz), dtype=np.float32)
    for g, w in octaves:
        n = rng.normal(0.0, 1.0, (g, g)).astype(np.float32)
        acc += float(w) * cv2.resize(n, (sz, sz), interpolation=cv2.INTER_CUBIC if g <= 32 else cv2.INTER_LINEAR)
    return (acc - acc.mean()) / max(1e-4, float(acc.std()))


class NativeKaiSynth:
    """Generate square depth fields for the DS0 and H1 screening arms."""

    def __init__(self, bank_dir: Path):
        meta = json.loads((bank_dir / "bank.json").read_text(encoding="utf-8"))
        self.n_chars = len(meta["chars"])
        self.glyph_sz = int(meta["size"])
        self.tr0, self.tr1 = meta["splits"]["train"]
        self.va0, self.va1 = meta["splits"]["val"]
        self.masks = np.memmap(bank_dir / "masks.u8", mode="r", dtype="u1", shape=(self.n_chars, self.glyph_sz, self.glyph_sz))

    def make_clean_sheet(self, size: int, rng: np.random.Generator, split: str = "train") -> np.ndarray:
        lo, hi = (self.tr0, self.tr1) if split == "train" else (self.va0, self.va1)
        cw = int(rng.integers(52, 66))
        px = max(cw - 6, int(round(cw * float(rng.uniform(0.88, 1.02)))))
        py = max(cw - 8, int(round(cw * float(rng.uniform(0.84, 0.96)))))
        canvas = np.zeros((size, size), dtype=np.float32)
        oy = int(rng.integers(-py // 2, py // 2 + 1))
        ox = int(rng.integers(-px // 2, px // 2 + 1))
        for y in range(oy, size, py):
            for x in range(ox, size, px):
                idx = int(rng.integers(lo, hi))
                g = cv2.resize(self.masks[idx], (cw, cw), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                y0, x0 = max(0, y), max(0, x)
                y1, x1 = min(size, y + cw), min(size, x + cw)
                if y1 > y0 and x1 > x0:
                    gy0, gx0 = y0 - y, x0 - x
                    patch = g[gy0 : gy0 + (y1 - y0), gx0 : gx0 + (x1 - x0)]
                    canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], patch)
        # Match exact V7.1 V-groove distance-transform carving depth + subtle stone base B
        s_f = float(cw) / 226.0
        dist = cv2.distanceTransform((canvas > 0.42).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
        cut = (0.27 + 0.83 * (1.0 - np.exp(-dist / max(0.5, 1.8 * s_f)))) * canvas
        b_field = 0.035 * _sample_fbm(size, ((12, 0.55), (28, 0.30), (64, 0.15)), rng)
        return np.clip(cut - b_field, 0.0, 1.8)

    def apply_damage(self, h0: np.ndarray, tier: str, family: str, rng: np.random.Generator) -> np.ndarray:
        """Strictly subtractive (H_d >= H_0 inward depth), zero leak on intact!"""
        if tier in ("clean", "ink_only"):
            return h0.copy()
        sz = h0.shape[0]
        dmg = np.zeros_like(h0, dtype=np.float32)
        if tier == "shallow":
            m = (_sample_fbm(sz, ((4, 0.6), (10, 0.4)), rng) > float(rng.uniform(0.5, 1.1))).astype(np.float32)
            m = cv2.GaussianBlur(m, (0, 0), 3.0)
            return np.clip(np.maximum(h0, h0 * (1.0 - 0.55 * m)), 0.0, 2.2)

        sev = 0.45 if tier == "medium" else 0.78
        if family == "ds0":
            # Legacy smooth elliptical spall + optional fine fissure
            nb = int(rng.integers(3, 8)) if tier == "medium" else int(rng.integers(6, 14))
            for _ in range(nb):
                cx, cy = int(rng.integers(0, sz)), int(rng.integers(0, sz))
                rx = int(rng.integers(14, 48) * (0.8 + 0.5 * sev))
                ry = int(rng.integers(14, 48) * (0.8 + 0.5 * sev))
                tmp = np.zeros_like(h0)
                cv2.ellipse(tmp, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
                tmp = cv2.GaussianBlur(tmp, (0, 0), float(rng.uniform(2.5, 6.0)))
                dmg = np.maximum(dmg, tmp * float(rng.uniform(0.75, 1.35)))
        elif family == "fbm_v42":
            fbm = _sample_fbm(sz, ((6, 0.42), (14, 0.30), (32, 0.18), (64, 0.10)), rng)
            thr = (0.45 if tier == "medium" else 0.00) + float(rng.normal(0.0, 0.20))
            raw = np.clip((fbm - thr) / 1.15, 0.0, 1.0)
            shelf = 0.55 * np.power(raw, 0.65) + 0.45 * np.power(raw, 1.65)
            shelf = cv2.GaussianBlur(shelf, (0, 0), 2.2)
            tex = _sample_fbm(sz, ((32, 0.55), (80, 0.45)), rng)
            dmg = np.clip(shelf * (1.0 + 0.14 * tex) * float(rng.uniform(0.85, 1.35)), 0.0, 2.2)
        elif family == "jagged_oval":
            frac = _sample_fbm(sz, ((12, 0.40), (32, 0.35), (64, 0.25)), rng)
            nb = int(rng.integers(4, 9)) if tier == "medium" else int(rng.integers(7, 15))
            for _ in range(nb):
                cx, cy = int(rng.integers(0, sz)), int(rng.integers(0, sz))
                rx = int(rng.integers(14, 42))
                ry = int(rng.integers(14, 46))
                tmp = np.zeros_like(h0)
                cv2.ellipse(tmp, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
                tmp = cv2.GaussianBlur(tmp, (0, 0), 3.0)
                jag = np.clip((tmp + 0.38 * frac - 0.34) / 0.40, 0.0, 1.0)
                dmg = np.maximum(dmg, jag * float(rng.uniform(0.75, 1.35)))
        else:  # smooth (H1 smooth family)
            nb = int(rng.integers(2, 6)) if tier == "medium" else int(rng.integers(4, 9))
            for _ in range(nb):
                cx, cy = int(rng.integers(0, sz)), int(rng.integers(0, sz))
                rx = int(rng.integers(18, 52))
                ry = int(rng.integers(18, 52))
                tmp = np.zeros_like(h0)
                cv2.ellipse(tmp, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
                tmp = cv2.GaussianBlur(tmp, (0, 0), 4.2)
                dmg = np.maximum(dmg, tmp * float(rng.uniform(0.75, 1.30)))
        return np.clip(np.maximum(h0, dmg), 0.0, 2.2)


def sample_batch_synth(
    synth: NativeKaiSynth,
    bs: int,
    rng: np.random.Generator,
    mode: str,
    probs: tuple[float, float, float],
    split: str = "train",
) -> tuple[np.ndarray, dict]:
    """Returns depth batch [B,1,512,512] float32 (inward >= 0) + family stats."""
    out = np.empty((bs, 1, ROI_SZ, ROI_SZ), dtype=np.float32)
    fam_cnt = Counter()
    for i in range(bs):
        u = float(rng.random())
        if u < 0.04:
            tier = "clean"
        elif u < 0.10:
            tier = "ink_only"
        elif u < 0.25:
            tier = "shallow"
        elif u < 0.60:
            tier = "medium"
        else:
            tier = "severe"
        h0 = synth.make_clean_sheet(ROI_SZ, rng, split=split)
        if tier in ("medium", "severe") and mode != "ds0":
            use_h1 = (float(rng.random()) < 0.50) if mode in ("h1_50", "online") else True
            if use_h1:
                fam = FAMILIES[int(rng.choice(3, p=probs))]
            else:
                fam = "ds0"
        elif tier in ("medium", "severe"):
            fam = "ds0"
        else:
            fam = tier
        hd = synth.apply_damage(h0, tier, fam, rng)
        assert float((hd < h0 - 1e-6).sum()) == 0, "Non-subtractive damage!"
        out[i, 0] = hd
        fam_cnt[fam] += 1
    return out, dict(fam_cnt)


def random_eta(bs: int, cr: dict, rng: np.random.Generator, device: torch.device, add_ink_spots: bool = False) -> tuple[dict, np.ndarray | None]:
    m_eff = torch.tensor([float(rng.uniform(2.6, 5.2)) for _ in range(bs)], device=device)
    black = torch.tensor([float(rng.uniform(0.015, 0.055)) for _ in range(bs)], device=device)
    paper = torch.tensor([float(rng.uniform(0.84, 0.96)) for _ in range(bs)], device=device)
    grid = torch.zeros((bs, 1, 8, 8), device=device)
    spot = None
    if add_ink_spots:
        spot = np.zeros((bs, 1, ROI_SZ, ROI_SZ), dtype=np.float32)
        for i in range(bs):
            for _ in range(int(rng.integers(3, 8))):
                cx, cy = int(rng.integers(24, ROI_SZ - 24)), int(rng.integers(24, ROI_SZ - 24))
                cv2.circle(spot[i, 0], (cx, cy), int(rng.integers(6, 22)), float(rng.uniform(0.25, 0.65)), -1)
            spot[i, 0] = cv2.GaussianBlur(spot[i, 0], (0, 0), 3.0)
    return {"m_eff": m_eff, "black": black, "paper": paper, "grid": grid}, spot


def render_synth_obs(ref_r: ParametricR1sNative, d_gt: torch.Tensor, cr: dict, rng: np.random.Generator, ink_spots: bool = False) -> torch.Tensor:
    eta, sp = random_eta(d_gt.shape[0], cr, rng, d_gt.device, add_ink_spots=ink_spots)
    with torch.no_grad():
        y = ref_r.render(d_gt, eta, pad_to_parent=True)
        if sp is not None:
            y = (y - torch.from_numpy(sp).to(d_gt.device) * 0.55).clamp(0.0, 1.0)
        noise = torch.randn_like(y) * float(rng.uniform(0.008, 0.022))
        return (y + noise).clamp(0.0, 1.0)


def depth_normal_loss(pred: torch.Tensor, gt: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    l1 = F.l1_loss(pred, gt)
    pp = F.pad(pred, (1, 1, 1, 1), mode="replicate")
    gp = F.pad(gt, (1, 1, 1, 1), mode="replicate")
    pgx, pgy = F.conv2d(pp, kx), F.conv2d(pp, ky)
    ggx, ggy = F.conv2d(gp, kx), F.conv2d(gp, ky)
    lg = F.l1_loss(pgx, ggx) + F.l1_loss(pgy, ggy)
    pn = F.normalize(torch.cat([-pgx, -pgy, torch.ones_like(pgx)], dim=1), dim=1)
    gn = F.normalize(torch.cat([-ggx, -ggy, torch.ones_like(ggx)], dim=1), dim=1)
    cos = (pn * gn).sum(dim=1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    ang = torch.acos(cos).mean() * (180.0 / math.pi)
    ln = (1.0 - cos).mean()
    return l1 + 0.3 * lg + 0.1 * ln, float(l1.detach().item()), float(ang.detach().item())


# ---------------------------------------------------------------------------
# Structure Feature Distance (for DS Proposal Gate <= 1.05x H1!)
# ---------------------------------------------------------------------------
def _struct_stats(y_arr: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(y_arr, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(y_arr, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    gm = np.sqrt(gx * gx + gy * gy)
    return np.array([
        float(y_arr.mean()), float(y_arr.std()),
        float(np.percentile(y_arr, 75)), float(np.percentile(y_arr, 90)),
        float(np.percentile(gm, 50)), float(np.percentile(gm, 90)),
    ], dtype=np.float32)


def build_real_struct_ref(imgs: dict[str, np.ndarray], stems: list[str], n: int = 128) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2026)
    feats = np.stack([_struct_stats(sample_native_real_crop(imgs, stems, rng)) for _ in range(n)], axis=0)
    return feats.mean(0), feats.std(0).clip(min=1e-3)


def propose_ds_mixture(
    cur_probs: tuple[float, float, float],
    yd_ema: YDNet,
    ref_r: ParametricR1sNative,
    synth: NativeKaiSynth,
    real_mu: np.ndarray,
    real_sd: np.ndarray,
    h1_dist_ref: float,
    cr: dict,
    device: torch.device,
    round_idx: int,
    use_yd_feedback: bool,
    n_per_tier: int = 64,
) -> dict:
    """Evaluate up to 7 adjacent simplex candidates (step=0.05, floor=0.10) on shared RNG scenes."""
    cands = [cur_probs]
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            p = list(cur_probs)
            if p[i] - 0.05 >= 0.10 - 1e-6:
                p[i] -= 0.05
                p[j] += 0.05
                cands.append((round(p[0], 4), round(p[1], 4), round(p[2], 4)))

    # Synthesize each scene once per family for exact paired candidate evaluation
    rng = np.random.default_rng(7000 + round_idx * 97)
    n_scenes = n_per_tier * 2
    fam_feats = {f: [] for f in FAMILIES}
    fam_errs = {f: [] for f in FAMILIES}
    yd_ema.eval()
    with torch.no_grad():
        for si in range(n_scenes):
            tier = "medium" if si < n_per_tier else "severe"
            h0 = synth.make_clean_sheet(ROI_SZ, rng, split="train")
            for f in FAMILIES:
                hd = synth.apply_damage(h0, tier, f, rng)
                d_t = torch.from_numpy(hd[None, None]).to(device)
                eta, _ = random_eta(1, cr, rng, device, add_ink_spots=False)
                y_t = ref_r.render(d_t, eta, pad_to_parent=True)
                y_np = y_t[0, 0].cpu().numpy()
                fam_feats[f].append(_struct_stats(y_np))
                if use_yd_feedback:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        o = yd_ema(y_t)
                    err = float(F.l1_loss(o["D"].float(), d_t).item())
                    fam_errs[f].append(err)
                else:
                    fam_errs[f].append(0.0)

    pick_u = rng.random(n_scenes)
    cand_logs = []
    best = None
    for cp in cands:
        cdf = (cp[0], cp[0] + cp[1], 1.0)
        sel_f, sel_e = [], []
        for si in range(n_scenes):
            u = pick_u[si]
            f = FAMILIES[0] if u < cdf[0] else (FAMILIES[1] if u < cdf[1] else FAMILIES[2])
            sel_f.append(fam_feats[f][si])
            sel_e.append(fam_errs[f][si])
        mu = np.stack(sel_f, axis=0).mean(0)
        dist = float(np.sqrt(np.mean(((mu - real_mu) / real_sd) ** 2)))
        m_err = float(np.mean(sel_e))
        ok = dist <= 1.05 * h1_dist_ref
        rec = {"probs": list(cp), "struct_dist": round(dist, 4), "yd_err": round(m_err, 5), "trusted": ok}
        cand_logs.append(rec)
        if not ok:
            continue
        score = m_err if use_yd_feedback else -dist
        if best is None or score > best[0]:
            best = (score, cp, rec)

    if best is None:
        return {"accepted": False, "reason": "no_trusted_candidate", "old_probs": list(cur_probs), "new_probs": list(cur_probs), "candidates": cand_logs}
    bp = best[1]
    new_p = tuple(round(0.5 * a + 0.5 * b, 4) for a, b in zip(cur_probs, bp))
    return {
        "accepted": new_p != cur_probs,
        "old_probs": list(cur_probs),
        "chosen_cand": list(bp),
        "new_probs": list(new_p),
        "candidates": cand_logs,
    }


# ---------------------------------------------------------------------------
# Frozen Eval Suite (V3, OOD, Phantom Ink Spot, Multi-Ink, Real Val2, Frozen O1 OCR)
# ---------------------------------------------------------------------------
def build_eval_pack(synth: NativeKaiSynth, ref_r: ParametricR1sNative, real_val_imgs: dict[str, np.ndarray], val_stems: list[str], cr: dict, device: torch.device, n: int = 32):
    rng = np.random.default_rng(9991)
    # 1. Fixed V3 (smooth) & OOD (fbm+jagged) depth/normal sets
    d_v3 = np.stack([synth.apply_damage(synth.make_clean_sheet(ROI_SZ, rng, "val"), "severe", "ds0", rng)[None] for _ in range(n)], axis=0)
    d_ood = np.stack([synth.apply_damage(synth.make_clean_sheet(ROI_SZ, rng, "val"), "severe", "fbm_v42" if i % 2 == 0 else "jagged_oval", rng)[None] for i in range(n)], axis=0)
    dt_v3 = torch.from_numpy(d_v3).to(device)
    dt_ood = torch.from_numpy(d_ood).to(device)
    y_v3 = render_synth_obs(ref_r, dt_v3, cr, rng, ink_spots=False)
    y_ood = render_synth_obs(ref_r, dt_ood, cr, rng, ink_spots=False)
    # 2. Multi-ink invariance pairs
    y_mi1 = render_synth_obs(ref_r, dt_ood, cr, rng, ink_spots=False)
    y_mi2 = render_synth_obs(ref_r, dt_ood, cr, rng, ink_spots=True)
    # 3. Phantom pure 2D ink-spot test (flat stone + dark spot, zero carved depth!)
    pf_flat = torch.full((n, 1, ROI_SZ, ROI_SZ), 0.90, device=device)
    pf_spot = pf_flat.clone()
    for i in range(n):
        arr = pf_spot[i, 0].cpu().numpy()
        for _ in range(4):
            cx, cy = int(rng.integers(48, ROI_SZ - 48)), int(rng.integers(48, ROI_SZ - 48))
            cv2.circle(arr, (cx, cy), int(rng.integers(10, 26)), float(rng.uniform(0.25, 0.55)), -1)
        pf_spot[i, 0] = torch.from_numpy(cv2.GaussianBlur(arr, (0, 0), 3.0)).to(device)
    # 4. Fixed real val2 crops
    rv_crops = np.stack([sample_native_real_crop(real_val_imgs, val_stems, rng)[None] for _ in range(len(val_stems))], axis=0)
    rv_t = torch.from_numpy(rv_crops).to(device)
    return {
        "d_v3": dt_v3, "y_v3": y_v3, "d_ood": dt_ood, "y_ood": y_ood,
        "y_mi1": y_mi1, "y_mi2": y_mi2, "pf_flat": pf_flat, "pf_spot": pf_spot, "rv_t": rv_t,
    }


def _crop_lb(arr: np.ndarray, size: int = 96, pad_val: int = 127) -> np.ndarray:
    h, w = arr.shape[:2]
    if h >= w:
        nh, nw = size, max(1, int(round(w * size / float(h))))
    else:
        nw, nh = size, max(1, int(round(h * size / float(w))))
    rs = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA if max(h, w) > size else cv2.INTER_LINEAR)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size) if arr.ndim == 2 else (size, size, arr.shape[2]), pad_val, dtype=np.uint8)
    out[y0 : y0 + nh, x0 : x0 + nw] = rs
    return out


@torch.no_grad()
def eval_full_suite(yd: YDNet, r_ref: ParametricR1sNative, ev_pack: dict, kx: torch.Tensor, ky: torch.Tensor, device: torch.device) -> dict:
    yd.eval()
    def _pred_batched(x: torch.Tensor, bs: int = 4):
        ds, etas = [], {"ink": [], "black": [], "paper": []}
        ets = []
        for i in range(0, x.shape[0], bs):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = yd(x[i : i + bs])
            ds.append(o["D"].float())
            for k in etas:
                if k in o["eta"] and o["eta"][k] is not None:
                    etas[k].append(o["eta"][k].float())
            if "edge_touch" in o["eta"]:
                ets.append(float(o["eta"]["edge_touch"].detach().item()))
        eta_cat = {k: torch.cat(v, dim=0) for k, v in etas.items() if v}
        if ets:
            eta_cat["_edge_touch"] = float(np.mean(ets))
        return torch.cat(ds, dim=0), eta_cat

    dp_v3, _ = _pred_batched(ev_pack["y_v3"])
    _, v3_l1, v3_ang = depth_normal_loss(dp_v3, ev_pack["d_v3"], kx, ky)
    dp_ood, _ = _pred_batched(ev_pack["y_ood"])
    _, ood_l1, ood_ang = depth_normal_loss(dp_ood, ev_pack["d_ood"], kx, ky)
    dm1, _ = _pred_batched(ev_pack["y_mi1"])
    dm2, _ = _pred_batched(ev_pack["y_mi2"])
    mi_l1 = float(F.l1_loss(dm1, dm2).item())
    pf0, _ = _pred_batched(ev_pack["pf_flat"])
    pf1, _ = _pred_batched(ev_pack["pf_spot"])
    sp_diff = (pf1 - pf0).abs().flatten(1)
    sp_mean = float(sp_diff.mean().item())
    sp_p95 = float(torch.quantile(sp_diff, 0.95).item())

    # Real val2 under FIXED reference renderer (strict apples-to-apples!)
    d_rv, eta_rv = _pred_batched(ev_pack["rv_t"])
    y_rec = r_ref.render(d_rv, eta_rv, pad_to_parent=True)
    robs_l1 = float(F.l1_loss(y_rec, ev_pack["rv_t"]).item())
    # Diagnostic correlation
    yf = ev_pack["rv_t"].flatten()
    df = d_rv.flatten()
    corr_yd = float(torch.corrcoef(torch.stack([yf, df]))[0, 1].item())
    return {
        "v3_mae": round(v3_l1, 5), "v3_ang": round(v3_ang, 3),
        "ood_mae": round(ood_l1, 5), "ood_ang": round(ood_ang, 3),
        "multi_ink": round(mi_l1, 5),
        "spot_mean": round(sp_mean, 5), "spot_p95": round(sp_p95, 5),
        "ref_real_l1": round(robs_l1, 5), "corr_YD": round(corr_yd, 4),
        "eta_edge_touch": round(float(eta_rv.get("_edge_touch", 0.0)), 4),
    }


@torch.no_grad()
def eval_frozen_o1_val2(
    yd: YDNet,
    val_imgs: dict[str, np.ndarray],
    val_stems: list[str],
    o1_model: nn.Module,
    vocab: list[str],
    device: torch.device,
    max_pages: int = 12,
) -> dict:
    """Fast deterministic frozen-O1 probe on val2 damaged chars (only D changes!)."""
    yd.eval()
    o1_model.eval()
    c2i = {c: i for i, c in enumerate(vocab)}
    hits_dmg = tot_dmg = hits_sev = tot_sev = 0
    for st in val_stems[:max_pages]:
        gray = val_imgs[st]
        H, W = gray.shape
        # Quick tiled 512x512 inference covering the page (stride=448)
        d_acc = np.zeros((H, W), dtype=np.float32)
        w_acc = np.zeros((H, W), dtype=np.float32)
        ys = list(range(0, max(1, H - ROI_SZ + 1), 448))
        if ys[-1] != max(0, H - ROI_SZ):
            ys.append(max(0, H - ROI_SZ))
        xs = list(range(0, max(1, W - ROI_SZ + 1), 448))
        if xs[-1] != max(0, W - ROI_SZ):
            xs.append(max(0, W - ROI_SZ))
        patches, coords = [], []
        for yy in ys:
            for xx in xs:
                p = gray[yy : yy + ROI_SZ, xx : xx + ROI_SZ]
                if p.shape != (ROI_SZ, ROI_SZ):
                    p = cv2.copyMakeBorder(p, 0, ROI_SZ - p.shape[0], 0, ROI_SZ - p.shape[1], cv2.BORDER_REFLECT)
                patches.append(p.astype(np.float32)[None] / 255.0)
                coords.append((yy, xx))
        for i in range(0, len(patches), 6):
            xb = torch.from_numpy(np.stack(patches[i : i + 6], 0)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ob = yd(xb)["D"].float().cpu().numpy()[:, 0]
            for pr, (yy, xx) in zip(ob, coords[i : i + 6]):
                hh, ww = min(ROI_SZ, H - yy), min(ROI_SZ, W - xx)
                d_acc[yy : yy + hh, xx : xx + ww] += pr[:hh, :ww]
                w_acc[yy : yy + hh, xx : xx + ww] += 1.0
        depth = d_acc / np.maximum(1.0, w_acc)
        d_floor = float(np.percentile(depth, 20))
        d_rel_u8 = np.clip((np.clip(depth, 0.0, 3.0) - d_floor) / 1.8 * 255.0, 0, 255).astype(np.uint8)
        gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3) / 4.0
        gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3) / 4.0
        prv_u8 = np.clip(np.sqrt(gx * gx + gy * gy) * 200.0, 0, 255).astype(np.uint8)
        drw_u8 = np.clip(cv2.GaussianBlur(np.maximum(0.0, depth - d_floor), (0, 0), 5.0) * 180.0, 0, 255).astype(np.uint8)
        yd3 = np.stack([d_rel_u8, prv_u8, drw_u8], axis=-1)

        lbl = json.loads((DATA_ROOT / "fphdr/labels" / f"{st}.json").read_text(encoding="utf-8"))
        sx, sy = W / float(lbl["width"]), H / float(lbl["height"])
        crops, gts = [], []
        for c in lbl.get("chars", []):
            gr = c.get("grade")
            if gr not in ("light", "medium", "severe"):
                continue
            ch = (c.get("txt") or "").strip()
            if len(ch) != 1:
                continue
            x0, y0 = max(0, int(round(c["x"] * sx))), max(0, int(round(c["y"] * sy)))
            x1, y1 = min(W, int(round((c["x"] + c["w"]) * sx))), min(H, int(round((c["y"] + c["h"]) * sy)))
            if x1 - x0 < 6 or y1 - y0 < 6:
                continue
            px, py = int(round(0.06 * (x1 - x0))), int(round(0.06 * (y1 - y0)))
            ax0, ay0 = max(0, x0 - px), max(0, y0 - py)
            ax1, ay1 = min(W, x1 + px), min(H, y1 + py)
            ysq = _crop_lb(gray[ay0:ay1, ax0:ax1], 96, 127)
            ydsq = _crop_lb(yd3[ay0:ay1, ax0:ax1], 96, 0)
            arr = np.empty((4, 96, 96), dtype=np.float32)
            arr[0] = ysq.astype(np.float32) / 255.0
            arr[1:] = ydsq.transpose(2, 0, 1).astype(np.float32) / 255.0
            crops.append(arr)
            gts.append((c2i.get(ch, -1), gr))
        if not crops:
            continue
        for i in range(0, len(crops), 256):
            xb = torch.from_numpy(np.stack(crops[i : i + 256], 0)).to(device)
            xin = s3o.build_ocr_input_gpu(xb, "O1_3D_Raking4")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = o1_model(xin)
            preds = lg.float().argmax(dim=-1).cpu().tolist()
            for pr, (gi, gr) in zip(preds, gts[i : i + 256]):
                tot_dmg += 1
                ok = int(pr == gi and gi >= 0)
                hits_dmg += ok
                if gr == "severe":
                    tot_sev += 1
                    hits_sev += ok
    return {
        "n_pages": max_pages,
        "val2_dmg_n": tot_dmg,
        "val2_dmg_acc": round(100.0 * hits_dmg / max(1, tot_dmg), 2),
        "val2_sev_n": tot_sev,
        "val2_sev_acc": round(100.0 * hits_sev / max(1, tot_sev), 2),
    }


def make_yd_model(cr: dict, device: torch.device) -> YDNet:
    return YDNet(
        channels=(48, 96, 192, 384, 512),
        attention=True,
        use_grid=True,
        grid_amp=0.12,
        grid_size=8,
        eta_defaults={
            "fixed_tau": cr["tau"],
            "fixed_temp": cr["temp"],
            "fixed_psf": cr["psf"],
            "fixed_gamma": cr["gamma"],
        },
    ).to(device)


def run_arm(
    arm: str,
    steps: int,
    out_root: Path,
    preset_r: str,
    ds_mode: str,
    init_probs: tuple[float, float, float],
    calibrate_r: bool,
    replay_schedule: list[list[float]] | None,
    synth: NativeKaiSynth,
    yd_imgs: dict[str, np.ndarray],
    yd_stems: list[str],
    ds_imgs: dict[str, np.ndarray],
    ds_stems: list[str],
    val_imgs: dict[str, np.ndarray],
    val_stems: list[str],
    real_mu: np.ndarray,
    real_sd: np.ndarray,
    h1_dist_ref: float,
    cr: dict,
    ev_pack: dict,
    o1_model: nn.Module,
    vocab: list[str],
    device: torch.device,
    seed: int = 42,
    smoke100: bool = False,
) -> dict:
    arm_dir = out_root / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    # Always start strictly from frozen P5 final/yd_ema.pt!
    yd_ckpt = DATA_ROOT / "runs/yd_ds_v71_64h/final/yd_ema.pt"
    ck = torch.load(yd_ckpt, map_location="cpu", weights_only=False)
    yd = make_yd_model(cr, device)
    yd.load_state_dict(ck["ema"], strict=True)
    ema = copy.deepcopy(yd).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    # Active renderer (trainable only when calibrate_r=True during 50-step frozen-YD phase!)
    r_act = ParametricR1sNative(cr, preset=preset_r, scales=SCALES_NATIVE).to(device)
    for p in r_act.parameters():
        p.requires_grad_(False)
    # Fixed reference renderer (J0 original R1s) strictly for apples-to-apples real L1!
    r_ref = ParametricR1sNative(cr, preset="J0", scales=SCALES_NATIVE).to(device).eval()
    for p in r_ref.parameters():
        p.requires_grad_(False)

    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=device).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2).contiguous()

    opt = torch.optim.AdamW(yd.parameters(), lr=5e-5, weight_decay=1e-4)
    cur_probs = tuple(init_probs)
    round_idx = 0
    ds_log = []
    cal_log = []
    eval_log = []
    fam_totals = Counter()
    # Gradient accumulation: 2 micro-steps of (synth=6, real=3) == effective (synth=12, real=6) to fit 24GB comfortably!
    s_mb, r_mb, accum = 6, 3, 2
    eval_every = 50 if smoke100 else 1000
    round_every = 50 if smoke100 else 1000
    ema_decay = 0.995

    if smoke100:
        # §2.6 explicit gradient routing & invariant assertions!
        yd.train()
        d_s, _ = sample_batch_synth(synth, 2, rng, ds_mode, cur_probs)
        d_t = torch.from_numpy(d_s).to(device)
        y_s = render_synth_obs(r_ref, d_t, cr, rng)
        y_r = torch.from_numpy(np.stack([sample_native_real_crop(yd_imgs, yd_stems, rng)[None] for _ in range(2)], 0)).to(device)
        opt.zero_grad(set_to_none=True)
        out_r = yd(y_r)
        y_rec = r_act.render(out_r["D"].float(), out_r["eta"])
        F.l1_loss(y_rec, y_r).backward()
        gn = yd.head.weight.grad.norm().item() if hasattr(yd, "head") and yd.head.weight.grad is not None else sum(p.grad.norm().item() for p in yd.parameters() if p.grad is not None)
        assert gn > 0.0 and math.isfinite(gn), f"Bad real->YD grad: {gn}"
        print(f"  [SMOKE] real->R->YD grad check PASS (norm={gn:.4e})", flush=True)

        # R calibration check: YD grads MUST remain None!
        yd.zero_grad(set_to_none=True)
        for p in r_act.parameters():
            p.requires_grad_(True)
        r_opt = torch.optim.Adam(r_act.parameters(), lr=1e-2)
        r_opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            o_f = yd(y_r)
        y_rec2 = r_act.render(o_f["D"].float(), o_f["eta"])
        F.l1_loss(y_rec2, y_r).backward()
        assert all(p.grad is None for p in yd.parameters()), "YD received grad during R calibration!"
        for p in r_act.parameters():
            p.requires_grad_(False)
        print("  [SMOKE] R-cal frozen-YD grad check PASS (all YD grads None)", flush=True)

    if not smoke100:
        # Always log step-0 P5 baseline before ANY update!
        ev0 = eval_full_suite(ema, r_ref, ev_pack, kx, ky, device)
        ocr0 = eval_frozen_o1_val2(ema, val_imgs, val_stems, o1_model, vocab, device, max_pages=12)
        eval_log.append({"step": 0, "elapsed_s": 0.0, "s_per_step": 0.0, "cur_probs": list(cur_probs), "loss": 0.0, **ev0, **ocr0, "phys": r_act.effective_params()})
        print(
            f"  [{arm}] step=    0 (BASE) | ood={ev0['ood_mae']:.4f}/{ev0['ood_ang']:.2f}d spot={ev0['spot_p95']:.4f} inv={ev0['multi_ink']:.4f} | "
            f"refL1={ev0['ref_real_l1']:.5f} corr={ev0['corr_YD']:.4f} | O1_val2 dmg={ocr0['val2_dmg_acc']:.2f}% sev={ocr0['val2_sev_acc']:.2f}%",
            flush=True,
        )

    for step in range(1, steps + 1):
        yd.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(accum):
            d_np, fcnt = sample_batch_synth(synth, s_mb, rng, ds_mode, cur_probs)
            fam_totals.update(fcnt)
            d_gt = torch.from_numpy(d_np).to(device)
            y_syn = render_synth_obs(r_ref, d_gt, cr, rng, ink_spots=False)
            y_real = torch.from_numpy(np.stack([sample_native_real_crop(yd_imgs, yd_stems, rng)[None] for _ in range(r_mb)], 0)).to(device)
            y_rr = apply_photometric_ramp(y_real, rng)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                osyn = yd(y_syn)
                or1 = yd(y_real)
                or2 = yd(y_rr)
            d_pr = or1["D"].float()
            d_prr = or2["D"].float()
            ls, _, _ = depth_normal_loss(osyn["D"].float(), d_gt, kx, ky)
            y_rec = r_act.render(d_pr, or1["eta"])
            l_robs = F.l1_loss(y_rec, y_real)
            # Proven gauge anchor from Arm3 / Track 1.2d: keep D >= 0 and stone floor p15 near 0!
            d_p15 = torch.quantile(d_pr.flatten(1), 0.15, dim=1)
            l_gauge = d_p15.abs().mean() + 2.0 * F.relu(-d_pr).mean()
            l_ri = F.l1_loss(d_prr, d_pr.detach())
            lam_real = min(0.20, 0.05 + 0.15 * (step / max(1, 500)))
            loss = (ls + lam_real * l_robs + 0.30 * l_gauge + 0.25 * l_ri) / accum
            assert torch.isfinite(loss), f"Non-finite loss at step {step}"
            loss.backward()
            step_loss += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(yd.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), yd.parameters()):
                pe.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)

        # Round-end DS update & optional 50-step frozen-YD 7-scalar physics calibration
        if step % round_every == 0 and step < steps:
            round_idx += 1
            if replay_schedule is not None and round_idx - 1 < len(replay_schedule):
                old_p = cur_probs
                cur_probs = tuple(float(v) for v in replay_schedule[round_idx - 1])
                ds_log.append({"round": round_idx, "step": step, "mode": "replay", "old_probs": list(old_p), "new_probs": list(cur_probs)})
            elif ds_mode == "online":
                use_fb = (arm in ("J4", "J6")) or smoke100
                prop = propose_ds_mixture(
                    cur_probs, ema, r_ref, synth, real_mu, real_sd, h1_dist_ref, cr, device,
                    round_idx=round_idx, use_yd_feedback=use_fb, n_per_tier=8 if smoke100 else 64,
                )
                prop["round"] = round_idx
                prop["step"] = step
                ds_log.append(prop)
                cur_probs = tuple(prop["new_probs"])
                print(f"  [{arm} DS r{round_idx}@{step}] {prop['old_probs']} -> {prop['new_probs']} (accepted={prop['accepted']})", flush=True)

            # Safe gradient-stabilized calibration on DS proposal pages (only 7 analytic params!)
            if calibrate_r:
                for p in r_act.parameters():
                    p.requires_grad_(True)
                r_opt = torch.optim.Adam(r_act.parameters(), lr=3e-3)
                ema.eval()
                r_losses = []
                for _ in range(10 if smoke100 else 50):
                    yr = torch.from_numpy(np.stack([sample_native_real_crop(ds_imgs, ds_stems, rng)[None] for _ in range(3)], 0)).to(device)
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            oe = ema(yr)
                    r_opt.zero_grad(set_to_none=True)
                    yrec = r_act.render(oe["D"].float(), oe["eta"])
                    rl = F.l1_loss(yrec, yr)
                    rl.backward()
                    torch.nn.utils.clip_grad_norm_(r_act.parameters(), 1.0)
                    r_opt.step()
                    r_losses.append(float(rl.detach().item()))
                for p in r_act.parameters():
                    p.requires_grad_(False)
                crec = {"round": round_idx, "step": step, "r_loss_start": round(r_losses[0], 5), "r_loss_end": round(r_losses[-1], 5), "params": r_act.effective_params(), "edge_touch": r_act.edge_touch_frac()}
                cal_log.append(crec)
                print(f"  [{arm} R-cal r{round_idx}@{step}] loss {crec['r_loss_start']:.5f}->{crec['r_loss_end']:.5f} edge={crec['edge_touch']:.2f} w={crec['params']['scale_w']}", flush=True)

        if step % eval_every == 0 or step == steps:
            ev = eval_full_suite(ema, r_ref, ev_pack, kx, ky, device)
            ocr = eval_frozen_o1_val2(ema, val_imgs, val_stems, o1_model, vocab, device, max_pages=12 if not smoke100 else 4)
            el = time.perf_counter() - t0
            rec = {"step": step, "elapsed_s": round(el, 1), "s_per_step": round(el / step, 3), "cur_probs": list(cur_probs), "loss": round(step_loss, 5), **ev, **ocr, "phys": r_act.effective_params()}
            eval_log.append(rec)
            print(
                f"  [{arm}] step={step:5d} ({el:.0f}s, {el/step:.3f}s/st) | "
                f"ood={ev['ood_mae']:.4f}/{ev['ood_ang']:.2f}d spot={ev['spot_p95']:.4f} inv={ev['multi_ink']:.4f} | "
                f"refL1={ev['ref_real_l1']:.5f} corr={ev['corr_YD']:.4f} | O1_val2 dmg={ocr['val2_dmg_acc']:.2f}% sev={ocr['val2_sev_acc']:.2f}%",
                flush=True,
            )

    ckpt_path = arm_dir / "ema_final.pt"
    torch.save({"ema": ema.state_dict(), "arm": arm, "steps": steps, "preset_r": preset_r, "phys": r_act.effective_params(), "cur_probs": list(cur_probs)}, ckpt_path)
    if smoke100:
        ck2 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        yd2 = make_yd_model(cr, device).eval()
        yd2.load_state_dict(ck2["ema"], strict=True)
        with torch.no_grad():
            o_a = ema(ev_pack["y_v3"][:1])["D"].float()
            o_b = yd2(ev_pack["y_v3"][:1])["D"].float()
        mx = float((o_a - o_b).abs().max().item())
        assert mx == 0.0, f"EMA reload mismatch: {mx}"
        print(f"  [SMOKE] EMA save/reload bit-exact PASS (max_diff={mx})", flush=True)

    summary = {
        "arm": arm, "steps": steps, "seed": seed, "preset_r": preset_r, "ds_mode": ds_mode,
        "calibrate_r": calibrate_r, "init_probs": list(init_probs),
        "family_counts": dict(fam_totals), "ds_log": ds_log, "cal_log": cal_log,
        "eval_log": eval_log, "final": eval_log[-1], "wall_s": round(time.perf_counter() - t0, 1),
    }
    (arm_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke100", "phase1_j0_j1", "phase1_j2_j6", "single"], default="smoke100")
    ap.add_argument("--arm", type=str, default="J0")
    ap.add_argument("--preset-r", type=str, default="J0")
    ap.add_argument("--ds-mode", type=str, default="ds0")
    ap.add_argument("--calibrate-r", action="store_true")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-root", type=Path, default=Path("/root/Workspace/phase1_24h_runs"))
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    args.out_root.mkdir(parents=True, exist_ok=True)
    yd_ckpt = DATA_ROOT / "runs/yd_ds_v71_64h/final/yd_ema.pt"
    yd_sha = sha256_file(yd_ckpt)
    assert yd_sha == EXPECTED_YD_SHA, f"YD SHA mismatch: {yd_sha}"
    cr = json.loads((DATA_ROOT / "runs/yd_ds_v71_64h/final/rubbing.json").read_text(encoding="utf-8"))

    _, ds_stems, _qdev, yd_stems, val_stems = load_split_manifest()
    print(f"[Phase1 YD/DS] Loaded verified split: yd_update={len(yd_stems)} ds_prop={len(ds_stems)} val2={len(val_stems)} | GPU={torch.cuda.get_device_name(device)}", flush=True)

    synth = NativeKaiSynth(DATA_ROOT / "runs/v61/kai_sw1")
    yd_imgs = load_real_page_images(yd_stems)
    ds_imgs = load_real_page_images(ds_stems)
    val_imgs = load_real_page_images(val_stems)

    vocab = json.loads((DATA_ROOT / "ocr_frozen/stele3d_ocr_exp/vocab.json").read_text(encoding="utf-8"))
    o1_ck = torch.load(DATA_ROOT / "ocr_frozen/stele3d_ocr_exp/O1_3D_Raking4_best.pt", map_location="cpu", weights_only=False)
    o1_model = s3o.Stele3DOCRNet(in_ch=int(o1_ck["in_ch"]), num_classes=len(vocab)).to(device).eval()
    o1_model.load_state_dict(o1_ck["model"])

    r_ref = ParametricR1sNative(cr, preset="J0", scales=SCALES_NATIVE).to(device).eval()
    ev_pack = build_eval_pack(synth, r_ref, val_imgs, val_stems, cr, device, n=32)
    real_mu, real_sd = build_real_struct_ref(ds_imgs, ds_stems, n=128)
    # Initial H1 structure distance reference on 128 samples
    rng_h = np.random.default_rng(1234)
    h1_feats = []
    for _ in range(64):
        d_np, _ = sample_batch_synth(synth, 1, rng_h, "h1_50", H1_INIT)
        y_t = render_synth_obs(r_ref, torch.from_numpy(d_np).to(device), cr, rng_h)
        h1_feats.append(_struct_stats(y_t[0, 0].cpu().numpy()))
    h1_dist_ref = float(np.sqrt(np.mean(((np.stack(h1_feats).mean(0) - real_mu) / real_sd) ** 2)))
    print(f"[Phase1 YD/DS] H1 initial struct_dist_ref={h1_dist_ref:.4f}", flush=True)

    common = dict(
        out_root=args.out_root, synth=synth, yd_imgs=yd_imgs, yd_stems=yd_stems,
        ds_imgs=ds_imgs, ds_stems=ds_stems, val_imgs=val_imgs, val_stems=val_stems,
        real_mu=real_mu, real_sd=real_sd, h1_dist_ref=h1_dist_ref, cr=cr,
        ev_pack=ev_pack, o1_model=o1_model, vocab=vocab, device=device, seed=args.seed,
    )

    if args.mode == "smoke100":
        res = run_arm("SMOKE100", 100, preset_r="J1P", ds_mode="online", init_probs=H1_INIT, calibrate_r=True, replay_schedule=None, smoke100=True, **common)
        print("=== SMOKE100 ALL CHECKS PASSED ===", flush=True)
    elif args.mode == "phase1_j0_j1":
        out = {}
        for arm, pr in (("J0", "J0"), ("J1P", "J1P"), ("J1L", "J1L")):
            out[arm] = run_arm(arm, args.steps, preset_r=pr, ds_mode="ds0", init_probs=H1_INIT, calibrate_r=False, replay_schedule=None, **common)
        (args.out_root / "j0_j1_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("=== PHASE1 J0/J1P/J1L DONE ===", flush=True)
    elif args.mode == "phase1_j2_j6":
        out = {}
        # J2 static H1 (50% of med/severe)
        out["J2"] = run_arm("J2", args.steps, preset_r=args.preset_r, ds_mode="h1_50", init_probs=H1_INIT, calibrate_r=False, replay_schedule=None, **common)
        # J3 online struct-only (no YD feedback)
        out["J3"] = run_arm("J3", args.steps, preset_r=args.preset_r, ds_mode="online", init_probs=H1_INIT, calibrate_r=False, replay_schedule=None, **common)
        # J4 online YD error feedback
        out["J4"] = run_arm("J4", args.steps, preset_r=args.preset_r, ds_mode="online", init_probs=H1_INIT, calibrate_r=False, replay_schedule=None, **common)
        # Compute J4 actual mean mixture & per-round replay schedule
        j4_rounds = [H1_INIT] + [tuple(x["new_probs"]) for x in out["J4"]["ds_log"]]
        # Rounding each mean independently can violate numpy.choice's sum-to-one check.
        mean = np.mean(j4_rounds, axis=0, dtype=np.float64)
        j4_mean = tuple((mean / mean.sum()).tolist())
        if any(abs(j4_mean[k] - H1_INIT[k]) > 1e-3 for k in range(3)):
            out["J4_static"] = run_arm("J4_static", args.steps, preset_r=args.preset_r, ds_mode="h1_50", init_probs=j4_mean, calibrate_r=False, replay_schedule=None, **common)
        else:
            print("[J4_static] Skipped (J4 mixture stayed at H1_INIT — zero feedback update!)", flush=True)
        # J5 replays J4 schedule + 7-scalar R calibration
        j4_sched = [x["new_probs"] for x in out["J4"]["ds_log"]]
        out["J5"] = run_arm("J5", args.steps, preset_r=args.preset_r, ds_mode="h1_50", init_probs=H1_INIT, calibrate_r=True, replay_schedule=j4_sched, **common)
        # J6 online YD feedback + 7-scalar R calibration
        out["J6"] = run_arm("J6", args.steps, preset_r=args.preset_r, ds_mode="online", init_probs=H1_INIT, calibrate_r=True, replay_schedule=None, **common)
        (args.out_root / "j2_j6_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("=== PHASE1 J2-J6 DONE ===", flush=True)
    else:
        run_arm(args.arm, args.steps, preset_r=args.preset_r, ds_mode=args.ds_mode, init_probs=H1_INIT, calibrate_r=args.calibrate_r, replay_schedule=None, **common)


if __name__ == "__main__":
    main()
