"""Track 1.2b: R1s-V4 Spatially-Varying Physics Calibration & Multi-Ink Geometric Decoupling.

Basis (empirically proven on 2026-12-25):
  YD-Net V7.1 P5 final_refine has eta_edge_touch = 0.656 on real FPHDR rubbings because
  `paper_bounds=(0.78, 0.96)` and `black_bounds=(0.01, 0.09)` clip real rubbing histograms
  after `gamma=1.5` (real p02 median=0.004 < 0.01, real p95 median=0.945 -> pre-gamma 0.963 > 0.96),
  forcing 2/3 global scalars to saturate against the sigmoid walls (~66.7%), while `corr(Y, D) = 0.928`
  shows incomplete decoupling of 2D ink/stain variations from 3D relief depth D.

Purpose & Controlled 3-Arm Experiment (starting from identical YD-Net V7.1 P5 best_ood.pt):
  Arm 0 (V71_P5_frozen) : Frozen V7.1 P5 baseline (bounds=(1.5..6.8, 0.78..0.96, 0.01..0.09), global paper/black).
  Arm 1 (R1s_V4a_field) : Physically calibrated bounds (1.0..8.0, 0.72..1.00, 0.00..0.14) +
                          4x4 spatially-varying (m_eff, paper, black) fields + interior prior reg.
  Arm 2 (R1s_V4b_invar) : R1s_V4a + explicit Multi-Ink Geometric Self-Consistency loss
                          ||D(R1s(H, eta_1, stain_1)) - D(R1s(H, eta_2, stain_2))||_1 on identical
                          stone relief H rendered under two distinct 2D ink/lighting/stain conditions!

Falsifiable Gates (evaluated on held-out real FPHDR val + unseen multi-ink pairs + pure-ink-spot phantom):
  1. eta_edge_touch: 0.656 -> < 0.15
  2. Real rubbing reconstruction r_obs improves cleanly
  3. Multi-ink geometric invariance MAE(D(Y1), D(Y2)) drops > 40% & pure_ink_spot leakage drops sharply
     without regressing paired 3D depth/normal accuracy!
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

# Package root contains `stele_train/` copied from stele_v71/release
PKG_ROOT = Path(__file__).resolve().parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))


class BoundedEtaHeadV4(nn.Module):
    """Spatially-varying 4x4 (m_eff, paper, black) physics head with FPHDR-calibrated bounds."""

    def __init__(
        self,
        bottleneck_ch: int,
        grid_size: int = 4,
        m_eff_bounds: tuple[float, float] = (1.0, 8.0),
        paper_bounds: tuple[float, float] = (0.72, 1.00),
        black_bounds: tuple[float, float] = (0.00, 0.14),
        m_eff_amp: float = 0.22,
        paper_amp: float = 0.08,
        black_amp: float = 0.05,
        fixed_tau: float = 0.17,
        fixed_temp: float = 0.055,
        fixed_psf: float = 0.95,
        fixed_gamma: float = 1.50,
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.m_eff_amp = float(m_eff_amp)
        self.paper_amp = float(paper_amp)
        self.black_amp = float(black_amp)
        self.register_buffer("low", torch.tensor([m_eff_bounds[0], paper_bounds[0], black_bounds[0]]))
        self.register_buffer("high", torch.tensor([m_eff_bounds[1], paper_bounds[1], black_bounds[1]]))
        self.fixed_tau = float(fixed_tau)
        self.fixed_temp = float(fixed_temp)
        self.fixed_psf = float(fixed_psf)
        self.fixed_gamma = float(fixed_gamma)
        self.global_fc = nn.Linear(bottleneck_ch, 3)
        self.grid_conv = nn.Conv2d(bottleneck_ch, 3, 1)
        # Initialize spatial modulations near zero for smooth warm-start from V7.1 P5
        nn.init.zeros_(self.grid_conv.weight)
        nn.init.zeros_(self.grid_conv.bias)

    def forward(self, z: torch.Tensor, out_size: int) -> dict[str, torch.Tensor]:
        g_raw = self.global_fc(z.mean(dim=(-2, -1))).float().sigmoid()
        vals = self.low + (self.high - self.low) * g_raw
        b = z.size(0)
        m_eff_g = vals[:, 0].view(b, 1, 1, 1)
        paper_g = vals[:, 1].view(b, 1, 1, 1)
        black_g = vals[:, 2].view(b, 1, 1, 1)

        gs = self.grid_size
        raw_grid = self.grid_conv(F.adaptive_avg_pool2d(z, (gs, gs))).float().tanh()  # [B, 3, gs, gs]
        raw_grid = raw_grid - raw_grid.mean(dim=(-2, -1), keepdim=True)
        coeff = F.interpolate(raw_grid, size=(out_size, out_size), mode="bilinear", align_corners=False)

        m_eff = (m_eff_g * (1.0 + self.m_eff_amp * coeff[:, 0:1])).clamp(0.4, 9.5)
        paper = (paper_g + self.paper_amp * coeff[:, 1:2]).clamp(0.60, 1.00)
        black = (black_g + self.black_amp * coeff[:, 2:3]).clamp(0.00, 0.25)
        # Enforce physical ordering paper > black + 0.35
        paper = torch.maximum(paper, black + 0.35).clamp(0.60, 1.00)

        edge_touch = ((g_raw < 0.02) | (g_raw > 0.98)).float().mean()
        return {
            "ink": m_eff,
            "paper": paper,
            "black": black,
            "tau": vals.new_full((b, 1, 1, 1), self.fixed_tau),
            "temp": vals.new_full((b, 1, 1, 1), self.fixed_temp),
            "psf": vals.new_full((b, 1, 1, 1), self.fixed_psf),
            "gamma": vals.new_full((b, 1, 1, 1), self.fixed_gamma),
            "stain": vals.new_zeros((b, 1, 1, 1)),
            "grid": raw_grid,
            "g_raw": g_raw,
            "m_eff_global": vals[:, 0],
            "paper_global": vals[:, 1],
            "black_global": vals[:, 2],
            "edge_touch": edge_touch,
        }


# Common CJK Buddhist/epigraphic characters for on-the-fly 2.5D stone relief synthesis
CJK_CHARS = list(
    "佛法僧般若波羅蜜多心經觀自在菩薩行深照見五蘊皆空度一切苦厄舍利子色不異空空不異色受想行識亦復如是"
    "諸法空相不生不滅不垢不淨不增不減是故空中無色無眼耳鼻舌身意無聲香味觸法無眼界乃至無意識界無無明亦無"
    "盡乃至無老死亦無苦集滅道無智亦無得以無所得故菩提薩埵依故心無罣礙無有恐怖遠離顛倒夢想究竟涅槃三世諸"
    "得阿耨多羅三藐三菩提故知是大神呪是大明呪是無上呪是無等等呪能除一切苦真實不虛故說即說揭諦波羅僧揭諦"
    "大唐貞觀開元天寶石經房山雲居寺銘墓誌銘皇帝皇后太子王公將軍刺史別駕施主功德造像記永徽麟德咸亨儀鳳"
    "天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽雲騰致雨露結為霜金生麗水玉出崑岡"
    "劍號巨闕珠稱夜光果珍李柰菜重芥薑海鹹河淡鱗潛羽翔龍師火帝鳥官人皇始制文字乃服衣裳推位讓國有虞陶唐"
    "弔民伐罪周發殷湯坐朝問道垂拱平章愛育黎首臣伏戎羌遐邇一體率賓歸王鳴鳳在竹白駒食場化被草木賴及萬方"
)


def make_synth_relief_batch(
    font_path: Path,
    batch_size: int,
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize realistic 2.5D carved stele relief D_gt [B, 1, H, W] (inward positive, 0..2.2)."""
    out = np.zeros((batch_size, 1, size, size), dtype=np.float32)
    for bi in range(batch_size):
        canvas = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(canvas)
        fsize = int(rng.integers(42, 62))
        font = ImageFont.truetype(str(font_path), fsize)
        step_x = int(fsize * rng.uniform(1.10, 1.35))
        step_y = int(fsize * rng.uniform(1.05, 1.28))
        ox = int(rng.integers(4, 24))
        oy = int(rng.integers(4, 24))
        for x in range(ox, size - fsize // 2, step_x):
            for y in range(oy, size - fsize // 2, step_y):
                if rng.random() < 0.08:
                    continue
                ch = CJK_CHARS[int(rng.integers(0, len(CJK_CHARS)))]
                draw.text((x, y), ch, fill=255, font=font)
        mask = (np.asarray(canvas, dtype=np.float32) / 255.0) > 0.25
        # V-groove distance transform depth for carved strokes (0.45..1.15)
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        d_stroke = np.clip(dist / max(2.5, float(rng.uniform(3.0, 5.5))), 0.0, 1.0) * float(rng.uniform(0.55, 1.15))

        # Add realistic subtractive flaking/spalling pits (depth 0.8..2.0) on 70% of patches
        d_dmg = np.zeros((size, size), dtype=np.float32)
        if rng.random() < 0.75:
            n_blobs = int(rng.integers(1, 5))
            for _ in range(n_blobs):
                cx = int(rng.integers(16, size - 16))
                cy = int(rng.integers(16, size - 16))
                rx = int(rng.integers(12, 48))
                ry = int(rng.integers(12, 56))
                ang = float(rng.uniform(0, 180))
                tmp = np.zeros((size, size), dtype=np.float32)
                cv2.ellipse(tmp, (cx, cy), (rx, ry), ang, 0, 360, 1.0, -1)
                tmp = cv2.GaussianBlur(tmp, (9, 9), 2.5)
                d_dmg = np.maximum(d_dmg, tmp * float(rng.uniform(0.75, 1.85)))

        # Fine stone grain roughness
        grain = cv2.GaussianBlur(rng.normal(0.0, 0.03, size=(size, size)).astype(np.float32), (3, 3), 0.8)
        d = np.clip(np.maximum(d_stroke, d_dmg) + np.maximum(0.0, grain), 0.0, 2.4)
        out[bi, 0] = d
    return out


def _render_eta(renderer: nn.Module, d_inward: torch.Tensor, eta: dict[str, torch.Tensor]) -> torch.Tensor:
    keys = ("tau", "temp", "ink", "black", "paper", "stain", "psf", "gamma")
    theta = {k: eta[k] for k in keys if k in eta}
    out = renderer(-d_inward.float(), **theta)
    return (out["I"] if isinstance(out, dict) else out[0]).clamp(0.0, 1.0)


def render_random_eta(
    renderer: nn.Module,
    d_gt: torch.Tensor,
    cr: dict,
    rng: np.random.Generator,
    add_ink_spots: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Render 2.5D stone relief D_gt through R1s with spatially-varying (m_eff, paper, black) + optional 2D ink spots."""
    B, _, H, W = d_gt.shape
    dev = d_gt.device
    m_g = torch.tensor(rng.uniform(1.6, 6.5, size=(B, 1, 1, 1)), device=dev, dtype=torch.float32)
    p_g = torch.tensor(rng.uniform(0.80, 0.99, size=(B, 1, 1, 1)), device=dev, dtype=torch.float32)
    b_g = torch.tensor(rng.uniform(0.002, 0.09, size=(B, 1, 1, 1)), device=dev, dtype=torch.float32)

    # Smooth 4x4 spatial variation in lighting/ink pressure
    g_m = torch.tensor(rng.uniform(-0.18, 0.18, size=(B, 1, 4, 4)), device=dev, dtype=torch.float32)
    g_p = torch.tensor(rng.uniform(-0.05, 0.05, size=(B, 1, 4, 4)), device=dev, dtype=torch.float32)
    g_b = torch.tensor(rng.uniform(-0.025, 0.025, size=(B, 1, 4, 4)), device=dev, dtype=torch.float32)
    m_map = (m_g * (1.0 + F.interpolate(g_m, size=(H, W), mode="bilinear", align_corners=False))).clamp(0.6, 8.5)
    p_map = (p_g + F.interpolate(g_p, size=(H, W), mode="bilinear", align_corners=False)).clamp(0.72, 1.00)
    b_map = (b_g + F.interpolate(g_b, size=(H, W), mode="bilinear", align_corners=False)).clamp(0.00, 0.14)

    # Optional pure 2D ink-blotch / missed-dab stain (ZERO change in 3D relief!)
    stain = torch.zeros((B, 1, H, W), device=dev, dtype=torch.float32)
    if add_ink_spots:
        st_np = np.zeros((B, 1, H, W), dtype=np.float32)
        for bi in range(B):
            if rng.random() < 0.70:
                for _ in range(int(rng.integers(1, 4))):
                    cx, cy = int(rng.integers(16, W - 16)), int(rng.integers(16, H - 16))
                    rx, ry = int(rng.integers(10, 36)), int(rng.integers(10, 36))
                    tmp = np.zeros((H, W), dtype=np.float32)
                    cv2.ellipse(tmp, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
                    tmp = cv2.GaussianBlur(tmp, (15, 15), 4.0)
                    amp = float(rng.uniform(-0.14, 0.22))
                    st_np[bi, 0] += tmp * amp
        stain = torch.from_numpy(st_np).to(dev)

    eta = {
        "ink": m_map,
        "paper": p_map,
        "black": b_map,
        "tau": torch.full((B, 1, 1, 1), cr["tau"], device=dev),
        "temp": torch.full((B, 1, 1, 1), cr["temp"], device=dev),
        "psf": torch.full((B, 1, 1, 1), cr["psf"], device=dev),
        "gamma": torch.full((B, 1, 1, 1), cr["gamma"], device=dev),
        "stain": stain,
    }
    return _render_eta(renderer, d_gt, eta), eta


def depth_normal_loss(d_pred: torch.Tensor, d_gt: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    l1 = F.l1_loss(d_pred, d_gt)
    gx_p = d_pred[..., :, 1:] - d_pred[..., :, :-1]
    gy_p = d_pred[..., 1:, :] - d_pred[..., :-1, :]
    gx_g = d_gt[..., :, 1:] - d_gt[..., :, :-1]
    gy_g = d_gt[..., 1:, :] - d_gt[..., :-1, :]
    l_grad = F.l1_loss(gx_p, gx_g) + F.l1_loss(gy_p, gy_g)
    # Surface normals (-gx, -gy, 1) normalized
    nx_p, ny_p = -gx_p[..., :-1, :], -gy_p[..., :, :-1]
    nx_g, ny_g = -gx_g[..., :-1, :], -gy_g[..., :, :-1]
    np_v = F.normalize(torch.stack([nx_p, ny_p, torch.ones_like(nx_p)], dim=1), dim=1)
    ng_v = F.normalize(torch.stack([nx_g, ny_g, torch.ones_like(nx_g)], dim=1), dim=1)
    cos = (np_v * ng_v).sum(dim=1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    ang_deg = float((torch.acos(cos) * (180.0 / math.pi)).mean().item())
    l_norm = (1.0 - cos).mean()
    return l1 + 0.8 * l_grad + 2.0 * l_norm, float(l1.item()), ang_deg


def _run_yd(model: nn.Module, y: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    out = model(y)
    return out["D"], out["eta"]


@torch.no_grad()
def evaluate_arm(
    model: nn.Module,
    renderer: nn.Module,
    real_val_crops: torch.Tensor,
    synth_d_val: torch.Tensor,
    synth_y1_val: torch.Tensor,
    synth_y2_val: torch.Tensor,
    phantom_flat_y: torch.Tensor,
    phantom_spot_y: torch.Tensor,
    device: torch.device,
) -> dict:
    model.eval()
    # 1. Held-out real FPHDR rubbings: eta_edge_touch & r_obs & physical gauge check
    edge_vals, robs_vals, corr_yd_vals, d_real_samples = [], [], [], []
    bs = 8
    for i in range(0, len(real_val_crops), bs):
        yb = real_val_crops[i : i + bs].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            d_p, eta_p = _run_yd(model, yb)
        d_f = d_p.float()
        d_real_samples.append(d_f.flatten()[::16].cpu().numpy())
        y_rec = _render_eta(renderer, d_f, eta_p)
        robs_vals.append(float(F.l1_loss(y_rec, yb).item()))
        edge_vals.append(float(eta_p["edge_touch"].item()))
        # Per-patch corr(Y, D)
        for bi in range(yb.size(0)):
            yv = yb[bi].flatten().float().cpu().numpy()
            dv = d_f[bi].flatten().cpu().numpy()
            if yv.std() > 1e-4 and dv.std() > 1e-4:
                corr_yd_vals.append(float(np.corrcoef(yv, dv)[0, 1]))
    d_real_all = np.concatenate(d_real_samples)

    # 2. Unseen synthetic paired depth/normal & multi-ink invariance |D(Y1) - D(Y2)|
    l1_list, ang_list, inv_list = [], [], []
    for i in range(0, len(synth_d_val), bs):
        dg = synth_d_val[i : i + bs].to(device)
        y1 = synth_y1_val[i : i + bs].to(device)
        y2 = synth_y2_val[i : i + bs].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            d1, _ = _run_yd(model, y1)
            d2, _ = _run_yd(model, y2)
        _, l1_1, ang_1 = depth_normal_loss(d1.float(), dg)
        _, l1_2, ang_2 = depth_normal_loss(d2.float(), dg)
        l1_list.append(0.5 * (l1_1 + l1_2))
        ang_list.append(0.5 * (ang_1 + ang_2))
        inv_list.append(float(F.l1_loss(d1.float(), d2.float()).item()))

    # 3. Pure 2D ink-spot phantom test: flat stone + pure 2D bright/dark blotch (true D == 0!)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        d_flat, _ = _run_yd(model, phantom_flat_y.to(device))
        d_spot, _ = _run_yd(model, phantom_spot_y.to(device))
    phantom_leak = float((d_spot.float() - d_flat.float()).abs().mean().item())
    phantom_spot_p95 = float(torch.quantile((d_spot.float() - d_flat.float()).abs().flatten(), 0.95).item())

    return {
        "real_eta_edge_touch": round(float(np.mean(edge_vals)), 4),
        "real_r_obs_l1": round(float(np.mean(robs_vals)), 5),
        "real_corr_Y_D": round(float(np.mean(corr_yd_vals)), 4),
        "real_D_p15": round(float(np.quantile(d_real_all, 0.15)), 4),
        "real_D_p90": round(float(np.quantile(d_real_all, 0.90)), 4),
        "synth_depth_l1": round(float(np.mean(l1_list)), 5),
        "synth_normal_deg": round(float(np.mean(ang_list)), 3),
        "multi_ink_invariance_l1": round(float(np.mean(inv_list)), 5),
        "phantom_ink_spot_mean_leak": round(phantom_leak, 5),
        "phantom_ink_spot_p95_leak": round(phantom_spot_p95, 5),
    }


def load_real_crops(folder: Path, crop_size: int, n_crops: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    files = sorted(folder.glob("*.npy"))
    crops = []
    for k in range(n_crops):
        arr = np.load(files[k % len(files)]).astype(np.float32) / 255.0
        H, W = arr.shape
        if H < crop_size or W < crop_size:
            arr = cv2.resize(arr, (max(W, crop_size), max(H, crop_size)))
            H, W = arr.shape
        y0 = int(rng.integers(0, H - crop_size + 1))
        x0 = int(rng.integers(0, W - crop_size + 1))
        crops.append(arr[y0 : y0 + crop_size, x0 : x0 + crop_size][None])
    return torch.from_numpy(np.stack(crops, axis=0))


def apply_smooth_photometric_ramp(y: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Apply random smooth 4x4 2D illumination/ink-roller contrast & offset ramp (ZERO 3D geometry change)."""
    B, _, H, W = y.shape
    dev = y.device
    a_g = torch.tensor(rng.uniform(0.78, 1.22, size=(B, 1, 4, 4)), device=dev, dtype=torch.float32)
    b_g = torch.tensor(rng.uniform(-0.10, 0.12, size=(B, 1, 4, 4)), device=dev, dtype=torch.float32)
    a_map = F.interpolate(a_g, size=(H, W), mode="bilinear", align_corners=False)
    b_map = F.interpolate(b_g, size=(H, W), mode="bilinear", align_corners=False)
    return (y.float() * a_map + b_map).clamp(0.0, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--only-arm3-real-invar", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(args.pkg_dir))
    # Allow running standalone without pulling full simulator_v3 (only BOUNDS from rubbing_cpu is needed by inverse.py)
    import types
    if "benchmarks.stele_joint_eval.degradation_sim.simulator_v3" not in sys.modules:
        try:
            import benchmarks.stele_joint_eval.degradation_sim.simulator_v3  # noqa: F401
        except ModuleNotFoundError:
            for mod_name in (
                "benchmarks",
                "benchmarks.stele_joint_eval",
                "benchmarks.stele_joint_eval.degradation_sim",
                "benchmarks.stele_joint_eval.degradation_sim.simulator_v3",
            ):
                sys.modules.setdefault(mod_name, types.ModuleType(mod_name))
            class _AnyAttrMeta(type):
                def __getattr__(cls, _name):
                    return None

            class _StubScene(metaclass=_AnyAttrMeta):
                pass

            sys.modules["benchmarks.stele_joint_eval.degradation_sim.simulator_v3"].FractureFloorScene = _StubScene
            sys.modules["benchmarks.stele_joint_eval.degradation_sim.simulator_v3"]._field = None
    from stele_train.rubbing_torch import Renderer
    from stele_train.yd_net import YDNet

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    cr = json.loads((args.pkg_dir / "identity.json").read_text())["cr"]
    ckpt = torch.load(args.pkg_dir / "best_ood.pt", map_location="cpu", weights_only=False)
    renderer = Renderer(mode="R1s", fast=True, eps=0.08, drop=0.75).to(device).eval()

    # Build frozen validation sets (zero leakage!)
    rng_val = np.random.default_rng(2026)
    real_val_crops = load_real_crops(args.pkg_dir / "real_val", args.crop_size, n_crops=64, seed=2026)
    synth_d_val = torch.from_numpy(make_synth_relief_batch(args.pkg_dir / "simkai.ttf", 32, args.crop_size, rng_val))
    with torch.no_grad():
        synth_y1_val, _ = render_random_eta(renderer, synth_d_val.to(device), cr, rng_val, add_ink_spots=False)
        synth_y2_val, _ = render_random_eta(renderer, synth_d_val.to(device), cr, rng_val, add_ink_spots=True)
        synth_y1_val, synth_y2_val = synth_y1_val.cpu(), synth_y2_val.cpu()
        # Phantom pure-2D-ink-spot test: zero 3D relief (flat stone) with vs without 2D white/gray blotch!
        d_zero = torch.zeros((8, 1, args.crop_size, args.crop_size), device=device)
        pf_rng = np.random.default_rng(999)
        phantom_flat_y, eta_p = render_random_eta(renderer, d_zero, cr, pf_rng, add_ink_spots=False)
        # Add strong 2D bright/dark blotch directly to stain (ZERO 3D relief!)
        st = np.zeros((8, 1, args.crop_size, args.crop_size), dtype=np.float32)
        for bi in range(8):
            cv2.circle(st[bi, 0], (args.crop_size // 2, args.crop_size // 2), 36, 1.0, -1)
            st[bi, 0] = cv2.GaussianBlur(st[bi, 0], (21, 21), 6.0) * 0.35
        eta_p["stain"] = torch.from_numpy(st).to(device)
        phantom_spot_y = _render_eta(renderer, d_zero, eta_p).cpu()
        phantom_flat_y = phantom_flat_y.cpu()

    def build_model(v4_head: bool) -> nn.Module:
        m = YDNet(
            channels=(48, 96, 192, 384, 512),
            attention=True,
            use_grid=True,
            grid_amp=0.12,
            grid_size=8,
            eta_defaults={"fixed_tau": cr["tau"], "fixed_temp": cr["temp"], "fixed_psf": cr["psf"], "fixed_gamma": cr["gamma"]},
        )
        m.load_state_dict(ckpt["ema"], strict=True)
        if v4_head:
            m.eta = BoundedEtaHeadV4(
                bottleneck_ch=512,
                grid_size=4,
                fixed_tau=cr["tau"],
                fixed_temp=cr["temp"],
                fixed_psf=cr["psf"],
                fixed_gamma=cr["gamma"],
            )
        return m.to(device)

    results = {}

    # Arm 0: Frozen V7.1 P5 Baseline
    m0 = build_model(v4_head=False)
    r0 = evaluate_arm(m0, renderer, real_val_crops, synth_d_val, synth_y1_val, synth_y2_val, phantom_flat_y, phantom_spot_y, device)
    results["Arm0_V71_P5_frozen"] = r0
    print(f"=== [Arm0_V71_P5_frozen] {json.dumps(r0)} ===", flush=True)
    del m0
    torch.cuda.empty_cache()

    # Load real train pool into RAM
    real_tr_arrs = [np.load(f).astype(np.float32) / 255.0 for f in sorted((args.pkg_dir / "real_train").glob("*.npy"))]

    arm_schedule = (
        [("Arm3_R1s_V4c_native512_real_invar", True, True)]
        if args.only_arm3_real_invar
        else [("Arm1_R1s_V4a_field", False, False), ("Arm2_R1s_V4b_invar", True, False)]
    )

    for arm_name, use_invar, use_real_invar in arm_schedule:
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        model = build_model(v4_head=True)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
        t0 = time.time()
        print(f"\n===== [{arm_name}] steps={args.steps} crop={args.crop_size} use_invar={use_invar} use_real_invar={use_real_invar} =====", flush=True)

        for step in range(1, args.steps + 1):
            model.train()
            # Sample synthetic relief batch
            d_gt = torch.from_numpy(make_synth_relief_batch(args.pkg_dir / "simkai.ttf", args.batch_size, args.crop_size, rng)).to(device)
            with torch.no_grad():
                y1, _ = render_random_eta(renderer, d_gt, cr, rng, add_ink_spots=False)
                y2, _ = render_random_eta(renderer, d_gt, cr, rng, add_ink_spots=use_invar)

            # Sample real FPHDR crops
            rc = []
            for _ in range(args.batch_size):
                arr = real_tr_arrs[int(rng.integers(0, len(real_tr_arrs)))]
                H, W = arr.shape
                if H < args.crop_size or W < args.crop_size:
                    arr = cv2.resize(arr, (max(W, args.crop_size), max(H, args.crop_size)))
                    H, W = arr.shape
                y0 = int(rng.integers(0, H - args.crop_size + 1))
                x0 = int(rng.integers(0, W - args.crop_size + 1))
                rc.append(arr[y0 : y0 + args.crop_size, x0 : x0 + args.crop_size][None])
            y_real = torch.from_numpy(np.stack(rc, axis=0)).to(device)
            y_real_ramp = apply_smooth_photometric_ramp(y_real, rng) if use_real_invar else None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d_p1, eta_p1 = _run_yd(model, y1)
                d_pr, eta_pr = _run_yd(model, y_real)
                if use_invar:
                    d_p2, _ = _run_yd(model, y2)
                if use_real_invar:
                    d_pr_ramp, _ = _run_yd(model, y_real_ramp)

            loss_sup, _, _ = depth_normal_loss(d_p1.float(), d_gt)
            y_rec_r = _render_eta(renderer, d_pr.float(), eta_pr)
            loss_robs = F.l1_loss(y_rec_r, y_real)
            # Gauge anchor: R1s gap = close(H)-H is shift-invariant, so anchor intact stone floor (p15) to D=0!
            d_r_p15 = torch.quantile(d_pr.float().flatten(1), 0.15, dim=1)
            loss_gauge = d_r_p15.abs().mean() + F.relu(-d_pr.float()).mean() * 2.0
            # Gentle interior prior on g_raw to keep parameters away from hard sigmoid walls unless physically needed
            g_r = eta_pr["g_raw"]
            loss_edge_reg = F.relu(0.05 - g_r).mean() + F.relu(g_r - 0.95).mean()
            loss_grid_reg = eta_pr["grid"].pow(2).mean()

            loss = loss_sup + 0.35 * loss_robs + 0.50 * loss_gauge + 0.15 * loss_edge_reg + 0.02 * loss_grid_reg
            if use_invar:
                loss_sup2, _, _ = depth_normal_loss(d_p2.float(), d_gt)
                loss_inv = F.l1_loss(d_p1.float(), d_p2.float())
                loss = 0.5 * loss_sup + 0.5 * loss_sup2 + 0.60 * loss_inv + 0.35 * loss_robs + 0.50 * loss_gauge + 0.15 * loss_edge_reg + 0.02 * loss_grid_reg
            if use_real_invar:
                loss = loss + 0.45 * F.l1_loss(d_pr_ramp.float(), d_pr.float().detach())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            if step in (100, 300, 600, 900, args.steps):
                ev = evaluate_arm(model, renderer, real_val_crops, synth_d_val, synth_y1_val, synth_y2_val, phantom_flat_y, phantom_spot_y, device)
                print(
                    f"[{arm_name}] step={step:04d}/{args.steps} ({time.time()-t0:.0f}s) | "
                    f"edge_touch={ev['real_eta_edge_touch']:.4f} r_obs={ev['real_r_obs_l1']:.5f} "
                    f"corrYD={ev['real_corr_Y_D']:.4f} | d_l1={ev['synth_depth_l1']:.4f} "
                    f"ang={ev['synth_normal_deg']:.2f}deg | inv_l1={ev['multi_ink_invariance_l1']:.4f} "
                    f"spot_leak={ev['phantom_ink_spot_mean_leak']:.4f}",
                    flush=True,
                )

        ev_final = evaluate_arm(model, renderer, real_val_crops, synth_d_val, synth_y1_val, synth_y2_val, phantom_flat_y, phantom_spot_y, device)
        results[arm_name] = ev_final
        torch.save({"model": model.state_dict(), "metrics": ev_final}, args.out_dir / f"{arm_name}.pt")
        (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        del model
        torch.cuda.empty_cache()

    print("\n=== R1s-V4 PHYSICS CALIBRATION COMPLETE ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
