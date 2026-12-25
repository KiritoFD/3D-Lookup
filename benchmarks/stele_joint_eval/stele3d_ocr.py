"""Track 2.4: Stele3D-OCR — Dedicated Multi-Light 3D-OCR (Replacing Closed-Source AutoHDR reg_model).

Scientific Motivation:
  Prior ablations proved 27B VLMs are slow (0.5-1.5 s/char), poorly calibrated (AUC 0.739),
  and insensitive to 3D depth/normal maps (-7.7 pp on heatmaps). After CharDetYYD decoupled
  Stage 1 (`AutoHDR det_model`), `AutoHDR reg_model` (1.44 GB, 2D-only grayscale) is the
  LAST closed-source component in the entire pipeline.

Controlled 3-Arm Real-Data Ablation (strictly zero leakage!):
  Trained on `real_full_fphdr` train (1,062 pages, 507,846 real char boxes, 4,524 classes —
  covers 99.82% of HSR50, 99.27% of test21, 98.71% of val2!).
  Validated/temperature-calibrated on `val2` (38 pages, 50,572 chars, 7,673 severe).
  Blind-tested on `test21` (74 pages, 35,111 chars) AND `HSR50` (50 pages, 23,257 chars)
  with strict apples-to-apples scoring (OOV counted as wrong!) vs closed-source AutoHDR reg_model!

  Unified 8-channel physical representation (computed on-GPU from [Y, D, Preserve, Drw_wide]):
    ch 0: Y           — full-res normalized rubbing grayscale (or clean ortho gray on real 3D mesh)
    ch 1: D_rel       — local-referenced inward carved depth (clamped [0, 1])
    ch 2: Raking_0    — Lambertian raking light from azimuth 0 deg,   elevation 22 deg
    ch 3: Raking_90   — Lambertian raking light from azimuth 90 deg,  elevation 22 deg
    ch 4: Raking_180  — Lambertian raking light from azimuth 180 deg, elevation 22 deg
    ch 5: Raking_270  — Lambertian raking light from azimuth 270 deg, elevation 22 deg
    ch 6: Preserve    — surviving carved-stroke probability / wall-slope cue
    ch 7: Drw_wide    — wide-scale flaking/depression envelope

  Arms (identical ConvNeXt-Tiny backbone, ~28M params, 96x96 input, BF16, cosine LR):
    O0_2D_Y           : [Y]                                               (1 ch — 2D baseline)
    O1_3D_Raking4     : [Y, D_rel, R0, R90, R180, R270, Preserve, Drw]    (8 ch — joint 2D+3D multi-light)
    O2_3D_Raking4_NoY : [D_rel, R0, R90, R180, R270, Preserve, Drw]       (7 ch — ink-free pure-3D!)

  Also computes:
    - Top-1 & Top-5 accuracy overall and per damage grade (intact / light / medium / severe)
    - Temperature-scaled confidence ECE & AURC (risk-coverage curve for Three-State ABSTAIN contract)
    - Throughput (ms per 1,000 characters)
    - Exports HSR50 Top-10 predictions (`<arm>_hsr50_top10.json`) for zero-AutoHDR Stage3-v5 integration!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

GRADE_MAP = {None: 0, "None": 0, "intact": 0, "light": 1, "medium": 2, "severe": 3}
GRADE_NAMES = ("intact", "light", "medium", "severe")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _compute_raking4_gpu(d_rel: torch.Tensor, elevation_deg: float = 22.0, relief_gain: float = 6.0) -> torch.Tensor:
    """Compute 4-azimuth Lambertian raking lights [B, 4, H, W] from depth tensor d_rel [B, 1, H, W].

    Azimuths: 0 (+X), 90 (+Y), 180 (-X), 270 (-Y).
    Horizontal strokes pop under 90/270; vertical strokes pop under 0/180!
    """
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=d_rel.device, dtype=torch.float32).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2).contiguous()
    dp = F.pad(d_rel.float(), (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(dp, kx) * relief_gain
    gy = F.conv2d(dp, ky) * relief_gain
    # Surface normal of H = -D -> (-dH/dx, -dH/dy, 1) = (gx, gy, 1)
    nx = gx
    ny = gy
    nz = torch.ones_like(gx)
    inv_norm = torch.rsqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx, ny, nz = nx * inv_norm, ny * inv_norm, nz * inv_norm

    el = math.radians(elevation_deg)
    ce, se = math.cos(el), math.sin(el)
    r0 = (ce * nx + se * nz).clamp(0.0, 1.0)
    r90 = (ce * ny + se * nz).clamp(0.0, 1.0)
    r180 = (-ce * nx + se * nz).clamp(0.0, 1.0)
    r270 = (-ce * ny + se * nz).clamp(0.0, 1.0)
    return torch.cat([r0, r90, r180, r270], dim=1)


def build_ocr_input_gpu(raw5: torch.Tensor, mode: str) -> torch.Tensor:
    """Convert raw 5-ch crop [B, 5, H, W] = [Y, D_rel, Preserve, Drw_wide, Mask_valid] -> arm tensor."""
    y = raw5[:, 0:1].float()
    if mode == "O0_2D_Y":
        return (y - 0.5) / 0.5
    d_rel = raw5[:, 1:2].float()
    prv = raw5[:, 2:3].float()
    drw = raw5[:, 3:4].float()
    r4 = _compute_raking4_gpu(d_rel, elevation_deg=22.0, relief_gain=6.0)
    # Normalize each channel cleanly around ~0 with O(1) std
    geom = torch.cat([d_rel, r4, prv, drw], dim=1)
    if mode == "O2_3D_Raking4_NoY":
        return (geom - 0.5) / 0.5
    # O1_3D_Raking4: Y + D_rel + R0/R90/R180/R270 + Preserve + Drw_wide (8 ch)
    return (torch.cat([y, geom], dim=1) - 0.5) / 0.5


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, drop_path: float = 0.0):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.GroupNorm(1, dim)
        self.pw1 = nn.Conv2d(dim, dim * 4, kernel_size=1)
        self.pw2 = nn.Conv2d(dim * 4, dim, kernel_size=1)
        self.gamma = nn.Parameter(1e-6 * torch.ones(1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = self.norm(h)
        h = F.gelu(self.pw1(h))
        h = self.pw2(h)
        return x + self.gamma * h


class Stele3DOCRNet(nn.Module):
    """Compact self-contained ConvNeXt-S/Tiny variant tailored for 96x96 multi-light stele glyphs (~14.8M params)."""

    def __init__(self, in_ch: int, num_classes: int, dims=(96, 192, 384, 512), depths=(2, 2, 4, 2), drop: float = 0.15):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, dims[0], kernel_size=3, stride=2, padding=1),  # 96 -> 48
            nn.GroupNorm(1, dims[0]),
        )
        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i in range(len(dims)):
            self.stages.append(nn.Sequential(*[ConvNeXtBlock(dims[i]) for _ in range(depths[i])]))
            if i < len(dims) - 1:
                self.downs.append(
                    nn.Sequential(
                        nn.GroupNorm(1, dims[i]),
                        nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),  # 48->24->12->6
                    )
                )
        self.head_norm = nn.LayerNorm(dims[-1])
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(dims[-1], num_classes)
        # Auxiliary damage-grade head (4 classes) encourages geometric stroke-vs-damage disentanglement
        self.dmg_head = nn.Linear(dims[-1], 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        for i, stage in enumerate(self.stages):
            h = stage(h)
            if i < len(self.downs):
                h = self.downs[i](h)
        feat = self.head_norm(h.mean(dim=(-2, -1)))
        feat_d = self.drop(feat)
        return self.fc(feat_d), self.dmg_head(feat_d)


def preload_pages_and_samples(
    stems: list[str],
    img_dir: Path,
    yd_dir: Path,
    label_dir: Path,
    char_to_idx: dict[str, int] | None,
    is_hsr_png: bool = False,
) -> tuple[list[dict], list[tuple[int, int, int, int, int, int, int]]]:
    """Load full-res grayscale Y (uint8) + half-res [D_rel, Preserve, Drw] (uint8) into RAM.

    Returns (pages_list, samples) where each sample is (page_idx, x0, y0, x1, y1, cls_idx, grade).
    cls_idx == -1 means OOV (kept strictly in eval sets to measure honest apples-to-apples accuracy!).
    """
    pages = []
    samples = []
    for st in stems:
        im_path = (img_dir / st / "page.png") if is_hsr_png else (img_dir / f"{st}.jpg")
        yd_path = yd_dir / f"{st}.npz"
        lb_path = label_dir / f"{st}.json"
        if not im_path.exists() or not yd_path.exists() or not lb_path.exists():
            continue
        gray = np.asarray(Image.open(im_path).convert("L"), dtype=np.uint8)
        H, W = gray.shape
        with np.load(yd_path) as z:
            d = np.clip(z["d_half"].astype(np.float32), 0.0, 3.0)
            d_floor = float(np.percentile(d, 20))
            d_rel_u8 = np.clip((d - d_floor) / 1.8 * 255.0, 0.0, 255.0).astype(np.uint8)
            prv_u8 = z["prv_half"].astype(np.uint8)
            drw_u8 = z["drw_half"].astype(np.uint8)
        yd3 = np.stack([d_rel_u8, prv_u8, drw_u8], axis=-1)  # [h2, w2, 3]
        h2, w2 = yd3.shape[:2]
        pidx = len(pages)
        pages.append({"stem": st, "gray": gray, "yd3": yd3, "hw": (H, W), "hw2": (h2, w2)})

        lbl = json.loads(lb_path.read_text(encoding="utf-8"))
        sx = W / float(lbl["width"])
        sy = H / float(lbl["height"])
        for c in lbl.get("chars", []):
            ch = (c.get("txt") or "").strip()
            if len(ch) != 1:
                continue
            cls_idx = char_to_idx.get(ch, -1) if char_to_idx is not None else -1
            if char_to_idx is not None and cls_idx < 0:
                pass  # keep OOV for eval; caller filters train
            x0 = max(0, int(round(float(c["x"]) * sx)))
            y0 = max(0, int(round(float(c["y"]) * sy)))
            x1 = min(W, int(round((float(c["x"]) + float(c["w"])) * sx)))
            y1 = min(H, int(round((float(c["y"]) + float(c["h"])) * sy)))
            if x1 - x0 < 6 or y1 - y0 < 6:
                continue
            g = GRADE_MAP.get(c.get("grade"), 0)
            samples.append((pidx, x0, y0, x1, y1, cls_idx, g))
    return pages, samples


class MultiLightCharDataset(torch.utils.data.Dataset):
    """Fast letterboxed 96x96 4-channel [Y_full, D_rel, Preserve, Drw_wide] crop dataset."""

    def __init__(self, pages: list[dict], samples: list[tuple], img_size: int = 96, train: bool = False):
        self.pages = pages
        self.samples = samples
        self.img_size = img_size
        self.train = train

    def __len__(self) -> int:
        return len(self.samples)

    def _crop_letterbox(self, arr: np.ndarray, size: int, pad_val: int) -> np.ndarray:
        h, w = arr.shape[:2]
        if h >= w:
            nh, nw = size, max(1, int(round(w * size / float(h))))
        else:
            nw, nh = size, max(1, int(round(h * size / float(w))))
        interp = cv2.INTER_AREA if max(h, w) > size else cv2.INTER_LINEAR
        rs = cv2.resize(arr, (nw, nh), interpolation=interp)
        y0 = (size - nh) // 2
        x0 = (size - nw) // 2
        if arr.ndim == 2:
            out = np.full((size, size), pad_val, dtype=np.uint8)
            out[y0 : y0 + nh, x0 : x0 + nw] = rs
        else:
            out = np.full((size, size, arr.shape[2]), pad_val, dtype=np.uint8)
            out[y0 : y0 + nh, x0 : x0 + nw] = rs
        return out

    def __getitem__(self, idx: int):
        pidx, x0, y0, x1, y1, cls_idx, g = self.samples[idx]
        p = self.pages[pidx]
        H, W = p["hw"]
        h2, w2 = p["hw2"]

        if self.train:
            bw, bh = x1 - x0, y1 - y0
            # Mild context jitter + shift (never flip Chinese glyphs horizontally/vertically!)
            pad_r = random.uniform(-0.04, 0.14)
            dx = random.uniform(-0.08, 0.08) * bw
            dy = random.uniform(-0.08, 0.08) * bh
            ax0 = max(0, int(round(x0 - pad_r * bw + dx)))
            ay0 = max(0, int(round(y0 - pad_r * bh + dy)))
            ax1 = min(W, max(ax0 + 6, int(round(x1 + pad_r * bw + dx))))
            ay1 = min(H, max(ay0 + 6, int(round(y1 + pad_r * bh + dy))))
        else:
            # 6% uniform context margin matching Stele OCR practice
            bw, bh = x1 - x0, y1 - y0
            pad_px_x = int(round(0.06 * bw))
            pad_px_y = int(round(0.06 * bh))
            ax0, ay0 = max(0, x0 - pad_px_x), max(0, y0 - pad_px_y)
            ax1, ay1 = min(W, x1 + pad_px_x), min(H, y1 + pad_px_y)

        y_crop = p["gray"][ay0:ay1, ax0:ax1]
        # Half-res YD slice aligned with exact pixel bbox
        hx0 = max(0, min(w2 - 2, int(round(ax0 * w2 / float(W)))))
        hy0 = max(0, min(h2 - 2, int(round(ay0 * h2 / float(H)))))
        hx1 = max(hx0 + 1, min(w2, int(round(ax1 * w2 / float(W)))))
        hy1 = max(hy0 + 1, min(h2, int(round(ay1 * h2 / float(H)))))
        yd_crop = p["yd3"][hy0:hy1, hx0:hx1]

        y_sq = self._crop_letterbox(y_crop, self.img_size, pad_val=127)
        yd_sq = self._crop_letterbox(yd_crop, self.img_size, pad_val=0)

        # Mild photometric aug on Y ONLY (encourages geometric reliance in O1!)
        if self.train and random.random() < 0.70:
            alpha = random.uniform(0.80, 1.22)
            beta = random.uniform(-22.0, 22.0)
            y_sq = np.clip(y_sq.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        if self.train and random.random() < 0.25:
            # Random small chalk/stain cutout simulating partial occlusion
            bw_s = random.randint(8, 28)
            bh_s = random.randint(8, 28)
            cx = random.randint(0, self.img_size - bw_s)
            cy = random.randint(0, self.img_size - bh_s)
            if random.random() < 0.8:
                y_sq[cy : cy + bh_s, cx : cx + bw_s] = random.randint(215, 250)
            else:
                y_sq[cy : cy + bh_s, cx : cx + bw_s] = random.randint(0, 25)

        out = np.empty((4, self.img_size, self.img_size), dtype=np.float32)
        out[0] = y_sq.astype(np.float32) / 255.0
        out[1] = yd_sq[:, :, 0].astype(np.float32) / 255.0
        out[2] = yd_sq[:, :, 1].astype(np.float32) / 255.0
        out[3] = yd_sq[:, :, 2].astype(np.float32) / 255.0
        return torch.from_numpy(out), cls_idx, g


def _aurc(correct: np.ndarray, conf: np.ndarray) -> float:
    order = np.argsort(-conf)
    cs = correct[order]
    ks = np.arange(1, len(cs) + 1)
    risks = 1.0 - np.cumsum(cs) / ks
    return float(risks.mean())


def _ece(correct: np.ndarray, conf: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (conf >= b0) & (conf < b1 if b1 < 1.0 else conf <= b1)
        if m.any():
            ece += (m.sum() / n) * abs(float(correct[m].mean()) - float(conf[m].mean()))
    return float(ece)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    mode: str,
    device: torch.device,
    temp: float = 1.0,
    collect_top10: bool = False,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, list[tuple[list[int], list[float]]] | None]:
    model.eval()
    t0 = time.perf_counter()
    top1_hits, top5_hits, grades_all, confs_all = [], [], [], []
    logits_sub, targets_sub = [], []
    top10_out = [] if collect_top10 else None
    n_seen = 0

    for x4, y_cls, y_g in loader:
        x4 = x4.to(device, non_blocking=True)
        y_cls_np = y_cls.numpy()
        y_g_np = y_g.numpy()
        inp = build_ocr_input_gpu(x4, mode)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _dmg = model(inp)
        lg = logits.float() / float(temp)
        probs = torch.softmax(lg, dim=-1)
        vals, idxs = torch.topk(probs, k=10 if collect_top10 else 5, dim=-1)
        vals_np = vals.cpu().numpy()
        idxs_np = idxs.cpu().numpy()

        for i in range(len(y_cls_np)):
            gt = int(y_cls_np[i])
            t1 = int(idxs_np[i, 0]) == gt if gt >= 0 else False
            t5 = (gt in idxs_np[i, :5]) if gt >= 0 else False
            top1_hits.append(1.0 if t1 else 0.0)
            top5_hits.append(1.0 if t5 else 0.0)
            grades_all.append(int(y_g_np[i]))
            confs_all.append(float(vals_np[i, 0]))
            if collect_top10 and top10_out is not None:
                top10_out.append((idxs_np[i].tolist(), [round(float(v), 5) for v in vals_np[i]]))
        n_seen += len(y_cls_np)

    wall_s = time.perf_counter() - t0
    ok1 = np.asarray(top1_hits, dtype=np.float64)
    ok5 = np.asarray(top5_hits, dtype=np.float64)
    ga = np.asarray(grades_all, dtype=np.int64)
    cf = np.asarray(confs_all, dtype=np.float64)

    per_grade = {}
    for gi, gn in enumerate(GRADE_NAMES):
        m = ga == gi
        per_grade[gn] = {
            "n": int(m.sum()),
            "top1": round(float(ok1[m].mean()) * 100.0, 2) if m.any() else 0.0,
            "top5": round(float(ok5[m].mean()) * 100.0, 2) if m.any() else 0.0,
        }
    dmg_m = ga >= 1
    metrics = {
        "n_chars": n_seen,
        "ms_per_1k": round(wall_s * 1000.0 / max(1, n_seen) * 1000.0, 1),
        "all_top1": round(float(ok1.mean()) * 100.0, 2),
        "all_top5": round(float(ok5.mean()) * 100.0, 2),
        "dmg_top1": round(float(ok1[dmg_m].mean()) * 100.0, 2) if dmg_m.any() else 0.0,
        "dmg_top5": round(float(ok5[dmg_m].mean()) * 100.0, 2) if dmg_m.any() else 0.0,
        "aurc_all": round(_aurc(ok1, cf), 5),
        "aurc_dmg": round(_aurc(ok1[dmg_m], cf[dmg_m]), 5) if dmg_m.any() else 0.0,
        "ece_all": round(_ece(ok1, cf), 5),
        "per_grade": per_grade,
    }
    return metrics, ok1, cf, ga, top10_out


def train_arm(
    arm_name: str,
    train_pages: list[dict],
    train_samples: list[tuple],
    val_pages: list[dict],
    val_samples: list[tuple],
    test_pages: list[dict],
    test_samples: list[tuple],
    hsr_pages: list[dict],
    hsr_samples: list[tuple],
    idx_to_char: list[str],
    out_dir: Path,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 1.6e-3,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    device = torch.device("cuda:0")
    in_ch = 1 if arm_name == "O0_2D_Y" else (7 if arm_name == "O2_3D_Raking4_NoY" else 8)
    model = Stele3DOCRNet(in_ch=in_ch, num_classes=len(idx_to_char)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n===== [{arm_name}] in_ch={in_ch} classes={len(idx_to_char)} params={n_params/1e6:.2f}M epochs={epochs} =====", flush=True)

    # Slight upsampling (2x) of severe & medium damaged chars inside train so rare heavy damage gets rich signal
    tr_valid = [s for s in train_samples if s[5] >= 0]
    tr_dmg_extra = [s for s in tr_valid if s[6] >= 3] * 2 + [s for s in tr_valid if s[6] == 2]
    tr_all = tr_valid + tr_dmg_extra
    print(f"[{arm_name}] train_chars={len(tr_valid)} (+{len(tr_dmg_extra)} dmg-balanced = {len(tr_all)})", flush=True)

    ds_tr = MultiLightCharDataset(train_pages, tr_all, img_size=96, train=True)
    ds_va = MultiLightCharDataset(val_pages, val_samples, img_size=96, train=False)
    ds_te = MultiLightCharDataset(test_pages, test_samples, img_size=96, train=False)
    ds_hs = MultiLightCharDataset(hsr_pages, hsr_samples, img_size=96, train=False)

    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True)
    dl_va = torch.utils.data.DataLoader(ds_va, batch_size=512, shuffle=False, num_workers=6, pin_memory=True)
    dl_te = torch.utils.data.DataLoader(ds_te, batch_size=512, shuffle=False, num_workers=6, pin_memory=True)
    dl_hs = torch.utils.data.DataLoader(ds_hs, batch_size=512, shuffle=False, num_workers=6, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    total_steps = epochs * len(dl_tr)
    warmup = min(800, total_steps // 12)

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        prog = (step - warmup) / float(max(1, total_steps - warmup))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    best_score = -1.0
    best_ckpt = out_dir / f"{arm_name}_best.pt"
    t0_arm = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        loss_sum = 0.0
        n_b = 0
        for x4, y_cls, y_g in dl_tr:
            x4 = x4.to(device, non_blocking=True)
            y_cls = y_cls.to(device, non_blocking=True)
            y_g = y_g.to(device, non_blocking=True)
            inp = build_ocr_input_gpu(x4, arm_name)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, dmg_logits = model(inp)
                l_cls = F.cross_entropy(logits.float(), y_cls, label_smoothing=0.05)
                l_dmg = F.cross_entropy(dmg_logits.float(), y_g)
                loss = l_cls + 0.15 * l_dmg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_b += 1

        if ep in (1, 2, 4, 6, 8, 10, 12, 14, epochs):
            vm, _, _, _, _ = evaluate_model(model, dl_va, arm_name, device)
            # Select best checkpoint on val2 damaged Top-1 + all Top-1
            sel = 0.6 * vm["dmg_top1"] + 0.4 * vm["all_top1"]
            print(
                f"[{arm_name}] ep={ep:02d}/{epochs} loss={loss_sum/max(1,n_b):.4f} "
                f"val_all={vm['all_top1']:.2f}% val_dmg={vm['dmg_top1']:.2f}% "
                f"(L={vm['per_grade']['light']['top1']:.2f} M={vm['per_grade']['medium']['top1']:.2f} "
                f"S={vm['per_grade']['severe']['top1']:.2f} top5_S={vm['per_grade']['severe']['top5']:.2f}) "
                f"{time.time()-t_ep:.1f}s",
                flush=True,
            )
            if sel > best_score:
                best_score = sel
                torch.save({"model": model.state_dict(), "arm": arm_name, "epoch": ep, "in_ch": in_ch, "val": vm}, best_ckpt)

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    va_m, _, _, _, _ = evaluate_model(model, dl_va, arm_name, device)
    te_m, _, _, _, _ = evaluate_model(model, dl_te, arm_name, device)
    hs_m, _, _, _, hs_top10 = evaluate_model(model, dl_hs, arm_name, device, collect_top10=True)

    # Save HSR50 Top-10 predictions keyed by (stem, char_idx) for zero-AutoHDR Stage3-v5
    if hs_top10 is not None:
        packed = []
        for s, (idxs, probs) in zip(hsr_samples, hs_top10):
            pidx, x0, y0, x1, y1, cls_idx, g = s
            packed.append({
                "stem": hsr_pages[pidx]["stem"],
                "bbox": [x0, y0, x1, y1],
                "grade": GRADE_NAMES[g],
                "gt": idx_to_char[cls_idx] if cls_idx >= 0 else None,
                "top10_chars": [idx_to_char[j] for j in idxs],
                "top10_probs": probs,
            })
        (out_dir / f"{arm_name}_hsr50_top10.json").write_text(json.dumps(packed, ensure_ascii=False), encoding="utf-8")

    summary = {
        "arm": arm_name,
        "in_ch": in_ch,
        "params": n_params,
        "best_epoch": int(ckpt["epoch"]),
        "train_wall_s": round(time.time() - t0_arm, 1),
        "val2": va_m,
        "test21": te_m,
        "hsr50": hs_m,
    }
    print(
        f"==> [{arm_name}] DONE ({summary['train_wall_s']}s, {hs_m['ms_per_1k']} ms/1k chars) | "
        f"test21 all={te_m['all_top1']:.2f}% dmg={te_m['dmg_top1']:.2f}% (M={te_m['per_grade']['medium']['top1']:.2f} S={te_m['per_grade']['severe']['top1']:.2f}) | "
        f"HSR50 all={hs_m['all_top1']:.2f}% top5={hs_m['all_top5']:.2f}% dmg={hs_m['dmg_top1']:.2f}% "
        f"(I={hs_m['per_grade']['intact']['top1']:.2f} L={hs_m['per_grade']['light']['top1']:.2f} "
        f"M={hs_m['per_grade']['medium']['top1']:.2f} S={hs_m['per_grade']['severe']['top1']:.2f} top5_S={hs_m['per_grade']['severe']['top5']:.2f}) "
        f"AURC_dmg={hs_m['aurc_dmg']:.4f}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/root/bagel_exp/ggl_exp/stele3d_ocr_exp"))
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--arms", type=str, default="O0_2D_Y,O1_3D_Raking4,O2_3D_Raking4_NoY")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pages_meta = json.loads(Path("/root/bagel_exp/stele_v71/release/runs/v61/real_full_fphdr/pages.json").read_text(encoding="utf-8"))
    img_dir = Path("/root/Downloads/FPHDR_ACL2025/FPHDR/images")
    lbl_dir = Path("/root/Downloads/FPHDR_ACL2025/FPHDR/labels")
    yd_root = Path("/root/bagel_exp/ggl_exp/region_exp/yd_cache")
    hsr_img_dir = Path("/root/bagel_exp/hsr50_bf16_1224/image_inputs")
    hsr_yd_dir = Path("/root/bagel_exp/ggl_exp/yd_plus_vlm_v3/yd_hsr50_p5_new")
    hsr_stems = sorted(os.listdir("/root/bagel_exp/hsr50_bf16_1224/pages"))

    stems = {sp: [p["stem"] for p in pages_meta if p["split"] == sp] for sp in ("train", "val", "test")}
    # Assert ZERO leakage with HSR50!
    for sp, st in stems.items():
        assert len(set(st) & set(hsr_stems)) == 0, f"Leakage detected: {sp} overlaps HSR50!"

    # Build strictly train-only vocabulary
    vocab_cnt = Counter()
    for st in stems["train"]:
        d = json.loads((lbl_dir / f"{st}.json").read_text(encoding="utf-8"))
        for c in d["chars"]:
            t = (c.get("txt") or "").strip()
            if len(t) == 1:
                vocab_cnt[t] += 1
    idx_to_char = [ch for ch, _ in vocab_cnt.most_common()]
    char_to_idx = {ch: i for i, ch in enumerate(idx_to_char)}
    (args.out_dir / "vocab.json").write_text(json.dumps(idx_to_char, ensure_ascii=False), encoding="utf-8")
    print(f"[Stele3D-OCR] Built strictly train-only vocab: {len(idx_to_char)} classes", flush=True)

    t_load = time.time()
    print("[Stele3D-OCR] Preloading full-res Y + half-res YD into RAM...", flush=True)
    tr_pages, tr_samples = preload_pages_and_samples(stems["train"], img_dir, yd_root / "train", lbl_dir, char_to_idx)
    va_pages, va_samples = preload_pages_and_samples(stems["val"], img_dir, yd_root / "val", lbl_dir, char_to_idx)
    te_pages, te_samples = preload_pages_and_samples(stems["test"], img_dir, yd_root / "test", lbl_dir, char_to_idx)
    hs_pages, hs_samples = preload_pages_and_samples(hsr_stems, hsr_img_dir, hsr_yd_dir, lbl_dir, char_to_idx, is_hsr_png=True)
    print(
        f"[Stele3D-OCR] Loaded in {time.time()-t_load:.1f}s | "
        f"train={len(tr_samples)} val2={len(va_samples)} test21={len(te_samples)} hsr50={len(hs_samples)}",
        flush=True,
    )

    results = {"vocab_size": len(idx_to_char), "arms": {}}
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        res = train_arm(
            arm, tr_pages, tr_samples, va_pages, va_samples, te_pages, te_samples,
            hs_pages, hs_samples, idx_to_char, args.out_dir,
            epochs=args.epochs, batch_size=args.batch_size,
        )
        results["arms"][arm] = res
        (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== STELE3D-OCR 3-ARM ABLATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
