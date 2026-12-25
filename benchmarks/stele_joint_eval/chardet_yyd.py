"""Open-source Y + YD Character-Box & Heavy-Chalk Detector (CharDetYYD).

Motivation:
  On HSR50, 43/44 missed severe characters (97.7%) fail at Stage 1 because
  closed-source AutoHDR det_model (1.97 GB, ~1.8 s/page) drops character boxes
  under heavy white-chalk ablation (NO_GRID_BOX). Once a box exists, C4 catches
  709/710 (99.86%) of severe characters.

Scientific 2x2 Causal Factorial Ablation (zero leakage):
  Train strictly on real_full_fphdr train (1,062 pages, 507,847 GT boxes,
  0 overlap with real490/HSR50). Select threshold strictly on val2 (38 pages,
  50,572 GT boxes, 7,673 severe). Blind-test on test21 (74 pages, 35,111 boxes)
  and HSR50 (50 pages, 23,257 boxes, 753 severe) vs AutoHDR det_model.

  Arms (identical ~4.8M FPN-CenterNet, seed=42, BF16, 35 epochs):
    D0_Y_base    : Y_only (1 ch), standard aug
    D1_YYD_base  : Y_plus_YD (6 ch), standard aug
    D2_Y_chalk   : Y_only (1 ch) + heavy-chalk obliteration aug
    D3_YYD_chalk : Y_plus_YD (6 ch) + physically-coupled heavy-chalk aug
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRADE_MAP = {None: 0, "intact": 0, "light": 1, "medium": 2, "severe": 3}
GRADE_NAMES = ("intact", "light", "medium", "severe")

# Precomputed 2D Gaussian kernel cache keyed by (rad, round(sigma*10))
_GAUSS_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _get_gauss2d(sigma: float) -> tuple[np.ndarray, int]:
    key_s = max(10, min(30, int(round(sigma * 10.0))))
    s = key_s / 10.0
    rad = int(math.ceil(3.0 * s))
    key = (rad, key_s)
    g = _GAUSS_CACHE.get(key)
    if g is None:
        yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
        g = np.exp(-(xx * xx + yy * yy) / (2.0 * s * s)).astype(np.float32)
        _GAUSS_CACHE[key] = g
    return g, rad


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_feature_stack(npz: dict, mode: str) -> np.ndarray:
    """Match train_region_net.py channel normalization identically."""
    y = npz["y_half"].astype(np.float32) / 255.0
    if mode == "Y_only":
        return y[None]
    d = np.clip(npz["d_half"].astype(np.float32), 0.0, 3.0)
    d_floor = float(np.percentile(d, 20))
    d_rel = np.clip((d - d_floor) / 1.8, 0.0, 1.0)
    gx = cv2.Sobel(d_rel, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d_rel, cv2.CV_32F, 0, 1, ksize=3)
    d_grad = np.clip(np.sqrt(gx * gx + gy * gy) / 1.5, 0.0, 1.0)
    drw = npz["drw_half"].astype(np.float32) / 255.0
    prv = npz["prv_half"].astype(np.float32) / 255.0
    res = npz["r_half"].astype(np.float32) / 255.0
    return np.stack([y, d_rel, drw, d_grad, prv, res], axis=0)


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1, dil: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=dil, dilation=dil, bias=False)
        self.gn1 = nn.GroupNorm(min(16, c_out), c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(16, c_out), c_out)
        self.skip = (
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.GroupNorm(min(16, c_out), c_out))
            if (c_in != c_out or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)), inplace=True)
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x), inplace=True)


class CharDetYYDNet(nn.Module):
    """~4.8M-param 5-level Residual FPN CenterNet outputting at stride 2."""

    def __init__(self, in_ch: int, base: int = 48):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base * 2, base * 3, base * 4, base * 5  # 48,96,144,192,240
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1, 3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, c1),
            nn.SiLU(inplace=True),
            ResBlock(c1, c1),
        )
        self.e2 = nn.Sequential(ResBlock(c1, c2, stride=2), ResBlock(c2, c2))
        self.e3 = nn.Sequential(ResBlock(c2, c3, stride=2), ResBlock(c3, c3))
        self.e4 = nn.Sequential(ResBlock(c3, c4, stride=2), ResBlock(c4, c4))
        self.e5 = nn.Sequential(
            ResBlock(c4, c5, stride=2),
            ResBlock(c5, c5, dil=2),
            ResBlock(c5, c5, dil=4),
        )
        self.u4 = ResBlock(c5 + c4, c4)
        self.u3 = ResBlock(c4 + c3, c3)
        self.u2 = ResBlock(c3 + c2, c2)

        def make_head(out_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(c2, c2, 3, padding=1, bias=False),
                nn.GroupNorm(16, c2),
                nn.SiLU(inplace=True),
                nn.Conv2d(c2, out_ch, 1),
            )

        self.hm_head = make_head(1)
        self.wh_head = make_head(2)
        self.off_head = make_head(2)
        self.dmg_head = make_head(1)
        # Focal-loss prior init: sigmoid(-2.19) ~= 0.10
        nn.init.constant_(self.hm_head[-1].bias, -2.19)
        nn.init.constant_(self.dmg_head[-1].bias, -1.5)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        s1 = self.stem(x)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        s5 = self.e5(s4)
        d4 = self.u4(torch.cat([F.interpolate(s5, size=s4.shape[-2:], mode="bilinear", align_corners=False), s4], 1))
        d3 = self.u3(torch.cat([F.interpolate(d4, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], 1))
        d2 = self.u2(torch.cat([F.interpolate(d3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], 1))
        return {
            "hm": self.hm_head(d2),
            "wh": F.softplus(self.wh_head(d2)),
            "off": torch.sigmoid(self.off_head(d2)),
            "dmg": self.dmg_head(d2),
        }


def load_page_records(
    stems: list[str],
    yd_dir: Path,
    label_dir: Path,
    mode: str,
) -> list[dict]:
    """Preload half-res feature stacks (float16) and GT boxes in half-res coords."""
    recs = []
    for stem in stems:
        npz_path = yd_dir / f"{stem}.npz"
        lbl_path = label_dir / f"{stem}.json"
        if not npz_path.exists() or not lbl_path.exists():
            continue
        with np.load(npz_path) as z:
            feat = build_feature_stack(z, mode).astype(np.float16)
            orig_hw = tuple(int(v) for v in z["orig_hw"])
        H, W = orig_hw
        _, h2, w2 = feat.shape
        sx, sy = w2 / float(W), h2 / float(H)
        lbl = json.loads(lbl_path.read_text(encoding="utf-8"))
        boxes = []
        for c in lbl.get("chars", []):
            ox0, oy0 = float(c["x"]), float(c["y"])
            ow, oh = float(c["w"]), float(c["h"])
            if ow < 6.0 or oh < 6.0:
                continue
            ox1, oy1 = min(float(W), ox0 + ow), min(float(H), oy0 + oh)
            ox0, oy0 = max(0.0, ox0), max(0.0, oy0)
            if ox1 - ox0 < 6.0 or oy1 - oy0 < 6.0:
                continue
            g = GRADE_MAP.get(c.get("grade"), 0)
            boxes.append([ox0 * sx, oy0 * sy, ox1 * sx, oy1 * sy, float(g)])
        recs.append({
            "stem": stem,
            "feat": feat,
            "orig_hw": orig_hw,
            "half_hw": (h2, w2),
            "boxes_half": np.asarray(boxes, dtype=np.float32) if boxes else np.zeros((0, 5), dtype=np.float32),
        })
    return recs


def _apply_heavy_chalk_aug(
    img: np.ndarray,
    boxes: np.ndarray,
    is_yyd: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Physically-coupled white-chalk obliteration on 12-25% of chars (including vertical runs).

    Returns boolean mask of length len(boxes) indicating which GT boxes were chalk-obliterated.
    """
    n = len(boxes)
    oblit = np.zeros(n, dtype=bool)
    if n < 4 or rng.random() > 0.65:
        return oblit

    _, H, W = img.shape
    # Sort boxes into approximate columns (right-to-left, top-to-bottom) for realistic vertical patches
    cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
    cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
    order = np.lexsort((cy, -np.round(cx / 22.0)))
    n_target = max(1, int(round(n * rng.uniform(0.10, 0.24))))
    chosen = set()
    tries = 0
    while len(chosen) < n_target and tries < n_target * 4:
        tries += 1
        pos = int(rng.integers(0, n))
        run_len = int(rng.choice([1, 1, 2, 2, 3]))
        for k in range(pos, min(n, pos + run_len)):
            chosen.add(int(order[k]))

    mask = np.zeros((H, W), dtype=np.float32)
    for idx in chosen:
        x0, y0, x1, y1, _ = boxes[idx]
        oblit[idx] = True
        bw, bh = max(4.0, x1 - x0), max(4.0, y1 - y0)
        # Organic slightly expanded ellipse covering 85-115% of the char box
        ecx = int(round(0.5 * (x0 + x1) + rng.uniform(-0.12, 0.12) * bw))
        ecy = int(round(0.5 * (y0 + y1) + rng.uniform(-0.12, 0.12) * bh))
        rx = max(2, int(round(0.5 * bw * rng.uniform(0.85, 1.18))))
        ry = max(2, int(round(0.5 * bh * rng.uniform(0.85, 1.18))))
        angle = float(rng.uniform(-25.0, 25.0))
        cv2.ellipse(mask, (ecx, ecy), (rx, ry), angle, 0, 360, 1.0, -1)

    mask = cv2.GaussianBlur(mask, (5, 5), 1.2)
    mask = np.clip(mask * rng.uniform(0.85, 1.0), 0.0, 1.0)
    chalk_val = float(rng.uniform(0.84, 0.97))
    noise = rng.normal(0.0, 0.028, size=(H, W)).astype(np.float32)
    img[0] = np.clip(img[0] * (1.0 - mask) + (chalk_val + noise) * mask, 0.0, 1.0)

    if is_yyd and img.shape[0] >= 6:
        # Coupled physical response: deeper wide depression, reduced stroke preserve, slight edge gradient
        d_boost = float(rng.uniform(0.32, 0.58))
        drw_boost = float(rng.uniform(0.38, 0.68))
        img[1] = np.clip(img[1] * (1.0 - 0.5 * mask) + np.clip(img[1] + d_boost, 0.0, 1.0) * (0.5 * mask) + 0.35 * mask * d_boost, 0.0, 1.0)
        img[2] = np.clip(img[2] * (1.0 - mask) + np.clip(img[2] + drw_boost, 0.45, 0.95) * mask, 0.0, 1.0)
        rim = np.clip(cv2.Sobel(mask, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(mask, cv2.CV_32F, 0, 1, ksize=3) ** 2, 0.0, 1.0) ** 0.5
        img[3] = np.clip(img[3] * (1.0 - 0.6 * mask) + 0.35 * rim, 0.0, 1.0)
        img[4] = np.clip(img[4] * (1.0 - 0.85 * mask), 0.0, 1.0)
        img[5] = np.clip(img[5] * (1.0 - 0.5 * mask) + float(rng.uniform(0.40, 0.72)) * (0.5 * mask), 0.0, 1.0)

    return oblit


def make_crop_sample(
    rec: dict,
    crop_size: int,
    chalk_aug: bool,
    is_yyd: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate one augmented (crop_size x crop_size) crop + stride-2 CenterNet targets."""
    feat = rec["feat"].astype(np.float32)  # (C, H, W)
    C, H, W = feat.shape
    boxes = rec["boxes_half"].copy()

    # Multi-scale jitter [0.78, 1.22] so val2 (smaller chars) and HSR50/test21 share scale space
    scale = float(rng.uniform(0.78, 1.22))
    nh = max(64, int(round(H * scale)))
    nw = max(64, int(round(W * scale)))
    if abs(scale - 1.0) > 0.02:
        scaled = np.empty((C, nh, nw), dtype=np.float32)
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        for ci in range(C):
            scaled[ci] = cv2.resize(feat[ci], (nw, nh), interpolation=interp)
        feat = scaled
        if len(boxes):
            boxes[:, :4] *= scale
        H, W = nh, nw

    # Pad if smaller than crop_size
    pad_h = max(0, crop_size - H)
    pad_w = max(0, crop_size - W)
    if pad_h > 0 or pad_w > 0:
        feat = np.pad(feat, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
        H, W = feat.shape[1], feat.shape[2]

    # Bias 35% of crops around medium/severe boxes so rare heavy-chalk chars are well sampled
    dmg_idx = np.where(boxes[:, 4] >= 2.0)[0] if len(boxes) else np.empty((0,), dtype=np.int64)
    if len(dmg_idx) > 0 and rng.random() < 0.35:
        pick = boxes[int(rng.choice(dmg_idx))]
        pcx, pcy = 0.5 * (pick[0] + pick[2]), 0.5 * (pick[1] + pick[3])
        x0 = int(np.clip(round(pcx - crop_size * rng.uniform(0.2, 0.8)), 0, W - crop_size))
        y0 = int(np.clip(round(pcy - crop_size * rng.uniform(0.2, 0.8)), 0, H - crop_size))
    else:
        x0 = int(rng.integers(0, W - crop_size + 1))
        y0 = int(rng.integers(0, H - crop_size + 1))

    crop = feat[:, y0 : y0 + crop_size, x0 : x0 + crop_size].copy()
    if len(boxes):
        b = boxes.copy()
        b[:, [0, 2]] -= x0
        b[:, [1, 3]] -= y0
        cx = 0.5 * (b[:, 0] + b[:, 2])
        cy = 0.5 * (b[:, 1] + b[:, 3])
        keep = (cx >= 2.0) & (cx < crop_size - 2.0) & (cy >= 2.0) & (cy < crop_size - 2.0)
        b = b[keep]
        b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0.0, crop_size - 1.0)
        b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0.0, crop_size - 1.0)
        keep2 = (b[:, 2] - b[:, 0] >= 4.0) & (b[:, 3] - b[:, 1] >= 4.0)
        b = b[keep2]
    else:
        b = np.zeros((0, 5), dtype=np.float32)

    # Random horizontal flip
    if rng.random() < 0.5:
        crop = crop[:, :, ::-1].copy()
        if len(b):
            nx0 = (crop_size - 1.0) - b[:, 2]
            nx1 = (crop_size - 1.0) - b[:, 0]
            b[:, 0], b[:, 2] = nx0, nx1

    # Mild photometric jitter on Y channel
    if rng.random() < 0.7:
        alpha = float(rng.uniform(0.88, 1.12))
        beta = float(rng.uniform(-0.06, 0.06))
        crop[0] = np.clip(crop[0] * alpha + beta, 0.0, 1.0)

    # Optional heavy-chalk obliteration aug
    oblit = _apply_heavy_chalk_aug(crop, b, is_yyd, rng) if chalk_aug else np.zeros(len(b), dtype=bool)

    # Build stride-2 CenterNet targets
    S = 2
    oh, ow = crop_size // S, crop_size // S
    hm = np.zeros((1, oh, ow), dtype=np.float32)
    hm_w = np.ones((1, oh, ow), dtype=np.float32)
    wh = np.zeros((2, oh, ow), dtype=np.float32)
    off = np.zeros((2, oh, ow), dtype=np.float32)
    dmg = np.zeros((1, oh, ow), dtype=np.float32)
    reg_mask = np.zeros((1, oh, ow), dtype=np.float32)

    for idx in range(len(b)):
        bx0, by0, bx1, by1, g = b[idx]
        bw = (bx1 - bx0) / S
        bh = (by1 - by0) / S
        fcx = 0.5 * (bx0 + bx1) / S
        fcy = 0.5 * (by0 + by1) / S
        ix = int(np.clip(math.floor(fcx), 0, ow - 1))
        iy = int(np.clip(math.floor(fcy), 0, oh - 1))

        sigma = float(np.clip(0.22 * min(bw, bh), 1.15, 2.8))
        g2d, rad = _get_gauss2d(sigma)
        x_lo, x_hi = max(0, ix - rad), min(ow, ix + rad + 1)
        y_lo, y_hi = max(0, iy - rad), min(oh, iy + rad + 1)
        gx0, gy0 = x_lo - (ix - rad), y_lo - (iy - rad)
        g_slice = g2d[gy0 : gy0 + (y_hi - y_lo), gx0 : gx0 + (x_hi - x_lo)]
        hm[0, y_lo:y_hi, x_lo:x_hi] = np.maximum(hm[0, y_lo:y_hi, x_lo:x_hi], g_slice)

        # Upweight medium/severe & chalk-obliterated centers
        w_center = 2.5 if oblit[idx] else (2.0 if g >= 2.0 else 1.0)
        hm_w[0, iy, ix] = max(hm_w[0, iy, ix], w_center)
        wh[0, iy, ix] = bw
        wh[1, iy, ix] = bh
        off[0, iy, ix] = fcx - ix
        off[1, iy, ix] = fcy - iy
        dmg[0, iy, ix] = 1.0 if (g >= 1.0 or oblit[idx]) else 0.0
        reg_mask[0, iy, ix] = w_center

    return crop, hm, hm_w, wh, off, dmg, reg_mask


def centernet_loss(out: dict[str, torch.Tensor], hm, hm_w, wh, off, dmg, reg_mask) -> tuple[torch.Tensor, dict[str, float]]:
    hm_prob = torch.sigmoid(out["hm"].float()).clamp(1e-6, 1.0 - 1e-6)
    pos_mask = (hm >= 0.999).float()
    neg_mask = 1.0 - pos_mask
    neg_weights = torch.pow(1.0 - hm, 4.0)

    pos_loss = -torch.log(hm_prob) * torch.pow(1.0 - hm_prob, 2.0) * pos_mask * hm_w
    neg_loss = -torch.log(1.0 - hm_prob) * torch.pow(hm_prob, 2.0) * neg_weights * neg_mask
    num_pos = pos_mask.sum().clamp_min(1.0)
    loss_hm = (pos_loss.sum() + neg_loss.sum()) / num_pos

    rm = reg_mask.float()
    rm_denom = rm.sum().clamp_min(1.0)
    loss_wh = (F.smooth_l1_loss(out["wh"].float(), wh.float(), reduction="none") * rm).sum() / (2.0 * rm_denom)
    loss_off = (F.l1_loss(out["off"].float(), off.float(), reduction="none") * rm).sum() / (2.0 * rm_denom)
    loss_dmg = (F.binary_cross_entropy_with_logits(out["dmg"].float(), dmg.float(), reduction="none") * (rm > 0).float()).sum() / (
        (rm > 0).float().sum().clamp_min(1.0)
    )

    total = loss_hm + 0.15 * loss_wh + 1.0 * loss_off + 0.20 * loss_dmg
    return total, {
        "hm": float(loss_hm.item()),
        "wh": float(loss_wh.item()),
        "off": float(loss_off.item()),
        "dmg": float(loss_dmg.item()),
    }


def _nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> np.ndarray:
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-6)
        order = order[1:][iou <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


@torch.no_grad()
def predict_page_boxes(
    model: nn.Module,
    rec: dict,
    device: torch.device,
    score_thr: float = 0.25,
    nms_iou: float = 0.45,
    tta_hflip: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run full-page inference -> (boxes_orig [N,4], scores [N], dmg_probs [N])."""
    feat = rec["feat"].astype(np.float32)
    C, h2, w2 = feat.shape
    H_orig, W_orig = rec["orig_hw"]
    # Pad to multiple of 16
    ph = (16 - (h2 % 16)) % 16
    pw = (16 - (w2 % 16)) % 16
    if ph or pw:
        feat_p = np.pad(feat, ((0, 0), (0, ph), (0, pw)), mode="constant", constant_values=0.0)
    else:
        feat_p = feat

    x = torch.from_numpy(feat_p[None]).to(device=device, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(x)
    hm = torch.sigmoid(out["hm"].float())
    wh = out["wh"].float()
    off = out["off"].float()
    dmg = torch.sigmoid(out["dmg"].float())

    if tta_hflip:
        xf = torch.flip(x, dims=[-1])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outf = model(xf)
        hm = 0.5 * (hm + torch.flip(torch.sigmoid(outf["hm"].float()), dims=[-1]))
        wh = 0.5 * (wh + torch.flip(outf["wh"].float(), dims=[-1]))
        off_f = torch.flip(outf["off"].float(), dims=[-1])
        # Under hflip, x-offset maps roughly as 1 - off_x
        off = torch.stack([0.5 * (off[:, 0] + (1.0 - off_f[:, 0])), 0.5 * (off[:, 1] + off_f[:, 1])], dim=1)
        dmg = 0.5 * (dmg + torch.flip(torch.sigmoid(outf["dmg"].float()), dims=[-1]))

    # Crop out padded region in stride-2 space
    oh_valid = math.ceil(h2 / 2.0)
    ow_valid = math.ceil(w2 / 2.0)
    hm = hm[:, :, :oh_valid, :ow_valid]
    wh = wh[:, :, :oh_valid, :ow_valid]
    off = off[:, :, :oh_valid, :ow_valid]
    dmg = dmg[:, :, :oh_valid, :ow_valid]

    # 3x3 local peak extraction (capped at top-2200 peaks to avoid O(N^2) blowup on early epochs)
    hmax = F.max_pool2d(hm, kernel_size=3, stride=1, padding=1)
    keep_peaks = (hm == hmax) & (hm >= score_thr)
    ys, xs = torch.where(keep_peaks[0, 0])
    if ys.numel() == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    if ys.numel() > 2200:
        peak_scores = hm[0, 0, ys, xs]
        top_idx = torch.topk(peak_scores, k=2200).indices
        ys, xs = ys[top_idx], xs[top_idx]

    scores = hm[0, 0, ys, xs].cpu().numpy()
    bw = wh[0, 0, ys, xs].cpu().numpy() * 2.0
    bh = wh[0, 1, ys, xs].cpu().numpy() * 2.0
    dx = off[0, 0, ys, xs].cpu().numpy()
    dy = off[0, 1, ys, xs].cpu().numpy()
    dprob = dmg[0, 0, ys, xs].cpu().numpy()

    cx = (xs.cpu().numpy() + dx) * 2.0
    cy = (ys.cpu().numpy() + dy) * 2.0
    # Convert half-res -> orig-res
    sx, sy = W_orig / float(w2), H_orig / float(h2)
    x0 = np.clip((cx - 0.5 * bw) * sx, 0.0, float(W_orig))
    y0 = np.clip((cy - 0.5 * bh) * sy, 0.0, float(H_orig))
    x1 = np.clip((cx + 0.5 * bw) * sx, 0.0, float(W_orig))
    y1 = np.clip((cy + 0.5 * bh) * sy, 0.0, float(H_orig))
    boxes = np.stack([x0, y0, x1, y1], axis=1).astype(np.float32)

    keep = _nms_numpy(boxes, scores, iou_thr=nms_iou)
    return boxes[keep], scores[keep], dprob[keep]


def eval_box_predictions(
    preds_by_stem: dict[str, tuple[np.ndarray, np.ndarray]],
    gt_recs: list[dict],
    iou_thr: float = 0.50,
) -> dict:
    """Compute overall P/R/F1 and per-grade recall + center-in-box recall."""
    tp_tot = fp_tot = fn_tot = 0
    grade_tot = [0, 0, 0, 0]
    grade_hit50 = [0, 0, 0, 0]
    grade_hit30 = [0, 0, 0, 0]

    for rec in gt_recs:
        stem = rec["stem"]
        H_orig, W_orig = rec["orig_hw"]
        h2, w2 = rec["half_hw"]
        sx, sy = W_orig / float(w2), H_orig / float(h2)
        gt = rec["boxes_half"]
        gt_orig = np.empty((len(gt), 4), dtype=np.float32)
        if len(gt):
            gt_orig[:, [0, 2]] = gt[:, [0, 2]] * sx
            gt_orig[:, [1, 3]] = gt[:, [1, 3]] * sy
            gt_g = gt[:, 4].astype(np.int64)
        else:
            gt_g = np.zeros((0,), dtype=np.int64)

        for g in gt_g:
            grade_tot[int(g)] += 1

        p_boxes, p_scores = preds_by_stem.get(stem, (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)))
        if len(p_boxes) == 0:
            fn_tot += len(gt_orig)
            continue
        if len(gt_orig) == 0:
            fp_tot += len(p_boxes)
            continue

        # Pairwise IoU matrix [N_pred, N_gt]
        order = np.argsort(-p_scores)
        pb = p_boxes[order]
        xx1 = np.maximum(pb[:, None, 0], gt_orig[None, :, 0])
        yy1 = np.maximum(pb[:, None, 1], gt_orig[None, :, 1])
        xx2 = np.minimum(pb[:, None, 2], gt_orig[None, :, 2])
        yy2 = np.minimum(pb[:, None, 3], gt_orig[None, :, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        pa = np.maximum(0.0, pb[:, 2] - pb[:, 0]) * np.maximum(0.0, pb[:, 3] - pb[:, 1])
        ga = np.maximum(0.0, gt_orig[:, 2] - gt_orig[:, 0]) * np.maximum(0.0, gt_orig[:, 3] - gt_orig[:, 1])
        iou = inter / np.maximum(pa[:, None] + ga[None, :] - inter, 1e-6)

        # Greedy match at iou_thr (0.50)
        matched_gt = np.zeros(len(gt_orig), dtype=bool)
        for pi in range(len(pb)):
            row = iou[pi].copy()
            row[matched_gt] = -1.0
            best_g = int(np.argmax(row))
            if row[best_g] >= iou_thr:
                matched_gt[best_g] = True
                tp_tot += 1
                grade_hit50[int(gt_g[best_g])] += 1
            else:
                fp_tot += 1
        fn_tot += int((~matched_gt).sum())

        # Any-match recall at IoU >= 0.30 (matches Stage 3 char alignment tolerance)
        max_iou_per_gt = iou.max(axis=0)
        for gi in range(len(gt_orig)):
            if max_iou_per_gt[gi] >= 0.30:
                grade_hit30[int(gt_g[gi])] += 1

    prec = tp_tot / max(1, tp_tot + fp_tot)
    rec_all = tp_tot / max(1, tp_tot + fn_tot)
    f1 = 2.0 * prec * rec_all / max(1e-9, prec + rec_all)
    dmg_tot = sum(grade_tot[1:])
    dmg_hit50 = sum(grade_hit50[1:])
    dmg_hit30 = sum(grade_hit30[1:])
    return {
        "precision": round(prec, 5),
        "recall": round(rec_all, 5),
        "f1": round(f1, 5),
        "tp": tp_tot,
        "fp": fp_tot,
        "fn": fn_tot,
        "dmg_recall_50": round(dmg_hit50 / max(1, dmg_tot), 5),
        "dmg_recall_30": round(dmg_hit30 / max(1, dmg_tot), 5),
        "per_grade_50": {
            GRADE_NAMES[i]: {"hit": grade_hit50[i], "tot": grade_tot[i], "rec": round(grade_hit50[i] / max(1, grade_tot[i]), 5)}
            for i in range(4)
        },
        "per_grade_30": {
            GRADE_NAMES[i]: {"hit": grade_hit30[i], "tot": grade_tot[i], "rec": round(grade_hit30[i] / max(1, grade_tot[i]), 5)}
            for i in range(4)
        },
    }


def merge_hybrid_boxes(
    base_boxes: np.ndarray,
    base_scores: np.ndarray,
    add_boxes: np.ndarray,
    add_scores: np.ndarray,
    add_thr: float,
    max_overlap_iou: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep all AutoHDR boxes and append CharDetYYD boxes in uncovered gaps."""
    keep_add = add_scores >= add_thr
    ab = add_boxes[keep_add]
    asc = add_scores[keep_add]
    if len(ab) == 0:
        return base_boxes, base_scores
    if len(base_boxes) == 0:
        return ab, asc

    xx1 = np.maximum(ab[:, None, 0], base_boxes[None, :, 0])
    yy1 = np.maximum(ab[:, None, 1], base_boxes[None, :, 1])
    xx2 = np.minimum(ab[:, None, 2], base_boxes[None, :, 2])
    yy2 = np.minimum(ab[:, None, 3], base_boxes[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    aa = np.maximum(0.0, ab[:, 2] - ab[:, 0]) * np.maximum(0.0, ab[:, 3] - ab[:, 1])
    ba = np.maximum(0.0, base_boxes[:, 2] - base_boxes[:, 0]) * np.maximum(0.0, base_boxes[:, 3] - base_boxes[:, 1])
    iou = inter / np.maximum(aa[:, None] + ba[None, :] - inter, 1e-6)
    novel = iou.max(axis=1) < max_overlap_iou
    if not novel.any():
        return base_boxes, base_scores
    return np.concatenate([base_boxes, ab[novel]], axis=0), np.concatenate([base_scores, asc[novel]], axis=0)


def train_and_eval_arm(
    arm_name: str,
    mode: str,
    chalk_aug: bool,
    train_recs: list[dict],
    val_recs: list[dict],
    test_recs: list[dict],
    hsr_recs: list[dict],
    autohdr_hsr: dict[str, tuple[np.ndarray, np.ndarray]],
    out_dir: Path,
    epochs: int = 35,
    crops_per_page: int = 2,
    batch_size: int = 16,
    crop_size: int = 512,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    device = torch.device("cuda:0")
    in_ch = 1 if mode == "Y_only" else 6
    is_yyd = mode != "Y_only"
    model = CharDetYYDNet(in_ch=in_ch, base=48).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n===== [{arm_name}] mode={mode} chalk_aug={chalk_aug} params={n_params/1e6:.2f}M =====", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil((len(train_recs) * crops_per_page) / batch_size)
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.03)

    rng = np.random.default_rng(seed)
    best_val_f1 = -1.0
    best_ckpt = out_dir / f"{arm_name}_best.pt"
    t0_arm = time.time()

    with ThreadPoolExecutor(max_workers=6) as pool:
        for ep in range(1, epochs + 1):
            model.train()
            order = np.repeat(np.arange(len(train_recs)), crops_per_page)
            rng.shuffle(order)
            ep_loss = 0.0
            n_batches = 0
            t_ep = time.time()

            for b0 in range(0, len(order), batch_size):
                idxs = order[b0 : b0 + batch_size]
                sub_seeds = rng.integers(0, 2**31 - 1, size=len(idxs))
                futs = [
                    pool.submit(
                        make_crop_sample,
                        train_recs[int(ri)],
                        crop_size,
                        chalk_aug,
                        is_yyd,
                        np.random.default_rng(int(sd)),
                    )
                    for ri, sd in zip(idxs, sub_seeds)
                ]
                batch = [f.result() for f in futs]
                xs, hms, hm_ws, whs, offs, dmgs, rms = zip(*batch)

                x_t = torch.from_numpy(np.stack(xs)).to(device, non_blocking=True)
                hm_t = torch.from_numpy(np.stack(hms)).to(device, non_blocking=True)
                hmw_t = torch.from_numpy(np.stack(hm_ws)).to(device, non_blocking=True)
                wh_t = torch.from_numpy(np.stack(whs)).to(device, non_blocking=True)
                off_t = torch.from_numpy(np.stack(offs)).to(device, non_blocking=True)
                dmg_t = torch.from_numpy(np.stack(dmgs)).to(device, non_blocking=True)
                rm_t = torch.from_numpy(np.stack(rms)).to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(x_t)
                    loss, parts = centernet_loss(out, hm_t, hmw_t, wh_t, off_t, dmg_t, rm_t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                ep_loss += float(loss.item())
                n_batches += 1

            if ep in (1, 5, 10, 15, 20, 25, 30, epochs) or ep % 5 == 0:
                model.eval()
                val_preds = {}
                for rec in val_recs:
                    pb, ps, _ = predict_page_boxes(model, rec, device, score_thr=0.30, nms_iou=0.45, tta_hflip=False)
                    val_preds[rec["stem"]] = (pb, ps)
                vm = eval_box_predictions(val_preds, val_recs, iou_thr=0.50)
                dt = time.time() - t_ep
                print(
                    f"[{arm_name}] ep={ep:02d}/{epochs} loss={ep_loss/max(1,n_batches):.4f} "
                    f"val_F1={vm['f1']*100:.2f}% (P={vm['precision']*100:.2f} R={vm['recall']*100:.2f} "
                    f"sev50={vm['per_grade_50']['severe']['rec']*100:.2f}% sev30={vm['per_grade_30']['severe']['rec']*100:.2f}%) "
                    f"{dt:.1f}s",
                    flush=True,
                )
                if vm["f1"] > best_val_f1:
                    best_val_f1 = vm["f1"]
                    torch.save({"model": model.state_dict(), "arm": arm_name, "mode": mode, "in_ch": in_ch, "epoch": ep, "val_f1": best_val_f1}, best_ckpt)

    # Load best checkpoint and tune score_thr strictly on val2 (with 2x hflip TTA)
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    model.eval()

    raw_val = {}
    for rec in val_recs:
        pb, ps, _ = predict_page_boxes(model, rec, device, score_thr=0.15, nms_iou=0.45, tta_hflip=True)
        raw_val[rec["stem"]] = (pb, ps)

    best_thr, best_thr_f1, best_val_metrics = 0.30, -1.0, {}
    for thr in (0.20, 0.24, 0.28, 0.32, 0.36, 0.40, 0.44, 0.48):
        filt = {k: (v[0][v[1] >= thr], v[1][v[1] >= thr]) for k, v in raw_val.items()}
        m = eval_box_predictions(filt, val_recs, iou_thr=0.50)
        if m["f1"] > best_thr_f1:
            best_thr_f1 = m["f1"]
            best_thr = thr
            best_val_metrics = m

    # Blind evaluation on test21 & HSR50 at val2-locked threshold
    test_preds = {}
    for rec in test_recs:
        pb, ps, _ = predict_page_boxes(model, rec, device, score_thr=best_thr, nms_iou=0.45, tta_hflip=True)
        test_preds[rec["stem"]] = (pb, ps)
    test_metrics = eval_box_predictions(test_preds, test_recs, iou_thr=0.50)

    t_inf0 = time.time()
    hsr_raw = {}
    hsr_preds = {}
    hsr_dprobs = {}
    for rec in hsr_recs:
        pb, ps, dp = predict_page_boxes(model, rec, device, score_thr=0.15, nms_iou=0.45, tta_hflip=True)
        hsr_raw[rec["stem"]] = (pb, ps)
        keep = ps >= best_thr
        hsr_preds[rec["stem"]] = (pb[keep], ps[keep])
        hsr_dprobs[rec["stem"]] = dp[keep]
    hsr_ms_per_page = (time.time() - t_inf0) * 1000.0 / max(1, len(hsr_recs))
    hsr_metrics = eval_box_predictions(hsr_preds, hsr_recs, iou_thr=0.50)

    # Hybrid (AutoHDR + CharDetYYD novel-gap recovery) at val-locked best_thr and conservative best_thr+0.05
    hybrid_metrics = {}
    for tag, h_thr in [("hybrid_thr", best_thr), ("hybrid_hi", min(0.60, best_thr + 0.06))]:
        hyb = {}
        n_added = 0
        for rec in hsr_recs:
            st = rec["stem"]
            bb, bs = autohdr_hsr[st]
            ab, asc = hsr_raw[st]
            mb, ms = merge_hybrid_boxes(bb, bs, ab, asc, add_thr=h_thr, max_overlap_iou=0.25)
            n_added += len(mb) - len(bb)
            hyb[st] = (mb, ms)
        hm_eval = eval_box_predictions(hyb, hsr_recs, iou_thr=0.50)
        hm_eval["n_added_boxes"] = n_added
        hm_eval["add_thr"] = h_thr
        hybrid_metrics[tag] = hm_eval

    # Save HSR50 predictions for downstream Stage3-v4 integration
    pred_out = {}
    for rec in hsr_recs:
        st = rec["stem"]
        pb, ps = hsr_preds[st]
        dp = hsr_dprobs[st]
        pred_out[st] = [
            {"bbox": [round(float(v), 2) for v in pb[i]], "score": round(float(ps[i]), 4), "dmg_prob": round(float(dp[i]), 4)}
            for i in range(len(pb))
        ]
    (out_dir / f"{arm_name}_hsr50_preds.json").write_text(json.dumps(pred_out, ensure_ascii=False), encoding="utf-8")

    summary = {
        "arm": arm_name,
        "mode": mode,
        "chalk_aug": chalk_aug,
        "params": n_params,
        "best_epoch": int(ckpt["epoch"]),
        "locked_thr": best_thr,
        "train_wall_s": round(time.time() - t0_arm, 1),
        "hsr50_ms_per_page_tta2": round(hsr_ms_per_page, 1),
        "val2": best_val_metrics,
        "test21": test_metrics,
        "hsr50_standalone": hsr_metrics,
        "hsr50_hybrid": hybrid_metrics,
    }
    print(
        f"==> [{arm_name}] DONE ({summary['train_wall_s']}s, {hsr_ms_per_page:.1f}ms/p) thr={best_thr:.2f} | "
        f"test21 F1={test_metrics['f1']*100:.2f}% sev50={test_metrics['per_grade_50']['severe']['rec']*100:.2f}% | "
        f"HSR50 standalone F1={hsr_metrics['f1']*100:.2f}% (P={hsr_metrics['precision']*100:.2f} R={hsr_metrics['recall']*100:.2f} "
        f"sev50={hsr_metrics['per_grade_50']['severe']['rec']*100:.2f}% sev30={hsr_metrics['per_grade_30']['severe']['rec']*100:.2f}%) | "
        f"Hybrid sev50={hybrid_metrics['hybrid_thr']['per_grade_50']['severe']['rec']*100:.2f}% "
        f"sev30={hybrid_metrics['hybrid_thr']['per_grade_30']['severe']['rec']*100:.2f}% (+{hybrid_metrics['hybrid_thr']['n_added_boxes']} boxes)",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/root/bagel_exp/ggl_exp/chardet_yyd_exp"))
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--crops-per-page", type=int, default=2)
    ap.add_argument("--arms", type=str, default="D0_Y_base,D1_YYD_base,D2_Y_chalk,D3_YYD_chalk")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pages_meta = json.loads(Path("/root/bagel_exp/stele_v71/release/runs/v61/real_full_fphdr/pages.json").read_text(encoding="utf-8"))
    label_dir = Path("/root/Downloads/FPHDR_ACL2025/FPHDR/labels")
    yd_root = Path("/root/bagel_exp/ggl_exp/region_exp/yd_cache")
    yd_hsr_dir = Path("/root/bagel_exp/ggl_exp/yd_plus_vlm_v3/yd_hsr50_p5_new")
    hsr_stems = sorted(os.listdir("/root/bagel_exp/hsr50_bf16_1224/pages"))

    stems_by_split = {sp: [p["stem"] for p in pages_meta if p["split"] == sp] for sp in ("train", "val", "test")}
    # Assert zero leakage
    hsr_set = set(hsr_stems)
    for sp, st in stems_by_split.items():
        assert len(set(st) & hsr_set) == 0, f"Leakage detected between {sp} and HSR50!"

    # Load AutoHDR det_model baseline on HSR50
    autohdr_hsr = {}
    autohdr_wall = []
    for st in hsr_stems:
        d = json.loads(Path(f"/root/bagel_exp/fphdr_ours_1223/real490/pages/{st}/stage1_boxes/det.json").read_text(encoding="utf-8"))
        dets = d.get("detections", [])
        autohdr_wall.append(float(d.get("wall_s", 0.0)))
        if dets:
            bb = np.asarray([x["bbox"] for x in dets], dtype=np.float32)
            bs = np.asarray([x["score"] for x in dets], dtype=np.float32)
        else:
            bb = np.zeros((0, 4), dtype=np.float32)
            bs = np.zeros((0,), dtype=np.float32)
        autohdr_hsr[st] = (bb, bs)

    # Preload 6-ch stacks once (slice [:1] for Y_only arms to save RAM & time!)
    t_load = time.time()
    print("Preloading Y+YD stacks into RAM (float16)...", flush=True)
    train_yyd = load_page_records(stems_by_split["train"], yd_root / "train", label_dir, "Y_plus_YD")
    val_yyd = load_page_records(stems_by_split["val"], yd_root / "val", label_dir, "Y_plus_YD")
    test_yyd = load_page_records(stems_by_split["test"], yd_root / "test", label_dir, "Y_plus_YD")
    hsr_yyd = load_page_records(hsr_stems, yd_hsr_dir, label_dir, "Y_plus_YD")
    print(f"Loaded train={len(train_yyd)} val={len(val_yyd)} test={len(test_yyd)} hsr50={len(hsr_yyd)} in {time.time()-t_load:.1f}s", flush=True)

    autohdr_eval = eval_box_predictions(autohdr_hsr, hsr_yyd, iou_thr=0.50)
    autohdr_eval["mean_wall_ms"] = round(float(np.mean(autohdr_wall)) * 1000.0, 1)
    print(
        f"=== Baseline AutoHDR det_model (HSR50, {autohdr_eval['mean_wall_ms']} ms/p): "
        f"F1={autohdr_eval['f1']*100:.2f}% P={autohdr_eval['precision']*100:.2f}% R={autohdr_eval['recall']*100:.2f}% "
        f"med50={autohdr_eval['per_grade_50']['medium']['rec']*100:.2f}% "
        f"sev50={autohdr_eval['per_grade_50']['severe']['rec']*100:.2f}% "
        f"sev30={autohdr_eval['per_grade_30']['severe']['rec']*100:.2f}% "
        f"(missed sev30={autohdr_eval['per_grade_30']['severe']['tot'] - autohdr_eval['per_grade_30']['severe']['hit']}/{autohdr_eval['per_grade_30']['severe']['tot']}) ===",
        flush=True,
    )

    def slice_y_only(recs: list[dict]) -> list[dict]:
        return [{**r, "feat": r["feat"][:1]} for r in recs]

    arm_specs = {
        "D0_Y_base": ("Y_only", False),
        "D1_YYD_base": ("Y_plus_YD", False),
        "D2_Y_chalk": ("Y_only", True),
        "D3_YYD_chalk": ("Y_plus_YD", True),
    }
    requested = [a.strip() for a in args.arms.split(",") if a.strip()]
    results = {"autohdr_hsr50": autohdr_eval, "arms": {}}

    for arm in requested:
        mode, chalk = arm_specs[arm]
        tr = train_yyd if mode == "Y_plus_YD" else slice_y_only(train_yyd)
        va = val_yyd if mode == "Y_plus_YD" else slice_y_only(val_yyd)
        te = test_yyd if mode == "Y_plus_YD" else slice_y_only(test_yyd)
        hs = hsr_yyd if mode == "Y_plus_YD" else slice_y_only(hsr_yyd)
        res = train_and_eval_arm(
            arm, mode, chalk, tr, va, te, hs, autohdr_hsr, args.out_dir,
            epochs=args.epochs, crops_per_page=args.crops_per_page, batch_size=args.batch_size,
        )
        results["arms"][arm] = res
        (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== ALL ARMS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
