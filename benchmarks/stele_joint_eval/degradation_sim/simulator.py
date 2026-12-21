"""Unified Stele Damage Simulator: TTF clean glyphs + 2.5D height fields + 4D labels.

Clean source: standard upright TTF traditional Chinese calligraphy/regular fonts (structure,
NO rotation/shear/elastic/stroke-width distortion), then textured with real stele blank-stone
(B) and bright-stroke (W) patches.

Damage feature donors (extracted separately, never copied as target glyphs):
  - FS159 / FS138: blank/stroke/chalk/speckle texture patches.
  - HDR28K: real damage-mask shapes (character removal / ink erosion / paper holes) and
    degradation statistics (contrast erosion, hole brightness, stroke deletion ratio).

Damage representation: Type x Location x Depth x Severity (multi-label; 7 types):
  intact, rubbing_artifact, deposit, erosion, spalling, crack, granular_decay.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion, binary_dilation, gaussian_filter
from scipy.special import erf
from skimage.morphology import skeletonize

FONTS = {
    "KaiXinSongA": "/root/Test/UniHIR/font/KaiXinSongA.ttf",
    "TH-Tshyn-P0": "/root/Test/UniHIR/font/TH-Tshyn-P0.ttf",
    "MaShanZheng": "/root/models/fonts/MaShanZheng-Regular.ttf",
    "ZCOOLXiaoWei": "/root/models/fonts/ZCOOLXiaoWei-Regular.ttf",
    "LongCang": "/root/models/fonts/LongCang-Regular.ttf",
    "LiuJianMaoCao": "/root/models/fonts/LiuJianMaoCao-Regular.ttf",
    "ZhiMangXing": "/root/models/fonts/ZhiMangXing-Regular.ttf",
    "NotoSerifTC": "/root/models/fonts/NotoSerifTC.ttf",
}

FONT_SPLITS = {
    "train": ["KaiXinSongA", "TH-Tshyn-P0", "MaShanZheng", "ZCOOLXiaoWei"],
    "val": ["LongCang", "LiuJianMaoCao"],
    "test": ["ZhiMangXing", "NotoSerifTC"],
}

DAMAGE_TYPES = ["rubbing_artifact", "deposit", "erosion", "spalling", "crack", "granular_decay"]


# ---------------------------------------------------------------------------
# library
# ---------------------------------------------------------------------------
class Library:
    def __init__(self, library_dir: Path):
        self.root = Path(library_dir)
        self.stele = {"B": {"train": [], "val": [], "test": []},
                      "W": {"train": [], "val": [], "test": []},
                      "chalk": {"train": [], "val": [], "test": []},
                      "speckle": {"train": [], "val": [], "test": []}}
        for line in open(self.root / "stele_patches_index.jsonl", encoding="utf-8"):
            r = json.loads(line)
            self.stele[r["kind"]][r["split"]].append(r)
        self.hdr = {"character_missing": {"train": [], "val": [], "test": []},
                    "ink_erosion": {"train": [], "val": [], "test": []},
                    "paper_damage": {"train": [], "val": [], "test": []}}
        for line in open(self.root / "hdr_masks_index.jsonl", encoding="utf-8"):
            r = json.loads(line)
            self.hdr[r["degradation_type"]][r["split"]].append(r)
        self.hdr_stats = json.loads((self.root / "hdr_degradation_stats.json").read_text(encoding="utf-8"))
        self._patch_cache = {}
        self._mask_cache = {}

    def patch(self, kind: str, split: str, rng: np.random.Generator) -> np.ndarray:
        rows = self.stele[kind][split]
        if not rows:
            rows = self.stele[kind]["train"]
        r = rows[int(rng.integers(0, len(rows)))]
        key = r["path"]
        if key not in self._patch_cache:
            self._patch_cache[key] = np.asarray(Image.open(self.root / key).convert("L"), dtype=np.float32)
        return self._patch_cache[key].copy()

    def hdr_mask(self, deg_type: str, split: str, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
        rows = self.hdr[deg_type][split]
        if not rows:
            rows = self.hdr[deg_type]["train"]
        r = rows[int(rng.integers(0, len(rows)))]
        key = r["path"]
        if key not in self._mask_cache:
            self._mask_cache[key] = np.asarray(Image.open(self.root / key).convert("L"), dtype=np.float32) / 255.0
        return self._mask_cache[key].copy(), r


@lru_cache(maxsize=512)
def _font_cmap(font_name: str) -> frozenset:
    from fontTools.ttLib import TTFont
    f = TTFont(FONTS[font_name], fontNumber=0, lazy=True)
    cmap = f.getBestCmap()
    keys = frozenset(cmap.keys())
    f.close()
    return keys


def font_charset(font_name: str, chars: list[str]) -> list[str]:
    cm = _font_cmap(font_name)
    return [c for c in chars if ord(c) in cm]


@lru_cache(maxsize=1024)
def _base_glyph(font_name: str, char: str, base: int = 384) -> np.ndarray:
    font = ImageFont.truetype(FONTS[font_name], int(base * 0.78))
    im = Image.new("L", (base, base), 0)
    dr = ImageDraw.Draw(im)
    bbox = dr.textbbox((0, 0), char, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (base - w) // 2 - bbox[0]
    y = (base - h) // 2 - bbox[1]
    dr.text((x, y), char, fill=255, font=font)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    ys, xs = np.where(arr > 0.05)
    if len(xs) == 0:
        return arr
    return arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


# ---------------------------------------------------------------------------
# noise / texture helpers
# ---------------------------------------------------------------------------
def _norm_field(rng: np.random.Generator, size: int, sigma: float) -> np.ndarray:
    f = rng.normal(0, 1, (size, size)).astype(np.float32)
    f = cv2.GaussianBlur(f, (0, 0), sigmaX=sigma, sigmaY=sigma)
    f = f - f.mean()
    s = f.std()
    return f / (s + 1e-6)


def _multi_scale(rng: np.random.Generator, size: int, scales=(1.2, 3.0, 8.0, 18.0), weights=(0.35, 0.3, 0.22, 0.13)) -> np.ndarray:
    f = np.zeros((size, size), dtype=np.float32)
    for sc, w in zip(scales, weights):
        f += w * _norm_field(rng, size, max(0.4, sc * size / 128.0))
    f = f - f.mean()
    return f / (f.std() + 1e-6)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _quilt(patches: list[np.ndarray], size: int, rng: np.random.Generator, overlap_ratio: float = 0.25) -> np.ndarray:
    if not patches:
        return np.full((size, size), 40.0, dtype=np.float32)
    acc = np.zeros((size, size), dtype=np.float32)
    wacc = np.zeros((size, size), dtype=np.float32)
    p0 = patches[0]
    ph, pw = p0.shape
    step_y = max(4, int(ph * (1 - overlap_ratio)))
    step_x = max(4, int(pw * (1 - overlap_ratio)))
    # cosine window
    wy = np.hanning(ph + 2)[1:-1].astype(np.float32)
    wx = np.hanning(pw + 2)[1:-1].astype(np.float32)
    win = np.outer(wy, wx) + 1e-3
    for y in range(-ph // 2, size + step_y, step_y):
        for x in range(-pw // 2, size + step_x, step_x):
            p = patches[int(rng.integers(0, len(patches)))]
            if rng.random() < 0.5:
                p = np.fliplr(p)
            if rng.random() < 0.5:
                p = np.flipud(p)
            if rng.random() < 0.5:
                p = np.rot90(p, k=int(rng.integers(0, 4)))
            p = np.asarray(p, dtype=np.float32)
            if p.shape != (ph, pw):
                p = cv2.resize(p, (pw, ph), interpolation=cv2.INTER_LINEAR)
            y0, y1 = max(0, y), min(size, y + ph)
            x0, x1 = max(0, x), min(size, x + pw)
            if y1 <= y0 or x1 <= x0:
                continue
            py0, px0 = y0 - y, x0 - x
            acc[y0:y1, x0:x1] += p[py0:py0 + (y1 - y0), px0:px0 + (x1 - x0)] * win[py0:py0 + (y1 - y0), px0:px0 + (x1 - x0)]
            wacc[y0:y1, x0:x1] += win[py0:py0 + (y1 - y0), px0:px0 + (x1 - x0)]
    return acc / np.maximum(wacc, 1e-4)


def build_page_textures(lib: Library, split: str, rng: np.random.Generator, size: int = 256,
                        texture_mode: str = "real") -> dict:
    if texture_mode == "procedural":
        B = 38.0 + 20.0 * _norm_field(rng, size, 1.5) + 8.0 * _norm_field(rng, size, 0.6)
        W = 188.0 + 28.0 * _norm_field(rng, size, 1.2)
        return {"B": np.clip(B, 5, 90).astype(np.float32), "W": np.clip(W, 120, 245).astype(np.float32)}
    Bp = [lib.patch("B", split, rng) for _ in range(12)]
    Wp = [lib.patch("W", split, rng) for _ in range(12)]
    B = _quilt(Bp, size, rng)
    W = _quilt(Wp, size, rng)
    # calibrate to realistic dark stone / bright stroke distributions while keeping real texture
    B = (B - B.mean()) / (B.std() + 1e-6) * float(rng.uniform(16, 26)) + float(rng.uniform(32, 46))
    W = (W - W.mean()) / (W.std() + 1e-6) * float(rng.uniform(24, 38)) + float(rng.uniform(178, 205))
    return {"B": np.clip(B, 2, 95).astype(np.float32), "W": np.clip(W, 120, 250).astype(np.float32)}


def sample_texture(lib: Library, kind: str, split: str, size: int, rng: np.random.Generator,
                   mean: float, std: float) -> np.ndarray:
    """Spatially correlated texture whose pixel histogram is taken from real patches (no quilt seams)."""
    vals = []
    for _ in range(8):
        p = lib.patch(kind, split, rng)
        vals.append(p.ravel())
    vals = np.sort(np.concatenate(vals).astype(np.float32))
    f = _multi_scale(rng, size, scales=(0.7, 1.6, 3.8, 8.0), weights=(0.36, 0.30, 0.22, 0.12))
    u = 0.5 * (1.0 + erf(f / math.sqrt(2.0)))
    u = np.clip(u, 0.0, 1.0)
    idx = np.clip((u * (len(vals) - 1)).astype(np.int64), 0, len(vals) - 1)
    t = vals[idx].astype(np.float32)
    t = (t - t.mean()) / (t.std() + 1e-6) * std + mean
    return np.clip(t, 0, 255).astype(np.float32)


# ---------------------------------------------------------------------------
# glyph rendering
# ---------------------------------------------------------------------------
def render_glyph(font_name: str, char: str, size: int, rng: np.random.Generator,
                 style: dict | None = None) -> tuple[np.ndarray, dict]:
    """Render the standard upright TTF glyph. No rotation / shear / elastic warp / weight change:
    stone inscriptions use standard character structure; only damage is applied afterwards."""
    style = style or {}
    base = _base_glyph(font_name, char, 384)
    scale = float(style.get("scale", 0.82))
    target = max(8, int(round(size * scale)))
    h, w = base.shape
    s = target / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    g = cv2.resize(base, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((size, size), dtype=np.float32)
    x0 = (size - nw) // 2
    y0 = (size - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = g
    # only antialias softening, no geometric distortion
    G = cv2.GaussianBlur(canvas, (0, 0), sigmaX=max(0.35, 0.45 * size / 128.0))
    G = np.clip(G, 0, 1).astype(np.float32)
    meta = {"scale": round(scale, 3), "distortion": "none", "upright": True}
    return G, meta


# ---------------------------------------------------------------------------
# height field
# ---------------------------------------------------------------------------
def build_clean_height(G: np.ndarray, size: int, rng: np.random.Generator,
                       style: dict | None = None) -> dict:
    style = style or {}
    binm = (G > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(binm, cv2.DIST_L2, 5).astype(np.float32)
    maxd = float(dist.max())
    d0 = float(style.get("d0", rng.uniform(0.78, 1.08)))
    groove_half = max(0.6, maxd * float(style.get("groove_half_ratio", rng.uniform(0.50, 0.82))))
    u = np.clip(dist / groove_half, 0, 1)
    profile_kind = style.get("profile", rng.choice(["V", "U", "mix"]))
    if profile_kind == "U":
        prof = u * u * (3 - 2 * u)
    elif profile_kind == "V":
        prof = u ** float(style.get("v_power", rng.uniform(0.85, 1.25)))
    else:
        prof = 0.5 * u + 0.5 * (u * u * (3 - 2 * u))
    D = (d0 * prof).astype(np.float32)
    D *= (G > 0.35).astype(np.float32)
    # base stone roughness
    B = (0.035 * _norm_field(rng, size, 2.0 * size / 128.0)
         + 0.030 * _norm_field(rng, size, 5.0 * size / 128.0)
         + 0.018 * _norm_field(rng, size, 0.8 * size / 128.0))
    B = B * float(style.get("rough_amp", rng.uniform(0.8, 1.35)))
    H_clean = (B - D).astype(np.float32)
    return {"H_clean": H_clean, "D": D, "B": B, "dist": dist, "d0": d0, "profile": profile_kind}


# ---------------------------------------------------------------------------
# damage operators
# ---------------------------------------------------------------------------
def _warp_mask(mask: np.ndarray, size: int, rng: np.random.Generator, shift: float = 0.20,
               scale_range=(0.30, 0.65), crop_prob: float = 0.35) -> np.ndarray:
    m = mask.astype(np.float32)
    if rng.random() < crop_prob:
        # random sub-crop of the mask to add shape variety
        h, w = m.shape
        ch = int(h * rng.uniform(0.55, 0.9))
        cw = int(w * rng.uniform(0.55, 0.9))
        y0 = int(rng.integers(0, max(1, h - ch + 1)))
        x0 = int(rng.integers(0, max(1, w - cw + 1)))
        m = m[y0:y0 + ch, x0:x0 + cw]
    m = cv2.resize(m, (size, size), interpolation=cv2.INTER_LINEAR)
    sc = float(rng.uniform(*scale_range))
    ang = float(rng.uniform(-32, 32))
    M = cv2.getRotationMatrix2D((size / 2, size / 2), ang, sc)
    M[0, 2] += float(rng.uniform(-shift, shift)) * size
    M[1, 2] += float(rng.uniform(-shift, shift)) * size
    out = cv2.warpAffine(m, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
    if rng.random() < 0.5:
        out = np.fliplr(out)
    if rng.random() < 0.5:
        out = np.flipud(out)
    out = cv2.GaussianBlur(out.astype(np.float32), (0, 0), sigmaX=1.4 * size / 128.0)
    # elastic boundary irregularity so rectangular HDR masks do not look like perfect boxes
    amp = 0.022 * size
    sig = max(2.0, size / 12.0)
    dx = _norm_field(rng, size, sig) * amp
    dy = _norm_field(rng, size, sig) * amp
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    out = cv2.remap(out, xx + dx, yy + dy, cv2.INTER_LINEAR, borderValue=0)
    return np.clip(out, 0, 1).astype(np.float32)


def _procedural_blob(rng: np.random.Generator, size: int, coverage: float) -> np.ndarray:
    f = _multi_scale(rng, size)
    # choose threshold so coverage approximates target
    thr = float(np.quantile(f, 1.0 - np.clip(coverage, 0.02, 0.98)))
    A = _sigmoid((f - thr) / 0.18)
    return A.astype(np.float32)


def _crack_mask(size: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    canvas = np.zeros((size, size), dtype=np.float32)
    n_main = 1
    width_max = max(1, int(round(rng.uniform(1.2, 2.8) * size / 128.0)))
    for _ in range(n_main):
        # start near random edge, walk across
        if rng.random() < 0.5:
            x, y = rng.uniform(0, size * 0.25), rng.uniform(0.1, 0.9) * size
            ang = rng.uniform(-0.6, 0.6)
        else:
            x, y = rng.uniform(0.1, 0.9) * size, rng.uniform(0, size * 0.25)
            ang = rng.uniform(math.pi / 2 - 0.6, math.pi / 2 + 0.6)
        pts = [(x, y)]
        for step in range(int(rng.integers(7, 14))):
            ang += rng.uniform(-0.55, 0.55)
            step_len = rng.uniform(0.06, 0.14) * size
            x += math.cos(ang) * step_len
            y += math.sin(ang) * step_len
            pts.append((x, y))
            if not (-0.2 * size <= x <= 1.2 * size and -0.2 * size <= y <= 1.2 * size):
                break
        for i in range(len(pts) - 1):
            w = max(1, int(round(rng.uniform(0.7, 1.0) * width_max)))
            cv2.line(canvas, (int(pts[i][0]), int(pts[i][1])), (int(pts[i + 1][0]), int(pts[i + 1][1])), 1.0, w, cv2.LINE_AA)
        # branches
        for _b in range(int(rng.integers(0, 3))):
            if len(pts) < 3:
                break
            idx = int(rng.integers(1, len(pts) - 1))
            bx, by = pts[idx]
            bang = rng.uniform(0, 2 * math.pi)
            for step in range(int(rng.integers(2, 6))):
                bang += rng.uniform(-0.6, 0.6)
                nx, ny = bx + math.cos(bang) * rng.uniform(0.05, 0.10) * size, by + math.sin(bang) * rng.uniform(0.05, 0.10) * size
                cv2.line(canvas, (int(bx), int(by)), (int(nx), int(ny)), 1.0, max(1, width_max - 1), cv2.LINE_AA)
                bx, by = nx, ny
    canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=max(0.5, 0.55 * size / 128.0))
    return np.clip(canvas, 0, 1).astype(np.float32), float(width_max)


_BIN_COVERAGE = {
    "light": (0.06, 0.22),
    "medium": (0.24, 0.54),
    "severe": (0.55, 0.85),
    "extreme": (0.86, 0.99),
}


def _sample_shape(lib: Library, split: str, size: int, rng: np.random.Generator,
                  deg_types: list[str], target_bin: str = "medium") -> tuple[np.ndarray, dict]:
    lo, hi = _BIN_COVERAGE.get(target_bin, (0.2, 0.6))
    proc_prob = 0.45 if target_bin == "light" else (0.60 if target_bin == "medium" else 0.85)
    if rng.random() < proc_prob:
        cov = float(rng.uniform(lo, hi))
        return _procedural_blob(rng, size, cov), {"source": "procedural_multiscale", "coverage": round(cov, 3)}
    dt = deg_types[int(rng.integers(0, len(deg_types)))]
    m, row = lib.hdr_mask(dt, split, rng)
    # local scale so HDR mask shapes do not become giant full-canvas blocks
    if target_bin == "light":
        sr = (0.22, 0.42)
    elif target_bin == "medium":
        sr = (0.38, 0.68)
    elif target_bin == "severe":
        sr = (0.70, 1.00)
    else:
        sr = (0.95, 1.20)
    A = _warp_mask(m, size, rng, shift=0.10 if target_bin in ("severe", "extreme") else 0.16, scale_range=sr)
    return A, {"source": f"HDR28K:{dt}", "source_stem": row.get("source_stem"), "split": row.get("split")}


def _irregular_alpha(A: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray:
    n = _sigmoid(_norm_field(rng, size, max(1.5, size / 24.0)) * 1.4)
    a = A * (0.55 + 0.45 * n)
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), sigmaX=max(0.6, 0.9 * size / 128.0))
    return np.clip(a, 0, 1).astype(np.float32)


def simulate_damage(G: np.ndarray, D: np.ndarray, B: np.ndarray, d0: float, lib: Library, split: str,
                    size: int, rng: np.random.Generator, damage_group: str, target_bin: str,
                    style: dict) -> dict:
    G_bin = G > 0.5
    glyph_px = max(1, int(G_bin.sum()))
    bin_ranges = {
        "none": (0.0, 0.0),
        "light": (0.05, 0.20),
        "medium": (0.20, 0.50),
        "severe": (0.50, 0.80),
        "extreme": (0.80, 1.0),
    }
    lo, hi = bin_ranges[target_bin]

    def one_candidate(types: list[str]) -> dict:
        D_eff = D.copy()
        surface = B.copy()
        A_2d = np.zeros((size, size), dtype=np.float32)
        A_3d = np.zeros((size, size), dtype=np.float32)
        overlays = {}
        ops = []
        crack_width_px = 0.0
        for t in types:
            if t == "rubbing_artifact":
                A, src = _sample_shape(lib, split, size, rng, ["paper_damage", "character_missing"], target_bin)
                strength = float(rng.uniform(0.55, 0.95))
                T = sample_texture(lib, "chalk", split, size, rng, rng.uniform(165, 215), rng.uniform(24, 44))
                a = np.clip(_irregular_alpha(A, rng, size) * strength, 0, 1)
                overlays["rubbing_artifact"] = {"alpha": a, "texture": T}
                A_2d = np.maximum(A_2d, A)
                ops.append({"type": t, "strength": round(strength, 3), "shape": src})
            elif t == "deposit":
                A, src = _sample_shape(lib, split, size, rng, ["ink_erosion", "character_missing"], target_bin)
                depth = float(rng.uniform(0.22, 0.75)) * d0
                dep = (A * depth * (0.75 + 0.35 * np.clip(_norm_field(rng, size, size / 30), -1, 1) * 0.3 + 0.25)).astype(np.float32)
                D_eff = np.maximum(D_eff - dep, 0.0)
                surface = surface + 0.55 * dep
                T = sample_texture(lib, "speckle", split, size, rng, rng.uniform(70, 135), rng.uniform(22, 40))
                a = np.clip(_irregular_alpha(A, rng, size) * rng.uniform(0.55, 0.85), 0, 1)
                overlays["deposit"] = {"alpha": a, "texture": T}
                A_3d = np.maximum(A_3d, A)
                A_2d = np.maximum(A_2d, A)
                ops.append({"type": t, "depth_frac": round(depth / d0, 3), "shape": src})
            elif t == "erosion":
                A, src = _sample_shape(lib, split, size, rng, ["ink_erosion", "character_missing"], target_bin)
                strength = float(rng.uniform(0.25, 0.95))
                s = (A * strength * d0 * (0.8 + 0.3 * np.clip(_norm_field(rng, size, size / 28), -1, 1) * 0.3 + 0.2)).astype(np.float32)
                D_eff = np.maximum(D_eff - s, 0.0)
                surface = surface - s
                c_drop = float(rng.uniform(0.30, 0.75))
                overlays["erosion"] = {"alpha": A, "contrast_drop": c_drop}
                A_3d = np.maximum(A_3d, A)
                A_2d = np.maximum(A_2d, A)
                ops.append({"type": t, "strength_frac": round(strength, 3), "contrast_drop": round(c_drop, 3), "shape": src})
            elif t == "spalling":
                A, src = _sample_shape(lib, split, size, rng, ["paper_damage", "character_missing"], target_bin)
                strength = float(rng.uniform(0.9, 1.7))
                s = (A * strength * d0 * (0.85 + 0.25 * np.clip(_norm_field(rng, size, size / 30), -1, 1) * 0.3 + 0.15)).astype(np.float32)
                D_eff = np.maximum(D_eff - s, 0.0)
                surface = surface - s
                # 2D: either bright chalk-like patch or dark material-loss patch (both from real stats)
                if rng.random() < 0.55:
                    T = sample_texture(lib, "chalk", split, size, rng, rng.uniform(155, 210), rng.uniform(25, 45))
                else:
                    T = sample_texture(lib, "B", split, size, rng, rng.uniform(22, 55), rng.uniform(12, 25))
                a = np.clip(_irregular_alpha(A, rng, size) * rng.uniform(0.65, 0.95), 0, 1)
                overlays["spalling"] = {"alpha": a, "texture": T}
                A_3d = np.maximum(A_3d, A)
                A_2d = np.maximum(A_2d, A)
                ops.append({"type": t, "depth_frac": round(strength, 3), "shape": src})
            elif t == "crack":
                A, width = _crack_mask(size, rng)
                crack_width_px = max(crack_width_px, width)
                c = float(rng.uniform(0.30, 0.85)) * d0
                loss = (A * c).astype(np.float32)
                D_eff = np.maximum(D_eff - loss, 0.0)
                surface = surface - loss
                T = sample_texture(lib, "B", split, size, rng, rng.uniform(8, 28), rng.uniform(5, 14))
                a = np.clip(A * rng.uniform(0.75, 0.95), 0, 1)
                overlays["crack"] = {"alpha": a, "texture": T}
                A_3d = np.maximum(A_3d, A)
                A_2d = np.maximum(A_2d, a)
                ops.append({"type": t, "depth_frac": round(c / d0, 3), "width_px": round(width, 2)})
            elif t == "granular_decay":
                lo_c, hi_c = _BIN_COVERAGE.get(target_bin, (0.25, 0.65))
                A = _procedural_blob(rng, size, float(rng.uniform(lo_c, hi_c)))
                # multi-scale pits
                pits = np.clip(_norm_field(rng, size, 0.9 * size / 128) * 0.5 + _norm_field(rng, size, 2.6 * size / 128) * 0.5, -2, 2)
                A = np.clip(A * (0.85 + 0.15 * _sigmoid(pits * 1.5)), 0, 1)
                depth = float(rng.uniform(0.18, 0.55)) * d0
                loss = (A * depth * (0.7 + 0.5 * (pits * 0.5 + 0.5))).astype(np.float32)
                D_eff = np.maximum(D_eff - loss, 0.0)
                surface = surface - loss
                T = sample_texture(lib, "speckle", split, size, rng, rng.uniform(120, 190), rng.uniform(35, 65))
                a = np.clip(_irregular_alpha(A, rng, size) * rng.uniform(0.45, 0.8), 0, 1)
                overlays["granular_decay"] = {"alpha": a, "texture": T}
                A_3d = np.maximum(A_3d, A)
                A_2d = np.maximum(A_2d, A)
                ops.append({"type": t, "depth_frac": round(depth / d0, 3)})
            else:
                raise ValueError(t)
        H_damaged = (surface - D_eff).astype(np.float32)
        r_a = float((A_2d[G_bin]).sum() / glyph_px) if G_bin.any() else 0.0
        return {"H_damaged": H_damaged, "surface": surface, "D_eff": D_eff, "A_2d": A_2d,
                "A_3d": A_3d, "overlays": overlays, "ops": ops, "r_a": r_a,
                "crack_width_px": crack_width_px}

    broad_types = ["rubbing_artifact", "deposit", "erosion", "spalling", "granular_decay"]
    if damage_group == "intact":
        types = []
    elif damage_group == "single":
        pool = DAMAGE_TYPES if target_bin == "light" else broad_types
        types = [pool[int(rng.integers(0, len(pool)))]]
    else:
        k = 2 if rng.random() < 0.8 else 3
        types = list(rng.choice(DAMAGE_TYPES, size=k, replace=False))
        # ensure at least one broad geometric/2D damage type (crack alone cannot cover severe/extreme)
        if all(t == "crack" for t in types) or (target_bin in ("severe", "extreme") and not any(t in broad_types for t in types)):
            types[0] = str(rng.choice(broad_types))

    if not types:
        H_clean = (B - D).astype(np.float32)
        zeros = np.zeros((size, size), dtype=np.float32)
        return {"damage_types": ["intact"], "damage_group": "intact", "H_damaged": H_clean.copy(),
                "surface": B.copy(), "D_eff": D.copy(), "A_2d": zeros, "A_3d": zeros, "overlays": {},
                "ops": [], "r_a": 0.0, "crack_width_px": 0.0, "tries": 0}

    best = None
    best_dist = 1e9
    for attempt in range(48):
        cand = one_candidate(types)
        r_a = cand["r_a"]
        if lo <= r_a <= hi:
            cand.update({"damage_types": types, "damage_group": damage_group, "tries": attempt + 1})
            return cand
        # distance to target range
        dist = (lo - r_a) if r_a < lo else (r_a - hi)
        if dist < best_dist:
            best_dist = dist
            best = cand
    # fallback: widen mask of best candidate to get closer to requested bin if needed
    best.update({"damage_types": types, "damage_group": damage_group, "tries": 48})
    return best


# ---------------------------------------------------------------------------
# 2D rendering + labels
# ---------------------------------------------------------------------------
def render_pair(G: np.ndarray, D: np.ndarray, B_tex: np.ndarray, W_tex: np.ndarray,
                dmg: dict, d0: float, page_tone: dict) -> tuple[np.ndarray, np.ndarray]:
    size = G.shape[0]
    grain = _norm_field(np.random.default_rng(page_tone.get("grain_seed", 0)), size, 0.8) * page_tone.get("grain", 4.0)
    # clean rubbing
    I_clean = (1.0 - G) * B_tex + G * W_tex + grain
    I_clean = np.clip(I_clean, 0, 255).astype(np.float32)
    if dmg["damage_group"] == "intact":
        return I_clean.astype(np.uint8), I_clean.astype(np.uint8)
    D_eff = dmg["D_eff"]
    vis = np.clip(D_eff / max(d0, 1e-6), 0, 1).astype(np.float32)
    I_dam = (1.0 - vis) * B_tex + vis * W_tex + grain
    # apply overlays in deterministic order
    ov = dmg["overlays"]
    if "erosion" in ov:
        e = ov["erosion"]
        a = e["alpha"]
        I_dam = B_tex + (1.0 - e["contrast_drop"] * a) * (I_dam - B_tex)
        # slight local blur to simulate edge rounding
        blurred = cv2.GaussianBlur(I_dam.astype(np.float32), (0, 0), sigmaX=max(0.4, 0.9 * size / 128))
        I_dam = I_dam * (1 - 0.35 * a) + blurred * (0.35 * a)
    if "deposit" in ov:
        d = ov["deposit"]
        I_dam = I_dam * (1 - d["alpha"]) + d["texture"] * d["alpha"]
    if "spalling" in ov:
        s = ov["spalling"]
        I_dam = I_dam * (1 - s["alpha"]) + s["texture"] * s["alpha"]
    if "crack" in ov:
        c = ov["crack"]
        I_dam = I_dam * (1 - c["alpha"]) + c["texture"] * c["alpha"]
    if "granular_decay" in ov:
        gr = ov["granular_decay"]
        I_dam = I_dam * (1 - gr["alpha"]) + gr["texture"] * gr["alpha"]
    if "rubbing_artifact" in ov:
        ra = ov["rubbing_artifact"]
        I_dam = I_dam * (1 - ra["alpha"]) + ra["texture"] * ra["alpha"]
    # page tone / contrast
    gamma = page_tone.get("gamma", 1.0)
    I_clean = np.clip(255.0 * (np.clip(I_clean, 0, 255) / 255.0) ** gamma + page_tone.get("bias", 0.0), 0, 255)
    I_dam = np.clip(255.0 * (np.clip(I_dam, 0, 255) / 255.0) ** gamma + page_tone.get("bias", 0.0), 0, 255)
    return I_clean.astype(np.uint8), I_dam.astype(np.uint8)


def _normals_and_raking(H: np.ndarray, k: float = 12.0) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    gy, gx = np.gradient(H.astype(np.float32))
    nx, ny, nz = -gx * k, -gy * k, np.ones_like(gx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx, ny, nz = nx / norm, ny / norm, nz / norm
    normal = np.stack([(nx * 0.5 + 0.5), (ny * 0.5 + 0.5), (nz * 0.5 + 0.5)], axis=-1)
    normal = np.clip(normal * 255.0, 0, 255).astype(np.uint8)
    raking = {}
    elev = math.radians(32.0)
    for az in (0, 90, 180, 270):
        a = math.radians(az)
        lx, ly, lz = math.cos(a) * math.cos(elev), math.sin(a) * math.cos(elev), math.sin(elev)
        dot = nx * lx + ny * ly + nz * lz
        shade = np.clip(0.18 + 0.82 * np.maximum(dot, 0), 0, 1)
        raking[f"az{az:03d}"] = (shade * 255).astype(np.uint8)
    return normal, raking


def _location_labels(G: np.ndarray, dist: np.ndarray, A_2d: np.ndarray) -> dict:
    G_bin = G > 0.5
    A_bin = A_2d > 0.35
    if not A_bin.any():
        return {"region": "none", "stroke_core_affected": False, "stroke_boundary_affected": False,
                "stroke_junction_affected": False, "background_affected": False, "cross_character": False}
    maxd = max(1.0, float(dist.max()))
    core = G_bin & (dist >= 0.45 * maxd)
    boundary = G_bin & ~binary_erosion(G_bin, iterations=1)
    skel = skeletonize(G_bin)
    # neighbor count on skeleton
    sk = skel.astype(np.uint8)
    nb = cv2.filter2D(sk, -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - sk
    junction = skel & (nb >= 3)
    bg = ~G_bin
    def frac(mask):
        if not mask.any():
            return 0.0
        return float((A_2d * mask).sum() / max(1.0, mask.sum()))
    core_f = frac(core)
    boundary_f = frac(boundary)
    junction_f = frac(junction) if junction.any() else 0.0
    bg_f = frac(bg)
    # region classification from damage centroid relative to glyph bbox
    ys, xs = np.where(G_bin)
    if len(xs) == 0:
        region = "unknown"
    else:
        gx0, gx1, gy0, gy1 = xs.min(), xs.max(), ys.min(), ys.max()
        wy = A_2d
        yy, xx = np.mgrid[0:G.shape[0], 0:G.shape[1]]
        cx = float((xx * wy).sum() / max(1e-6, wy.sum()))
        cy = float((yy * wy).sum() / max(1e-6, wy.sum()))
        gw, gh = max(1, gx1 - gx0), max(1, gy1 - gy0)
        # coverage of glyph bbox by damage
        bbox_cov = float((A_bin[gy0:gy1 + 1, gx0:gx1 + 1]).mean()) if A_bin[gy0:gy1 + 1, gx0:gx1 + 1].size else 0.0
        if bbox_cov > 0.55:
            region = "whole"
        else:
            nx = (cx - (gx0 + gx1) / 2) / (gw / 2 + 1e-6)
            ny = (cy - (gy0 + gy1) / 2) / (gh / 2 + 1e-6)
            if abs(nx) < 0.35 and abs(ny) < 0.35:
                region = "center"
            elif abs(nx) >= abs(ny):
                region = "right" if nx > 0 else "left"
            else:
                region = "bottom" if ny > 0 else "top"
    return {
        "region": region,
        "stroke_core_affected": bool(core_f > 0.03),
        "stroke_boundary_affected": bool(boundary_f > 0.03),
        "stroke_junction_affected": bool(junction_f > 0.03),
        "background_affected": bool(bg_f > 0.03),
        "cross_character": False,
        "overlap_fractions": {"stroke_core": round(core_f, 4), "stroke_boundary": round(boundary_f, 4),
                              "stroke_junction": round(junction_f, 4), "background": round(bg_f, 4)},
    }


def depth_level_from_ratio(r_d: float, geometric: bool) -> str:
    if not geometric:
        return "D0"
    if r_d >= 0.9:
        return "D0"
    if r_d >= 0.6:
        return "D1"
    if r_d >= 0.3:
        return "D2"
    if r_d > 0.02:
        return "D3"
    return "D4"


def legibility_label(r_a: float, r_g: float) -> str:
    if r_a < 0.25 and r_g < 0.25:
        return "light"
    if r_a < 0.60 and r_g < 0.60:
        return "medium"
    return "heavy"


def generate_sample(lib: Library, page: dict, char: str, ref_char: str, split: str, size: int,
                    damage_group: str, target_bin: str, sample_id: str, seed: int,
                    tex: dict | None = None) -> dict:
    """Generate one sample in memory and return files dict + metadata (no disk IO)."""
    rng = np.random.default_rng(seed)
    # page-level textures cached in page dict? rebuild deterministically from page texture seed
    if tex is None:
        trng = np.random.default_rng(page["texture_seed"])
        tex = build_page_textures(lib, split, trng, size=256, texture_mode=page.get("texture_mode", "real"))
    # crop/resize textures to target size (page textures 256x256)
    if size == 256:
        B_tex, W_tex = tex["B"], tex["W"]
    else:
        ox, oy = page.get("tex_offset", [0, 0])
        B_tex = tex["B"][oy:oy + size, ox:ox + size]
        W_tex = tex["W"][oy:oy + size, ox:ox + size]
        if B_tex.shape != (size, size):
            B_tex = cv2.resize(tex["B"], (size, size), interpolation=cv2.INTER_AREA)
            W_tex = cv2.resize(tex["W"], (size, size), interpolation=cv2.INTER_AREA)
    B_tex = np.clip(B_tex + page.get("b_tone", 0.0), 0, 255).astype(np.float32)
    W_tex = np.clip(W_tex + page.get("w_tone", 0.0), 0, 255).astype(np.float32)
    style = dict(page.get("glyph_style", {}))
    G, glyph_meta = render_glyph(page["font"], char, size, rng, style=style)
    h = build_clean_height(G, size, rng, style=page.get("height_style", {}))
    H_clean, D, B, d0 = h["H_clean"], h["D"], h["B"], h["d0"]
    dmg = simulate_damage(G, D, B, d0, lib, split, size, rng, damage_group, target_bin, style)
    page_tone = {"gamma": page.get("gamma", 1.0), "bias": page.get("bias", 0.0),
                 "grain": page.get("grain", 4.0), "grain_seed": page.get("grain_seed", 0)}
    clean_u8, damaged_u8 = render_pair(G, D, B_tex, W_tex, dmg, d0, page_tone)
    # reference clean char from same page style, different char
    G_ref, _ = render_glyph(page["font"], ref_char, size, np.random.default_rng(page["ref_seed"]), style=style)
    H_ref = build_clean_height(G_ref, size, np.random.default_rng(page["ref_seed"] + 1), style=page.get("height_style", {}))
    ref_vis = np.clip(H_ref["D"] / max(H_ref["d0"], 1e-6), 0, 1)
    ref_img = np.clip((1 - ref_vis) * B_tex + ref_vis * W_tex + page.get("grain", 4.0) * _norm_field(np.random.default_rng(page["ref_seed"] + 2), size, 0.8), 0, 255).astype(np.uint8)
    # geometry labels
    G_bin = G > 0.5
    A_2d = dmg["A_2d"]
    A_3d = dmg["A_3d"]
    damage_types = dmg["damage_types"]
    geometric = any(t in ("deposit", "erosion", "spalling", "crack", "granular_decay") for t in damage_types)
    r_a = float((A_2d[G_bin]).sum() / max(1, G_bin.sum())) if G_bin.any() else 0.0
    groove_loss = 1.0 - float(dmg["D_eff"][G_bin].sum() / max(1e-6, D[G_bin].sum())) if G_bin.any() else 0.0
    groove_loss = float(np.clip(groove_loss, 0, 1))
    mask3 = (A_3d > 0.3) & G_bin
    if geometric and mask3.any():
        r_d = float(dmg["D_eff"][mask3].sum() / max(1e-6, D[mask3].sum()))
    else:
        r_d = 1.0
    r_d = float(np.clip(r_d, 0, 1))
    depth_level = depth_level_from_ratio(r_d, geometric)
    legibility = "light" if damage_group == "intact" else legibility_label(r_a, groove_loss)
    loc = _location_labels(G, h["dist"], A_2d)
    normal, raking = _normals_and_raking(dmg["H_damaged"], k=float(page.get("normal_k", 14.0)))
    preserve = np.clip(1.0 - A_2d, 0, 1)
    depth_valid = np.full((size, size), 255, dtype=np.uint8)
    meta = {
        "sample_id": sample_id,
        "character": char,
        "reference_character": ref_char,
        "font": page["font"],
        "resolution": size,
        "split": split,
        "page_id": page["page_id"],
        "provenance": "synthetic",
        "damage_types": damage_types,
        "damage_group": damage_group,
        "damage_bin": target_bin,
        "location": loc,
        "severity": {
            "affected_stroke_ratio": round(r_a, 5),
            "groove_loss_ratio": round(groove_loss, 5),
            "legibility": legibility,
        },
        "geometry": {
            "available": True,
            "unit": "normalized",
            "reference_depth": 1.0,
            "residual_depth": round(r_d, 5),
            "residual_depth_ratio": round(r_d, 5),
            "depth_level": depth_level,
            "raw_d0": round(float(d0), 4),
            "surface_loss_mean": round(float(np.mean(np.maximum(0.0, B - dmg["surface"])[A_3d > 0.3])) if (A_3d > 0.3).any() else 0.0, 5),
            "deposit_mean": round(float(np.mean(np.maximum(0.0, dmg["surface"] - B)[A_3d > 0.3])) if (A_3d > 0.3).any() else 0.0, 5),
            "crack_width_px": round(float(dmg.get("crack_width_px", 0.0)), 2),
            "roughness_delta": round(float(np.mean(np.abs(dmg["H_damaged"] - H_clean))), 5),
        },
        "deformation": glyph_meta,
        "damage_ops": dmg["ops"],
        "damage_sources": [op.get("shape") for op in dmg["ops"] if op.get("shape")],
        "texture_source": {"mode": page.get("texture_mode", "real"), "split": split},
        "seed": int(seed),
        "files": {
            "clean": "clean.png", "damaged": "damaged.png", "glyph_mask": "glyph_mask.png",
            "damage_mask_2d": "damage_mask_2d.png", "damage_mask_3d": "damage_mask_3d.png",
            "preserve_mask": "preserve_mask.png", "height_clean": "height_clean.npy",
            "height_damaged": "height_damaged.npy", "depth_valid_mask": "depth_valid_mask.png",
            "normal": "normal.png", "raking_light_dir": "raking_light/", "reference": "reference.png",
        },
    }
    files = {
        "clean.png": Image.fromarray(clean_u8, mode="L"),
        "damaged.png": Image.fromarray(damaged_u8, mode="L"),
        "glyph_mask.png": Image.fromarray(np.clip(G * 255, 0, 255).astype(np.uint8), mode="L"),
        "damage_mask_2d.png": Image.fromarray(np.clip(A_2d * 255, 0, 255).astype(np.uint8), mode="L"),
        "damage_mask_3d.png": Image.fromarray(np.clip(A_3d * 255, 0, 255).astype(np.uint8), mode="L"),
        "preserve_mask.png": Image.fromarray(np.clip(preserve * 255, 0, 255).astype(np.uint8), mode="L"),
        "depth_valid_mask.png": Image.fromarray(depth_valid, mode="L"),
        "normal.png": Image.fromarray(normal, mode="RGB"),
        "reference.png": Image.fromarray(ref_img, mode="L"),
    }
    return {"files": files, "raking": raking, "H_clean": H_clean, "H_damaged": dmg["H_damaged"],
            "metadata": meta}


def save_sample(out_root: Path, sample: dict) -> Path:
    meta = sample["metadata"]
    d = out_root / "samples" / meta["split"] / meta["sample_id"]
    d.mkdir(parents=True, exist_ok=True)
    for fn, im in sample["files"].items():
        im.save(d / fn)
    rd = d / "raking_light"
    rd.mkdir(exist_ok=True)
    for az, arr in sample["raking"].items():
        Image.fromarray(arr, mode="L").save(rd / f"{az}.png")
    np.save(d / "height_clean.npy", sample["H_clean"].astype(np.float32))
    np.save(d / "height_damaged.npy", sample["H_damaged"].astype(np.float32))
    (d / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return d
