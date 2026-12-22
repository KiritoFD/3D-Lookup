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

DAMAGE_TYPES = ["rubbing_artifact", "erosion", "spalling", "crack", "granular_decay"]
APPEARANCE_TYPES = ["block", "granular", "linear", "faded"]
APPEARANCE_MAP = {
    "rubbing_artifact": ["block"],
    "spalling": ["block"],
    "erosion": ["faded"],
    "granular_decay": ["granular"],
    "crack": ["linear"],
    "intact": [],
}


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
        self.white_blotch = {"train": [], "val": [], "test": []}
        wb_index = self.root / "white_blotch_index.jsonl"
        if wb_index.exists():
            for line in open(wb_index, encoding="utf-8"):
                r = json.loads(line)
                self.white_blotch[r["split"]].append(r)
        wb_stats = self.root / "white_blotch_stats.json"
        self.white_blotch_stats = json.loads(wb_stats.read_text(encoding="utf-8")) if wb_stats.exists() else {}
        self.hdr_stats = json.loads((self.root / "hdr_degradation_stats.json").read_text(encoding="utf-8"))
        self._patch_cache = {}
        self._mask_cache = {}
        self._wb_cache = {}

    def white_blotch_pair(self, split: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict]:
        rows = self.white_blotch.get(split) or self.white_blotch.get("train") or []
        if not rows:
            size = 128
            return np.zeros((size, size), dtype=np.float32), np.full((size, size), 200, dtype=np.float32), {"source": "none"}
        r = rows[int(rng.integers(0, len(rows)))]
        key = r["id"]
        if key not in self._wb_cache:
            A = np.asarray(Image.open(self.root / r["A_path"]).convert("L"), dtype=np.float32) / 255.0
            T = np.asarray(Image.open(self.root / r["T_path"]).convert("L"), dtype=np.float32)
            self._wb_cache[key] = (A, T)
        A, T = self._wb_cache[key]
        return A.copy(), T.copy(), r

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


def _weathering_field(rng: np.random.Generator, size: int) -> np.ndarray:
    """Low-frequency ~30px-class rock-weathering field matching real FS159/FS138 spall scale
    (where 1 char ~ 69px and weathering chunks are ~25-60px across). NO static, NO ink swirls."""
    sc = max(1.0, size / 128.0)
    hs = max(32, size // 4)
    n1 = cv2.resize(_norm_field(rng, hs, max(1.2, 1.5 * sc)), (size, size), interpolation=cv2.INTER_LINEAR)
    n2 = cv2.resize(_norm_field(rng, hs, max(2.2, 3.4 * sc)), (size, size), interpolation=cv2.INTER_LINEAR)
    n3 = cv2.resize(_norm_field(rng, hs, max(4.0, 6.8 * sc)), (size, size), interpolation=cv2.INTER_LINEAR)
    f = 0.25 * n1 + 0.42 * n2 + 0.33 * n3
    f = f - f.mean()
    return (f / (f.std() + 1e-6)).astype(np.float32)


def _broad_gouges(rng: np.random.Generator, size: int, count: int,
                  prob_map: np.ndarray | None = None,
                  width_range=(10.0, 24.0), len_range=(32.0, 96.0),
                  depth_range=(0.55, 1.25)) -> np.ndarray:
    """~30px-scale broad weathering gouges & chunky stone cleavage scars (低频大刻痕).
    Widths scale proportionally with full-page size (so on P=256/512 they span 0.25-0.65x char width,
    matching real FS159/FS138 spall scars)."""
    if count <= 0:
        return np.zeros((size, size), dtype=np.float32)
    sc = max(1.0, size / 256.0)
    out = np.zeros((size, size), dtype=np.float32)
    if prob_map is not None:
        c_ys, c_xs = np.where(prob_map > 0.22)
        if len(c_xs) >= 16:
            sel = rng.integers(0, len(c_xs), size=count)
            xs, ys = c_xs[sel].astype(np.float32), c_ys[sel].astype(np.float32)
        else:
            xs = rng.uniform(0, size, size=count).astype(np.float32)
            ys = rng.uniform(0, size, size=count).astype(np.float32)
    else:
        xs = rng.uniform(0, size, size=count).astype(np.float32)
        ys = rng.uniform(0, size, size=count).astype(np.float32)

    base_ang = float(rng.choice([0.0, math.pi / 2.0, math.pi / 4.0, -math.pi / 4.0]) + rng.uniform(-0.25, 0.25))
    for x, y in zip(xs, ys):
        ang = base_ang + float(rng.normal(0, 0.38)) if rng.random() < 0.72 else float(rng.uniform(0, 2 * math.pi))
        ln = float(rng.uniform(*len_range) * sc)
        w = max(4, int(round(rng.uniform(*width_range) * sc)))
        dep = float(rng.uniform(*depth_range))
        n_seg = int(rng.integers(3, 6))
        cx, cy = float(x), float(y)
        seg_len = ln / n_seg
        for si in range(n_seg):
            ang += float(rng.normal(0, 0.22))
            nx = cx + math.cos(ang) * seg_len
            ny = cy + math.sin(ang) * seg_len
            taper = 0.70 + 0.30 * math.sin(math.pi * (si + 0.5) / n_seg)
            ws = max(4, int(round(w * taper * rng.uniform(0.80, 1.22))))
            cv2.line(out, (int(cx), int(cy)), (int(nx), int(ny)), float(dep * taper), ws, cv2.LINE_8)
            cx, cy = nx, ny
    # Chunky low-freq stepped edge modulation (rock fracture walls, NOT smooth tubes & NOT static)
    rough = _weathering_field(rng, size)
    mask = out > 0.05
    if mask.any():
        out = np.where(mask, np.clip(out * (0.88 + 0.28 * rough), 0.0, 1.40), 0.0)
    out = cv2.GaussianBlur(out, (0, 0), sigmaX=max(0.8, 1.2 * sc))
    return np.clip(out, 0, 1.40).astype(np.float32)


def _discrete_scars(rng: np.random.Generator, size: int, count: int,
                    prob_map: np.ndarray | None = None,
                    len_range=(2.0, 7.0), depth_range=(0.35, 1.0),
                    allow_chips: bool = True, blur_sigma: float = 0.0) -> np.ndarray:
    """Scatter sparse, chunky discrete stone flake chips & short gouge nicks (NO dense TV static!)."""
    if count <= 0:
        return np.zeros((size, size), dtype=np.float32)
    sc = max(1.0, size / 128.0)
    out = np.zeros((size, size), dtype=np.float32)
    if prob_map is not None:
        c_ys, c_xs = np.where(prob_map > 0.25)
        if len(c_xs) >= 8:
            sel = rng.integers(0, len(c_xs), size=count)
            xs, ys = c_xs[sel], c_ys[sel]
        else:
            xs = rng.integers(0, size, size=count)
            ys = rng.integers(0, size, size=count)
    else:
        xs = rng.integers(0, size, size=count)
        ys = rng.integers(0, size, size=count)

    base_ang = float(rng.choice([0.0, math.pi / 2.0]) + rng.uniform(-0.28, 0.28))
    kinds = rng.random(count)
    depths = rng.uniform(depth_range[0], depth_range[1], size=count)
    for x, y, kd, dep in zip(xs, ys, kinds, depths):
        xi, yi = int(x), int(y)
        if allow_chips and kd < 0.55:
            rr = float(rng.uniform(1.8, 4.2) * sc)
            nv = int(rng.integers(4, 7))
            angs = np.sort(rng.uniform(0, 2 * math.pi, size=nv))
            rad_j = rr * rng.uniform(0.55, 1.25, size=nv)
            pts = np.stack([xi + np.cos(angs) * rad_j, yi + np.sin(angs) * rad_j], axis=-1).astype(np.int32)
            cv2.fillConvexPoly(out, pts, float(dep))
        else:
            ang = base_ang + float(rng.normal(0, 0.45)) if rng.random() < 0.65 else float(rng.uniform(0, 2 * math.pi))
            ln = float(rng.uniform(*len_range) * sc)
            x2 = max(0, min(size - 1, int(round(xi + math.cos(ang) * ln))))
            y2 = max(0, min(size - 1, int(round(yi + math.sin(ang) * ln))))
            w = 1 if not allow_chips else max(1, int(round(rng.uniform(1.0, 2.0) * sc)))
            cv2.line(out, (xi, yi), (x2, y2), float(dep), w, cv2.LINE_8)
    if blur_sigma > 0.0:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=blur_sigma * sc)
    return out.astype(np.float32)


def _island_field(rng: np.random.Generator, size: int) -> np.ndarray:
    """Rough, jagged limestone residual-island field (NO smooth cow-spot ovals, NO TV static).
    Combines coarse 2.5-6px chunks with sharp angular break-up & subtle 1px rock grain."""
    sc = max(1.0, size / 256.0)
    n_coarse = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 3.6 * sc)
    n_coarse = n_coarse / (n_coarse.std() + 1e-6)
    n_med = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 1.35 * sc)
    n_med = n_med / (n_med.std() + 1e-6)
    # angular rock-edge roughness (non-isotropic min/max difference breaks roundness!)
    n_fine = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 0.55 * sc)
    n_fine = n_fine / (n_fine.std() + 1e-6)
    # mild absolute-fold breaks rounded circular peaks into angular stone ridges
    f = 0.44 * n_coarse + 0.34 * (1.0 - np.abs(n_med)) + 0.22 * n_fine
    f = f - f.mean()
    return (f / (f.std() + 1e-6)).astype(np.float32)


def _micro_scratches(rng: np.random.Generator, size: int, count: int,
                     len_range=(3.0, 14.0), depth_range=(0.22, 0.72)) -> np.ndarray:
    """Fine 1px broken brittle scratches on stone surface (NO thick anti-aliased strokes)."""
    if count <= 0:
        return np.zeros((size, size), dtype=np.float32)
    out = np.zeros((size, size), dtype=np.float32)
    base_ang = float(rng.choice([0.0, math.pi / 2.0]) + rng.uniform(-0.35, 0.35))
    for _ in range(count):
        x = float(rng.uniform(0, size))
        y = float(rng.uniform(0, size))
        ang = base_ang + float(rng.normal(0, 0.45)) if rng.random() < 0.6 else float(rng.uniform(0, 2 * math.pi))
        ln = float(rng.uniform(*len_range))
        dep = float(rng.uniform(*depth_range))
        steps = max(2, int(ln / 2.5))
        for s in range(steps):
            if rng.random() < 0.25:
                continue  # broken dashed carving feel
            x0 = x + math.cos(ang) * (s * ln / steps)
            y0 = y + math.sin(ang) * (s * ln / steps)
            ang_j = ang + float(rng.normal(0, 0.18))
            x1 = x0 + math.cos(ang_j) * (ln / steps)
            y1 = y0 + math.sin(ang_j) * (ln / steps)
            cv2.line(out, (int(x0), int(y0)), (int(x1), int(y1)), dep, 1, cv2.LINE_8)
    return np.clip(out, 0, 1.2).astype(np.float32)


def build_page_textures(lib: Library, split: str, rng: np.random.Generator, size: int = 256,
                        texture_mode: str = "real") -> dict:
    """Build real-rubbing base stone (B: deep jet black w/ crisp fine grit) and carved
    stroke (W: crisp off-white w/ dry chalky stone grain) calibrated to FS159/FS138."""
    if texture_mode == "procedural":
        B = 4.0 + 7.5 * _norm_field(rng, size, 0.9) + 3.5 * rng.normal(0, 1, (size, size)).astype(np.float32)
        W = 186.0 + 18.0 * _norm_field(rng, size, 1.0)
    else:
        Bp = [lib.patch("B", split, rng) for _ in range(14)]
        Wp = [lib.patch("W", split, rng) for _ in range(14)]
        B = _quilt(Bp, size, rng)
        W = _quilt(Wp, size, rng)
        # Match real FS159/FS138 stone quantiles: p10=1, p25=5-7, black matte with fine dry grit
        b_z = (B - B.mean()) / (B.std() + 1e-6)
        b_mu = float(rng.uniform(0.5, 4.5))
        b_sd = float(rng.uniform(4.0, 8.0))
        B = b_mu + b_z * b_sd
        # subtle dry pixel grain on stone
        B = B + rng.normal(0, 2.2, (size, size)).astype(np.float32)
        w_z = (W - W.mean()) / (W.std() + 1e-6)
        w_mu = float(rng.uniform(172.0, 192.0))
        w_sd = float(rng.uniform(14.0, 22.0))
        W = w_mu + w_z * w_sd + rng.normal(0, 3.0, (size, size)).astype(np.float32)
    # sparse crisp 1px white mineral flecks on dark stone (NO soft ovals on clean stone!)
    specks = _discrete_scars(rng, size, count=max(14, int(size * size / 900)),
                             len_range=(0.8, 2.2), depth_range=(0.45, 0.95), allow_chips=False, blur_sigma=0.0)
    B = np.where(specks > 0.35, B + specks * float(rng.uniform(55.0, 120.0)), B)
    return {"B": np.clip(B, 0, 175).astype(np.float32), "W": np.clip(W, 126, 212).astype(np.float32)}


def sample_texture(lib: Library, kind: str, split: str, size: int, rng: np.random.Generator,
                   mean: float, std: float) -> np.ndarray:
    """Spatially correlated texture whose pixel histogram is taken from real patches (no quilt seams)."""
    vals = []
    for _ in range(8):
        p = lib.patch(kind, split, rng)
        vals.append(p.ravel())
    vals = np.sort(np.concatenate(vals).astype(np.float32))
    f = _multi_scale(rng, size, scales=(1.6, 3.8, 8.5, 18.0), weights=(0.22, 0.28, 0.28, 0.22))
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
                 style: dict | None = None, layout: dict | None = None) -> tuple[np.ndarray, dict]:
    """Standard upright TTF glyph, NO distortion (no rotation/shear/elastic/weight/edge warp).
    Layout only controls uniform scale/placement inside the target box (40%-90% canvas)."""
    style = style or {}
    base = _base_glyph(font_name, char, 384)
    bh, bw = base.shape
    if layout is None:
        box_w = box_h = size * float(style.get("scale", rng.uniform(0.76, 0.86)))
        cx = cy = size / 2.0
    else:
        box_w = float(layout["w"]); box_h = float(layout["h"])
        cx = float(layout["cx"]); cy = float(layout["cy"])
    box_w = max(4.0, box_w); box_h = max(4.0, box_h)
    # uniform scale preserving glyph aspect ratio (no stretching/distortion)
    sc = min(box_w / max(1, bw), box_h / max(1, bh))
    nw, nh = max(2, int(round(bw * sc))), max(2, int(round(bh * sc)))
    g = cv2.resize(base, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((size, size), dtype=np.float32)
    x0 = int(round(cx - nw / 2.0))
    y0 = int(round(cy - nh / 2.0))
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(size, x0 + nw), min(size, y0 + nh)
    if xb > xa and yb > ya:
        canvas[ya:yb, xa:xb] = g[ya - y0:yb - y0, xa - x0:xb - x0]
    # only antialias softening; no geometric/weight/edge distortion
    G = cv2.GaussianBlur(canvas, (0, 0), sigmaX=max(0.35, 0.45 * size / 128.0))
    G = np.clip(G, 0, 1).astype(np.float32)
    meta = {"layout": {"w": round(nw, 2), "h": round(nh, 2), "cx": round(cx, 2), "cy": round(cy, 2)},
            "box": {"w": round(box_w, 2), "h": round(box_h, 2)},
            "distortion": "none", "upright": True}
    return G, meta


# ---------------------------------------------------------------------------
# height field
# ---------------------------------------------------------------------------
def build_clean_height(G: np.ndarray, size: int, rng: np.random.Generator,
                       style: dict | None = None) -> dict:
    """2.5D carved-stone height field with realistic carving micro-elements:
      - asymmetric V/U/chisel bevel profile (hand-chiseled wall slope bias)
      - subtle chisel tool striations inside carved grooves (along stroke tangent)
      - lip micro-chipping along stroke shoulders (height-only; TTF glyph mask G untouched)
      - multi-scale stone grain, directional bedding strata, and sparse natural micro-pits.
    """
    style = style or {}
    sc = max(1.0, size / 128.0)
    binm = (G > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(binm, cv2.DIST_L2, 5).astype(np.float32)
    maxd = float(dist.max()) if dist.size else 1.0
    d0 = float(style.get("d0", rng.uniform(0.82, 1.12)))
    groove_half = max(0.6, maxd * float(style.get("groove_half_ratio", rng.uniform(0.45, 0.78))))
    # mild chisel-angle bevel asymmetry along a page-level chisel azimuth
    ch_ang = float(style.get("chisel_angle", rng.uniform(0, 2 * math.pi)))
    gy, gx = np.gradient(dist)
    gnorm = np.sqrt(gx * gx + gy * gy) + 1e-6
    align = (gx * math.cos(ch_ang) + gy * math.sin(ch_ang)) / gnorm  # -1..1
    asym = float(style.get("chisel_asym", rng.uniform(0.08, 0.24)))
    u = np.clip((dist / groove_half) * (1.0 + asym * align * (dist < groove_half * 1.1)), 0.0, 1.0)
    profile_kind = style.get("profile", rng.choice(["V", "U", "chisel", "mix"]))
    if profile_kind == "U":
        prof = u * u * (3 - 2 * u)
    elif profile_kind == "V":
        prof = u ** float(style.get("v_power", rng.uniform(0.82, 1.22)))
    elif profile_kind == "chisel":
        # flat-ish crisp bottom with steep V-cut shoulder
        prof = np.clip(1.0 - (1.0 - u) ** 2.2, 0.0, 1.0)
    else:
        prof = 0.5 * u + 0.5 * (u * u * (3 - 2 * u))
    D = (d0 * prof).astype(np.float32)

    # chisel striations (directional micro-grooves inside carved letters)
    stri = _norm_field(rng, size, max(0.6, 0.85 * sc))
    klen = max(3, int(round(5 * sc)) | 1)
    kern = np.zeros((klen, klen), dtype=np.float32)
    cv2.line(kern, (0, klen // 2), (klen - 1, klen // 2), 1.0, 1)
    M_k = cv2.getRotationMatrix2D((klen / 2.0 - 0.5, klen / 2.0 - 0.5), math.degrees(ch_ang), 1.0)
    kern = cv2.warpAffine(kern, M_k, (klen, klen))
    kern = kern / max(1e-6, kern.sum())
    stri_dir = cv2.filter2D(stri, -1, kern)
    inside = (G > 0.35).astype(np.float32)
    groove_core = np.clip(dist / max(1.0, 0.5 * groove_half), 0.0, 1.0)
    D = D + (0.045 * d0 * stri_dir * groove_core) * inside
    D = np.clip(D * inside, 0.0, d0 * 1.18).astype(np.float32)

    # subtle stone-lip micro-chipping along stroke shoulders (height only)
    lip = ((dist > 0.0) & (dist <= max(1.5, 1.8 * sc))).astype(np.float32)
    lip_dil = cv2.dilate(lip, np.ones((3, 3), np.uint8))
    lip_noise = _norm_field(rng, size, max(0.55, 0.7 * sc))
    chip = np.maximum(0.0, lip_noise - 1.15) * lip_dil * 0.14 * d0

    # base stone surface micro-relief: multi-scale roughness + subtle directional bedding strata
    bed_ang = float(style.get("bedding_angle", rng.uniform(-0.35, 0.35)))
    raw_bed = _norm_field(rng, size, max(1.2, 1.8 * sc))
    M_b = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), math.degrees(bed_ang), 1.0)
    bed_rot = cv2.warpAffine(raw_bed, M_b, (size, size), borderMode=cv2.BORDER_REFLECT)
    bed_rot = cv2.GaussianBlur(bed_rot, (0, 0), sigmaX=max(2.5, 6.0 * sc), sigmaY=max(0.6, 0.85 * sc))
    M_bi = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), -math.degrees(bed_ang), 1.0)
    strata = cv2.warpAffine(bed_rot, M_bi, (size, size), borderMode=cv2.BORDER_REFLECT)
    strata = strata / (strata.std() + 1e-6)

    rough_amp = float(style.get("rough_amp", rng.uniform(0.70, 1.15)))
    B = (0.020 * _norm_field(rng, size, 1.4 * sc)
         + 0.018 * _norm_field(rng, size, 4.2 * sc)
         + 0.018 * rng.normal(0, 1, (size, size)).astype(np.float32)
         + 0.014 * strata) * rough_amp
    # sparse natural stone micro-nicks & hairline scratches (quiet clean stone)
    nat_pits = _discrete_scars(rng, size, count=max(6, int(size * size / 1800)),
                               len_range=(1.0, 3.0), depth_range=(0.12, 0.32), allow_chips=False) * d0
    nat_scr = _micro_scratches(rng, size, count=max(1, int(size / 84)),
                               len_range=(4.0, 14.0), depth_range=(0.08, 0.22)) * d0
    B_micro = (B - chip - nat_pits - nat_scr).astype(np.float32)
    H_clean = (B_micro - D).astype(np.float32)
    return {"H_clean": H_clean, "D": D, "B": B_micro, "dist": dist, "d0": d0, "profile": profile_kind}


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


def _procedural_blob_lowfreq(rng: np.random.Generator, size: int, coverage: float) -> np.ndarray:
    """Large continuous irregular blob (low-frequency fields only) for spalling."""
    f = (_norm_field(rng, size, size / 4.5) + 0.55 * _norm_field(rng, size, size / 9.0)
         + 0.25 * _norm_field(rng, size, size / 20.0))
    f = (f - f.mean()) / (f.std() + 1e-6)
    thr = float(np.quantile(f, 1.0 - np.clip(coverage, 0.05, 0.98)))
    A = _sigmoid((f - thr) / 0.10)
    return np.clip(A, 0, 1).astype(np.float32)


def _spall_mask(lib: Library, split: str, size: int, rng: np.random.Generator, target_bin: str) -> tuple[np.ndarray, dict]:
    """Large irregular continuous material-loss mask (never a tiny square)."""
    ranges = {"light": (0.22, 0.42), "medium": (0.32, 0.58), "severe": (0.55, 0.82), "extreme": (0.78, 0.97)}
    lo, hi = ranges.get(target_bin, (0.35, 0.75))
    cov = float(rng.uniform(lo, hi))
    if rng.random() < 0.55:
        A = _procedural_blob_lowfreq(rng, size, cov)
        src = {"source": "procedural_lowfreq_spall", "coverage": round(cov, 3)}
    else:
        dt = str(rng.choice(["paper_damage", "character_missing"]))
        m, row = lib.hdr_mask(dt, split, rng)
        sr = (0.95, 1.25) if target_bin in ("severe", "extreme") else (0.65, 0.95)
        A = _warp_mask(m, size, rng, shift=0.08, scale_range=sr, crop_prob=0.15)
        # blend with a low-frequency blob so it is large & continuous, not a lone block
        blob = _procedural_blob_lowfreq(rng, size, min(0.95, cov * 0.85))
        A = np.maximum(A, blob * rng.uniform(0.75, 0.95))
        src = {"source": f"HDR28K:{dt}", "source_stem": row.get("source_stem"), "split": row.get("split")}
    A = cv2.GaussianBlur(A.astype(np.float32), (0, 0), sigmaX=max(1.0, 1.6 * size / 128.0))
    return np.clip(A, 0, 1).astype(np.float32), src


def _crack_mask(size: int, rng: np.random.Generator, center: tuple[float, float] | None = None) -> tuple[np.ndarray, float]:
    """Brittle, razor-jagged stone fissure (1-2px step fracture + tiny discrete flanking chips).
    NO smooth thick branches or round blobs."""
    canvas = np.zeros((size, size), dtype=np.float32)
    width_max = 1 if rng.random() < 0.65 else 2
    cx, cy = center if center is not None else (size / 2.0, size / 2.0)
    sx = cx + rng.uniform(-0.14, 0.14) * size
    sy = cy + rng.uniform(-0.14, 0.14) * size
    base_ang = rng.uniform(0, 2 * math.pi)
    for direction in (1, -1):
        x, y = sx, sy
        ang = base_ang if direction == 1 else base_ang + math.pi
        for _step in range(int(rng.integers(14, 34))):
            ang += float(rng.normal(0, 0.38))
            step_len = float(rng.uniform(2.5, 6.5))
            nx = x + math.cos(ang) * step_len
            ny = y + math.sin(ang) * step_len
            w = 1 if rng.random() < 0.65 else width_max
            val = float(rng.uniform(0.70, 1.0)) if rng.random() < 0.88 else float(rng.uniform(0.35, 0.65))
            cv2.line(canvas, (int(x), int(y)), (int(nx), int(ny)), val, w, cv2.LINE_8)
            x, y = nx, ny
            if not (-0.15 * size <= x <= 1.15 * size and -0.15 * size <= y <= 1.15 * size):
                break
    # short hairline secondary splits
    ys_c, xs_c = np.where(canvas > 0.45)
    for _b in range(int(rng.integers(2, 6))):
        if len(xs_c):
            k = int(rng.integers(0, len(xs_c)))
            bx, by = float(xs_c[k]), float(ys_c[k])
        else:
            bx, by = sx, sy
        bang = base_ang + float(rng.choice([-1, 1]) * rng.uniform(0.45, 1.4))
        for _step in range(int(rng.integers(4, 14))):
            bang += float(rng.normal(0, 0.42))
            nx = bx + math.cos(bang) * float(rng.uniform(2.0, 5.5))
            ny = by + math.sin(bang) * float(rng.uniform(2.0, 5.5))
            cv2.line(canvas, (int(bx), int(by)), (int(nx), int(ny)), float(rng.uniform(0.55, 0.95)), 1, cv2.LINE_8)
            bx, by = nx, ny
    # crisp discrete flaking chips hugging the brittle crack edge
    near = cv2.dilate((canvas > 0.25).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    chips = _discrete_scars(rng, size, count=max(18, int(size * 0.35)),
                            prob_map=near, len_range=(1.0, 4.0), depth_range=(0.45, 1.0), allow_chips=True)
    out = np.maximum(canvas, chips * near * 0.95)
    # break tiny segments with dry pixel noise so the fissure looks chiseled/broken
    dry = rng.uniform(0.0, 1.0, (size, size)).astype(np.float32)
    out = np.where((out > 0.05) & (dry < 0.08), out * 0.25, out)
    return np.clip(out, 0, 1).astype(np.float32), float(width_max)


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


def _warp_pair(A: np.ndarray, T: np.ndarray, size: int, rng: np.random.Generator,
               scale: float, shift: float = 0.18) -> tuple[np.ndarray, np.ndarray]:
    A0 = cv2.resize(A.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    T0 = cv2.resize(T.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    ang = float(rng.uniform(-35, 35))
    M = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), ang, float(scale))
    M[0, 2] += float(rng.uniform(-shift, shift)) * size
    M[1, 2] += float(rng.uniform(-shift, shift)) * size
    Aw = cv2.warpAffine(A0, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
    Tw = cv2.warpAffine(T0, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=205)
    if rng.random() < 0.5:
        Aw = np.fliplr(Aw); Tw = np.fliplr(Tw)
    if rng.random() < 0.5:
        Aw = np.flipud(Aw); Tw = np.flipud(Tw)
    return Aw.astype(np.float32), Tw.astype(np.float32)


def _sample_white_blotch(lib: Library, split: str, size: int, rng: np.random.Generator,
                         coverage: float, patch_scale: float, fragmentation: float,
                         ink_retention: float, edge_sharpness: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Low-frequency chunky weathering & broad-gouge white-blotch generator:
      - Macro: real FS159/FS138 white_blotch masks + coarse low-freq envelope (8-30 px chunks).
      - Meso: broad weathering gouges (_broad_gouges, 3-9 px wide) + coarse rock-fracture field
              (NO pixel TV-static, NO swirling ink-wash domain warp!).
      - Micro: real internal blotch/chalk texture + chunky connected black stone islands.
    """
    sc = max(1.0, size / 128.0)
    A0, T0, row = lib.white_blotch_pair(split, rng)
    wb_sc = float(np.clip(patch_scale * rng.uniform(0.80, 1.40), 0.35, 1.55))
    A_real, T_real = _warp_pair(A0, T0, size, rng, wb_sc, shift=0.14)
    A_real_union = A_real.copy()
    T_real_union = T_real.copy()
    for _ in range(int(rng.integers(1, 3))):
        A1, T1, _ = lib.white_blotch_pair(split, rng)
        Aw1, Tw1 = _warp_pair(A1, T1, size, rng, float(np.clip(wb_sc * rng.uniform(0.70, 1.25), 0.32, 1.50)), shift=0.20)
        pick = Aw1 > A_real_union
        A_real_union = np.maximum(A_real_union, Aw1)
        T_real_union = np.where(pick, Tw1, T_real_union)

    # Macro envelope: real morphology + coarse low-freq weathering patch
    macro = _procedural_blob_lowfreq(rng, size, float(np.clip(coverage * rng.uniform(0.88, 1.15), 0.10, 0.96)))
    if rng.random() < 0.38:
        ang = float(rng.choice([0.0, 90.0]) + rng.uniform(-12.0, 12.0))
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size) - 0.5
        rad = math.radians(ang)
        proj = xx * math.cos(rad) + yy * math.sin(rad)
        band_c = float(rng.uniform(-0.28, 0.28))
        band_w = float(rng.uniform(0.18, 0.38))
        band = np.exp(-0.5 * ((proj - band_c) / band_w) ** 2).astype(np.float32)
        macro = np.clip(macro * (0.45 + 0.80 * band), 0.0, 1.0)
    env = np.maximum(A_real_union, macro * float(rng.uniform(0.55, 0.92)))

    # Meso: LOW-FREQUENCY ~30px-class weathering chunks + broad stone gouges (低频大刻痕!)
    wf = _weathering_field(rng, size)
    n_gouge = max(2, int(round(rng.uniform(2, 6) * max(0.6, coverage * 1.4))))
    gouges = _broad_gouges(rng, size, count=n_gouge, prob_map=env,
                           width_range=(18.0, 42.0), len_range=(45.0, 120.0), depth_range=(0.65, 1.15))
    # Combine real shape + coarse 30px-class weathering chunks + broad gouges + subtle jagged edge break
    edge_jag = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), max(0.9, 1.3 * sc))
    edge_jag = edge_jag / (edge_jag.std() + 1e-6)
    score = (env * 1.25) + (0.30 + 0.28 * fragmentation) * wf + 0.90 * gouges + 0.16 * edge_jag
    q_target = 1.0 - np.clip(coverage * float(rng.uniform(0.86, 1.12)), 0.08, 0.95)
    thr_a = float(np.quantile(score, q_target))
    sharp_w = 0.045 + 0.06 * (1.0 - edge_sharpness)
    A = _sigmoid((score - thr_a) / sharp_w).astype(np.float32)

    # Sparse chunky angular stone flake scars (~8-18px) along rim — NO round polka dots!
    rim = np.clip(cv2.dilate((env > 0.25).astype(np.uint8), np.ones((11, 11), np.uint8)).astype(np.float32), 0.0, 1.0)
    chips = _discrete_scars(rng, size, count=max(4, int(8 * sc * max(0.3, coverage))),
                            prob_map=rim, len_range=(6.0, 16.0), depth_range=(0.60, 1.0), allow_chips=True, blur_sigma=0.0)
    A = np.clip(np.maximum(A, chips * 0.95), 0.0, 1.0).astype(np.float32)
    A = np.clip(_sigmoid((A - 0.48) / 0.04), 0.0, 1.0).astype(np.float32)

    # REAL + angular jagged black residual stone islands INSIDE white blotch!
    # Uses real FS159/FS138 dark texture structure where available (eliminates smooth cow spots).
    inside = A > 0.45
    if inside.any() and ink_retention > 0.01:
        isl_proc = _island_field(rng, size)
        if (A_real_union > 0.25).any():
            # low pixel intensity in real T_real_union = REAL black stone islands!
            tr = T_real_union.copy()
            tr_in = tr[A_real_union > 0.25]
            tr_z = (float(tr_in.mean()) - tr) / (float(tr_in.std()) + 1e-6)
            isl_field = np.where(A_real_union > 0.25, 0.65 * tr_z + 0.35 * isl_proc, isl_proc)
        else:
            isl_field = isl_proc
        target_ret = float(np.clip(ink_retention * 1.25, 0.22, 0.42))
        q = float(np.quantile(isl_field[inside], 1.0 - target_ret))
        island = _sigmoid((isl_field - q) / 0.045) * (A > 0.25).astype(np.float32)
    else:
        island = np.zeros_like(A)

    # Internal chalk texture: real T where available + real chalk histogram texture (crisp, NO blur!)
    chalk_tex = sample_texture(lib, "chalk", split, size, rng, rng.uniform(174, 198), rng.uniform(22, 34))
    if (A_real_union > 0.30).any():
        tv = T_real_union[A_real_union > 0.30]
        T_r_norm = (T_real_union - float(tv.mean())) / (float(tv.std()) + 1e-6) * float(rng.uniform(28, 46)) + float(rng.uniform(170, 196))
        T_white = np.where(A_real_union > 0.30, T_r_norm, chalk_tex)
    else:
        T_white = chalk_tex
    T_white = np.clip(T_white, 5, 218).astype(np.float32)
    meta = {
        "source": f"real_white_blotch:{row.get('page_id')}:{row.get('id')}",
        "coverage": round(float(coverage), 3), "patch_scale": round(float(patch_scale), 3),
        "fragmentation": round(float(fragmentation), 3), "ink_retention": round(float(ink_retention), 3),
        "edge_sharpness": round(float(edge_sharpness), 3), "broad_gouges": int(n_gouge),
    }
    return A, T_white, island.astype(np.float32), meta


def simulate_damage(G: np.ndarray, D: np.ndarray, B: np.ndarray, d0: float, lib: Library, split: str,
                    size: int, rng: np.random.Generator, damage_group: str, target_bin: str,
                    scenario: str = "F_composite", context_mask: np.ndarray | None = None,
                    layout: dict | None = None) -> dict:
    """Material-loss height damage + re-simulated rubbing contact + white-blotch overlay.

    Physical types: rubbing_artifact, erosion, spalling, crack, granular_decay.
    Appearance types: block / granular / linear / faded (multi-label).
    Severity is sampled by effective lost/unrecognizable stroke visibility ratio.
    """
    G_bin = G > 0.5
    glyph_px = max(1, int(G_bin.sum()))
    # 3-tier capped damage schedule: ~10% (light), ~30% (medium), ~60% (severe, HARD CAP <= 0.62)
    bin_ranges = {"none": (0.0, 0.0), "light": (0.05, 0.16), "medium": (0.22, 0.38),
                  "severe": (0.48, 0.62)}
    lo, hi = bin_ranges.get(target_bin, (0.22, 0.38))
    ctx_only = (context_mask > 0.5) & ~G_bin if context_mask is not None else np.zeros_like(G_bin)
    broad_types = ["rubbing_artifact", "erosion", "spalling", "granular_decay"]
    cov_ranges = {"light": (0.06, 0.19), "medium": (0.22, 0.42), "severe": (0.44, 0.64)}

    if scenario == "intact" or damage_group == "intact":
        types = []
    elif scenario == "A":
        types = ["rubbing_artifact"]
    elif scenario == "B":
        types = ["erosion"]
    elif scenario == "C":
        types = ["spalling"]
    elif scenario == "D_single":
        types = ["crack"]
    elif scenario == "D_comp":
        others = [t for t in DAMAGE_TYPES if t != "crack"]
        types = ["crack", str(rng.choice(others))]
    elif scenario == "E":
        types = [str(rng.choice(["erosion", "rubbing_artifact", "spalling", "granular_decay"]))]
    else:
        k = 2 if rng.random() < 0.72 else 3
        types = list(rng.choice(DAMAGE_TYPES, size=k, replace=False))
        if all(t == "crack" for t in types):
            types[0] = str(rng.choice(broad_types))

    if not types:
        zeros = np.zeros((size, size), dtype=np.float32)
        return {
            "damage_types": ["intact"], "damage_group": "intact", "scenario": "intact",
            "appearance_types": [], "H_damaged": (B - D).astype(np.float32).copy(),
            "B": B.copy(), "surface": B.copy(), "D_eff": D.copy(),
            "A_2d": zeros, "A_3d": zeros.copy(), "overlays": [], "ops": [],
            "effective_loss_ratio": 0.0, "mask_stroke_ratio": 0.0, "r_d": 1.0, "geometric": False,
            "crack_width_px": 0.0, "crack_bg": False, "cross_character": False, "tries": 0,
            "params": {},
        }

    def one_candidate(types_now: list[str], cov_bias: float = 0.0) -> dict:
        sc = max(1.0, size / 128.0)
        H_0 = (B - D).astype(np.float32)
        H_cur = H_0.copy()
        D_eff = D.copy()
        surface = B.copy()
        A_2d = np.zeros((size, size), dtype=np.float32)
        A_3d = np.zeros((size, size), dtype=np.float32)
        occ_total = np.zeros((size, size), dtype=np.float32)
        overlays = []
        ops = []
        params = {}
        crack_width_px = 0.0
        crack_bg = False
        micro_pits_total = 0
        for t in types_now:
            cov_lo, cov_hi = cov_ranges.get(target_bin, (0.22, 0.42))
            # hard cap coverage <= 0.65 so damaged area never exceeds ~60%
            cov = float(np.clip(rng.uniform(cov_lo, cov_hi) + cov_bias, 0.05, 0.65))
            patch_scale = float(rng.uniform(0.55, 1.30))
            frag = float(rng.uniform(0.25, 0.75))
            ink_ret = float(rng.uniform(0.14, 0.30))
            sharp = float(rng.uniform(0.60, 0.94))
            if t == "rubbing_artifact":
                # 2D-only paper-lift / ink-skip: height field H_cur is UNTOUCHED (strictly D0, r_d=1.0).
                A, T, island, meta = _sample_white_blotch(lib, split, size, rng, cov, patch_scale, frag, ink_ret, sharp)
                strength = float(rng.uniform(0.92, 0.99)) if scenario == "A" else float(rng.uniform(0.84, 0.98))
                alpha = np.clip(A * strength * (1.0 - 0.90 * island), 0, 1)
                overlays.append({"type": t, "alpha": alpha, "texture": T, "island": island, "A": A})
                A_2d = np.maximum(A_2d, A)
                occ_total = 1.0 - (1.0 - occ_total) * (1.0 - np.clip(A * strength * (1.0 - 0.72 * island), 0, 1))
                ops.append({"type": t, "shape": meta, "strength": round(strength, 3)})
                params[t] = {"coverage": cov, "depth_ratio": 0.0, "patch_scale": patch_scale,
                             "fragmentation": frag, "ink_retention": ink_ret, "edge_sharpness": sharp}
            elif t == "erosion":
                # Broad, shallow stone abrasion & wide weathering scars: H_1 = min(H_0, B - S).
                if scenario == "B":
                    if target_bin == "medium":
                        dr = float(rng.uniform(0.32, 0.52)); c_drop = float(rng.uniform(0.65, 0.86))
                    elif target_bin == "severe":
                        dr = float(rng.uniform(0.46, 0.68)); c_drop = float(rng.uniform(0.78, 0.94))
                    else:
                        dr = float(rng.uniform(0.58, 0.78)); c_drop = float(rng.uniform(0.86, 0.98))
                else:
                    dr = float(rng.uniform(0.25, 0.76)); c_drop = float(rng.uniform(0.60, 0.92))
                A, T, island, meta = _sample_white_blotch(lib, split, size, rng, cov, patch_scale, frag, ink_ret, sharp)
                rough_relief = 0.82 + 0.34 * np.clip(_weathering_field(rng, size) * 0.35 + 0.5, 0.0, 1.0)
                s_map = (A * (1.0 - 0.88 * island) * dr * d0 * rough_relief).astype(np.float32)
                n_gouge = max(2, int(round(rng.uniform(2, 5) * max(0.6, cov * 1.4))))
                gouges = _broad_gouges(rng, size, n_gouge, prob_map=A, width_range=(18.0, 40.0), len_range=(45.0, 115.0), depth_range=(0.45, 0.95))
                s_map = s_map + gouges * d0 * 0.45 * A
                micro_pits_total += n_gouge
                surf_cand = (B - s_map).astype(np.float32)
                H_cur = np.minimum(H_cur, surf_cand)
                surface = np.minimum(surface, surf_cand)
                D_eff = np.maximum(surface - H_cur, 0.0)
                alpha = np.clip(A * c_drop * (1.0 - 0.86 * island), 0, 1)
                overlays.append({"type": t, "alpha": alpha, "texture": T, "island": island * 0.90, "A": A})
                A_3d = np.maximum(A_3d, A)
                A_2d = np.maximum(A_2d, A)
                occ_total = 1.0 - (1.0 - occ_total) * (1.0 - np.clip(A * max(c_drop, dr * 0.85) * (1.0 - 0.68 * island), 0, 1))
                ops.append({"type": t, "shape": meta, "strength_frac": round(dr, 3), "contrast_drop": round(c_drop, 3), "broad_gouges": n_gouge})
                params[t] = {"coverage": cov, "depth_ratio": dr, "patch_scale": patch_scale,
                             "fragmentation": frag, "ink_retention": ink_ret, "edge_sharpness": sharp}
            elif t == "spalling":
                # Deep chunky limestone flaking & wide stepped cleavage scars (low-freq!).
                A, T, island, meta = _sample_white_blotch(lib, split, size, rng, cov, patch_scale, frag, ink_ret, sharp)
                dr = float(rng.uniform(1.25, 1.95))
                floor_wf = _weathering_field(rng, size)
                # coarse stepped rock cleavage plateaus (NO swirling warp, NO high-freq static!)
                floor_step = np.round(np.clip(floor_wf, -1.5, 1.5) * 1.5) / 1.5
                floor_mod = 0.86 + 0.22 * floor_step
                spall_mask = np.clip(A * (1.0 - 0.90 * island), 0.0, 1.0)
                S = (spall_mask * dr * d0 * floor_mod).astype(np.float32)
                n_gouge = max(2, int(round(rng.uniform(2, 6) * max(0.6, cov * 1.5))))
                gouges = _broad_gouges(rng, size, n_gouge, prob_map=A, width_range=(20.0, 46.0), len_range=(48.0, 125.0), depth_range=(0.65, 1.25))
                S = S + gouges * d0 * 0.55
                micro_pits_total += n_gouge
                surf_cand = (B - S).astype(np.float32)
                H_cur = np.minimum(H_cur, surf_cand)
                surface = np.minimum(surface, surf_cand)
                D_eff = np.maximum(surface - H_cur, 0.0)
                alpha = np.clip(A * rng.uniform(0.90, 0.99) * (1.0 - 0.90 * island), 0, 1)
                overlays.append({"type": t, "alpha": alpha, "texture": T, "island": island, "A": A})
                A_3d = np.maximum(A_3d, A)
                A_2d = np.maximum(A_2d, A)
                occ_total = 1.0 - (1.0 - occ_total) * (1.0 - np.clip(A * 0.96 * (1.0 - 0.72 * island), 0, 1))
                ops.append({"type": t, "shape": meta, "depth_frac": round(dr, 3), "broad_gouges": n_gouge})
                params[t] = {"coverage": cov, "depth_ratio": dr, "patch_scale": patch_scale,
                             "fragmentation": frag, "ink_retention": ink_ret, "edge_sharpness": sharp}
            elif t == "crack":
                center = (float(layout["cx"]), float(layout["cy"])) if layout else (size / 2.0, size / 2.0)
                A, width = _crack_mask(size, rng, center=center)
                crack_width_px = max(crack_width_px, width)
                dr = float(rng.uniform(0.70, 1.35))
                loss = (A * dr * d0).astype(np.float32)
                H_cur = H_cur - loss
                surface = np.minimum(surface, B - loss * 0.85)
                D_eff = np.maximum(surface - H_cur, 0.0)
                T = sample_texture(lib, "chalk", split, size, rng, rng.uniform(175, 210), rng.uniform(16, 28))
                alpha = np.clip(A * rng.uniform(0.90, 0.99), 0, 1)
                overlays.append({"type": t, "alpha": alpha, "texture": T, "island": None, "A": A})
                A_3d = np.maximum(A_3d, A)
                A_2d = np.maximum(A_2d, A)
                occ_total = 1.0 - (1.0 - occ_total) * (1.0 - np.clip(A * 0.95, 0, 1))
                if (~G_bin).any() and A[~G_bin].sum() > 0.004 * size * size:
                    crack_bg = True
                ops.append({"type": t, "depth_frac": round(dr, 3), "width_px": round(width, 2)})
                params[t] = {"coverage": cov, "depth_ratio": dr, "patch_scale": patch_scale,
                             "fragmentation": frag, "ink_retention": 0.0, "edge_sharpness": sharp}
            elif t == "granular_decay":
                # Coarse chunked rock-weathering spalls + broad gouges + sparse flake chips
                # (NOT high-frequency TV static and NOT swirling ink!)
                lo_c, hi_c = cov_ranges.get(target_bin, (0.22, 0.42))
                cov_g = float(np.clip(rng.uniform(lo_c, hi_c) + cov_bias, 0.05, 0.65))
                A_env = _procedural_blob_lowfreq(rng, size, cov_g)
                wf = _weathering_field(rng, size)
                n_gouge = max(2, int(round(rng.uniform(3, 6) * max(0.6, cov_g * 1.5))))
                gouges = _broad_gouges(rng, size, n_gouge, prob_map=A_env, width_range=(16.0, 36.0), len_range=(40.0, 105.0), depth_range=(0.55, 1.10))
                score = A_env * 1.20 + (0.34 + 0.28 * frag) * wf + 0.95 * gouges + 0.16 * (cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), max(0.9, 1.3 * sc)))
                thr_g = float(np.quantile(score, 1.0 - np.clip(cov_g * 0.95, 0.08, 0.94)))
                A = _sigmoid((score - thr_g) / 0.05).astype(np.float32)
                n_chips = max(6, int(12 * sc * max(0.4, cov_g)))
                chips = _discrete_scars(rng, size, n_chips, prob_map=A_env, len_range=(6.0, 15.0), depth_range=(0.55, 1.0), allow_chips=True, blur_sigma=0.0)
                A = np.clip(np.maximum(A, chips * (A_env > 0.18).astype(np.float32)), 0, 1).astype(np.float32)
                A = np.clip(_sigmoid((A - 0.48) / 0.065), 0, 1).astype(np.float32)
                micro_pits_total += n_gouge + n_chips
                dr = float(rng.uniform(0.38, 0.90))
                loss = (A * dr * d0 * (0.72 + 0.45 * np.maximum(gouges, chips))).astype(np.float32)
                surf_cand = (B - loss).astype(np.float32)
                H_cur = np.minimum(H_cur, surf_cand)
                surface = np.minimum(surface, surf_cand)
                D_eff = np.maximum(surface - H_cur, 0.0)
                T = sample_texture(lib, "chalk", split, size, rng, rng.uniform(170, 196), rng.uniform(20, 30))
                inside = A > 0.45
                if inside.any() and ink_ret > 0.01:
                    isl_wf = _island_field(rng, size)
                    q = float(np.quantile(isl_wf[inside], 1.0 - np.clip(ink_ret * 1.15, 0.14, 0.45)))
                    island = _sigmoid((isl_wf - q) / 0.06) * (A > 0.25).astype(np.float32)
                else:
                    island = np.zeros_like(A)
                alpha = np.clip(A * rng.uniform(0.82, 0.98) * (1.0 - 0.88 * island), 0, 1)
                overlays.append({"type": t, "alpha": alpha, "texture": T, "island": island * 0.90, "A": A})
                A_3d = np.maximum(A_3d, A)
                A_2d = np.maximum(A_2d, A)
                occ_total = 1.0 - (1.0 - occ_total) * (1.0 - np.clip(A * 0.90 * (1.0 - 0.68 * island), 0, 1))
                ops.append({"type": t, "depth_frac": round(dr, 3), "broad_gouges": n_gouge, "chips": n_chips})
                params[t] = {"coverage": cov, "depth_ratio": dr, "patch_scale": patch_scale,
                             "fragmentation": frag, "ink_retention": ink_ret, "edge_sharpness": sharp}
            else:
                raise ValueError(t)
        H_damaged = H_cur.astype(np.float32)
        geom_vis = np.where(D > 1e-4, np.clip(D_eff / np.maximum(D, 1e-4), 0.0, 1.0), 1.0)
        total_vis = geom_vis * (1.0 - np.clip(occ_total, 0, 1))
        lost = G_bin & (total_vis < 0.45)
        eff_loss = float(lost.sum() / glyph_px) if G_bin.any() else 0.0
        mask_stroke = float(((A_2d > 0.35) & G_bin).sum() / glyph_px) if G_bin.any() else 0.0
        geometric = any(x in ("erosion", "spalling", "crack", "granular_decay") for x in types_now)
        mask3_target = (A_3d > 0.3) & G_bin
        if geometric and mask3_target.any():
            r_d = float(np.clip(D_eff[mask3_target].sum() / max(1e-6, D[mask3_target].sum()), 0.0, 1.0))
        else:
            r_d = 1.0
        cross = bool((A_2d[ctx_only] > 0.35).sum() > max(3, 0.01 * size * size)) if ctx_only.any() else False
        return {
            "H_damaged": H_damaged, "B": B.copy(), "surface": surface, "D_eff": D_eff,
            "A_2d": A_2d, "A_3d": A_3d, "overlays": overlays, "ops": ops, "params": params,
            "effective_loss_ratio": eff_loss, "mask_stroke_ratio": mask_stroke, "r_d": r_d,
            "geometric": geometric, "crack_width_px": crack_width_px, "crack_bg": crack_bg,
            "cross_character": cross, "micro_pits_total": micro_pits_total,
        }

    best = None
    best_dist = 1e9
    cov_bias = 0.0
    max_attempts = 18
    for attempt in range(max_attempts):
        cand = one_candidate(types, cov_bias=cov_bias)
        eff = cand["effective_loss_ratio"]
        ok = (lo - 0.015) <= eff <= (hi + 0.015)
        penalty = 0.0
        if scenario == "B" and not (0.12 <= cand["r_d"] <= 0.72):
            ok = False; penalty += 0.25
        if scenario == "C" and cand["r_d"] > 0.22:
            ok = False; penalty += 0.25
        if scenario in ("D_single", "D_comp") and not cand["crack_bg"]:
            ok = False; penalty += 0.10
        if scenario == "A" and cand["geometric"]:
            ok = False; penalty += 0.5
        if ok:
            cand.update({"damage_types": types, "damage_group": damage_group, "scenario": scenario,
                         "tries": attempt + 1})
            return cand
        # adaptive coverage steering capped so coverage never blows past ~60%
        if eff < lo:
            cov_bias = min(0.22, cov_bias + 0.07)
        elif eff > hi:
            cov_bias = max(-0.35, cov_bias - 0.10)
        dist = abs(eff - min(max(eff, lo), hi)) + penalty
        if dist < best_dist:
            best_dist = dist; best = cand
    best.update({"damage_types": types, "damage_group": damage_group, "scenario": scenario, "tries": max_attempts})
    return best


# ---------------------------------------------------------------------------
# 2D rendering + labels
# ---------------------------------------------------------------------------
def _contact_from_height(H: np.ndarray, d0: float, B_ref: np.ndarray | None = None) -> np.ndarray:
    """Physical damp-paper contact / ink-pad transfer map (0 = recessed/white, 1 = raised/black).

    Combines:
      1) Global recession relative to pristine stone plane (keeps broad spalled basins white).
      2) Local gap below a mildly stiff paper upper-envelope (highlights narrow grooves,
         cracks, micro-pits, and leaves jagged residual stone peaks darkly inked!).
    """
    H = H.astype(np.float32)
    base = np.zeros_like(H) if B_ref is None else cv2.GaussianBlur(B_ref.astype(np.float32), (0, 0), sigmaX=12.0)
    recess = base - H
    # stiff damp-paper envelope via gentle morphological dilation + smoothing
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    env = cv2.GaussianBlur(cv2.dilate(H, k), (0, 0), sigmaX=1.8)
    local_gap = np.maximum(0.0, env - H)
    eff_gap = np.maximum(recess, local_gap * 0.92)
    thresh = 0.24 * d0
    soft = max(0.045, 0.075 * d0)
    return _sigmoid((thresh - eff_gap) / soft).astype(np.float32)


def render_pair(G: np.ndarray, D: np.ndarray, B_tex: np.ndarray, W_tex: np.ndarray,
                dmg: dict, d0: float, page_tone: dict,
                G_all: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Render clean vs damaged rubbing via physical damp-paper contact / ink-transfer model.

    Clean rubbing uses the crisp carved height field H_clean = B_micro - D (so subtle natural
    stone micro-pits/chisel-lips match across clean & damaged). Damaged rubbing re-runs paper
    contact on H_damaged, then layers crisp high-contrast white-blotch texture and black
    residual islands with zero muddy grey fog.
    """
    size = G.shape[0]
    grain = _norm_field(np.random.default_rng(page_tone.get("grain_seed", 0)), size, 0.7) * page_tone.get("grain", 3.2)
    B = dmg["B"]
    B_smooth = cv2.GaussianBlur(B.astype(np.float32), (0, 0), sigmaX=14.0)
    H_clean = (B - D).astype(np.float32)
    c_clean = _contact_from_height(H_clean, d0, B_ref=B_smooth)
    # blend slightly with crisp glyph mask edge so clean TTF strokes stay razor-sharp & faithful
    G_clean = G_all if G_all is not None else G
    white_clean = np.clip(np.maximum(1.0 - c_clean, G_clean * 0.92), 0.0, 1.0)
    # sharpen rubbing shoulder contrast
    I_clean = (1.0 - white_clean) * B_tex + white_clean * W_tex + grain
    I_clean = np.clip(I_clean, 0, 255).astype(np.float32)
    if dmg["damage_group"] == "intact":
        gamma = page_tone.get("gamma", 1.0)
        bias = page_tone.get("bias", 0.0)
        out = np.clip(255.0 * (np.clip(I_clean, 0, 255) / 255.0) ** gamma + bias, 0, 255).astype(np.uint8)
        return out, out.copy()

    H_dam = dmg["H_damaged"]
    c_dam = _contact_from_height(H_dam, d0, B_ref=B_smooth)
    white_dam = np.clip(np.maximum(1.0 - c_dam, white_clean * 0.92 * c_dam), 0.0, 1.0)
    # Keep high residual stone peaks inside geometric damage inked black!
    # For pure 2D rubbing_artifact, H_dam == H_clean so c_dam == c_clean and we only apply overlays.
    I_dam = (1.0 - white_dam) * B_tex + white_dam * W_tex + grain
    for ov in dmg.get("overlays", []):
        a = np.clip(ov.get("alpha", 0.0), 0.0, 1.0).astype(np.float32)
        T = ov["texture"]
        I_dam = I_dam * (1.0 - a) + T * a
        island = ov.get("island")
        if island is not None:
            A = ov.get("A", np.ones_like(a))
            isl = np.clip(island * A * 0.99, 0.0, 1.0)
            dark_ink = np.clip(B_tex * 0.40, 0, 255)
            I_dam = I_dam * (1.0 - isl) + dark_ink * isl

    # Mild S-contrast calibration to match real rubbing bimodality (deep blacks + crisp whites)
    gamma = page_tone.get("gamma", 1.0)
    bias = page_tone.get("bias", 0.0)
    I_clean = np.clip(255.0 * (np.clip(I_clean, 0, 255) / 255.0) ** gamma + bias, 0, 255)
    I_dam = np.clip(255.0 * (np.clip(I_dam, 0, 255) / 255.0) ** gamma + bias, 0, 255)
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


def _location_labels(G: np.ndarray, dist: np.ndarray, A_2d: np.ndarray,
                     cross_character: bool = False) -> dict:
    G_bin = G > 0.5
    A_bin = A_2d > 0.35
    if not A_bin.any():
        return {"region": "none", "stroke_core_affected": False, "stroke_boundary_affected": False,
                "stroke_junction_affected": False, "background_affected": False,
                "cross_character": False}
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
        "cross_character": bool(cross_character),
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
                    tex: dict | None = None, scenario: str = "F_composite") -> dict:
    """Generate a full synthetic page -> apply damage on the full page -> random crop patch.

    Full page size = 2*crop size. Target glyph at page center; crop offset puts target center
    in 25%-75% of crop; surrounding page has a full grid of neighbor glyphs (crop edges show
    partial neighbor strokes). Standard upright TTF glyphs only (no distortion); uniform scale
    40%-90% of crop size; font/position/spacing randomized."""
    rng = np.random.default_rng(seed)
    P = 2 * size
    if tex is None or tex["B"].shape[0] < P:
        trng = np.random.default_rng(page["texture_seed"])
        tex = build_page_textures(lib, split, trng, size=max(512, P), texture_mode=page.get("texture_mode", "real"))
    # crop a page-texture window of size P from 512 texture
    max_off = max(1, tex["B"].shape[0] - P + 1)
    ox = int(rng.integers(0, max_off)) if tex["B"].shape[0] > P else 0
    oy = int(rng.integers(0, max_off)) if tex["B"].shape[0] > P else 0
    B_tex = tex["B"][oy:oy + P, ox:ox + P].copy()
    W_tex = tex["W"][oy:oy + P, ox:ox + P].copy()
    if B_tex.shape != (P, P):
        B_tex = cv2.resize(tex["B"], (P, P), interpolation=cv2.INTER_AREA)
        W_tex = cv2.resize(tex["W"], (P, P), interpolation=cv2.INTER_AREA)
    B_tex = np.clip(B_tex + page.get("b_tone", 0.0), 0, 255).astype(np.float32)
    W_tex = np.clip(W_tex + page.get("w_tone", 0.0), 0, 255).astype(np.float32)
    # large non-uniform background pollution on full page
    bg_field = (0.65 * _norm_field(rng, P, max(4.0, P / 3.6))
                + 0.35 * _norm_field(rng, P, max(2.0, P / 7.5)))
    bg_mod = 0.82 + 0.28 * _sigmoid(bg_field * 1.1)
    B_tex = np.clip(B_tex * bg_mod + 5.0 * np.maximum(bg_field, 0.0), 0, 255).astype(np.float32)

    font = page["font"]
    fchars = page.get("charset") or [char, ref_char]
    # target uniform scale: max dimension = 40%-90% of crop size
    s_frac = float(rng.uniform(0.40, 0.90))
    target_box = s_frac * size
    tcx = tcy = P / 2.0
    G_target, glyph_meta = render_glyph(font, char, P, rng, layout={"w": target_box, "h": target_box, "cx": tcx, "cy": tcy})
    all_glyph = G_target.copy()
    # neighbor grid across the full page
    px = target_box * float(rng.uniform(1.12, 1.28))
    py = target_box * float(rng.uniform(1.12, 1.28))
    max_i = int(P / px) + 2
    max_j = int(P / py) + 2
    neighbors = []
    for i in range(-max_i, max_i + 1):
        for j in range(-max_j, max_j + 1):
            if i == 0 and j == 0:
                continue
            ncx = tcx + i * px + float(rng.uniform(-0.06, 0.06)) * px
            ncy = tcy + j * py + float(rng.uniform(-0.06, 0.06)) * py
            if ncx < -0.3 * target_box or ncx > P + 0.3 * target_box or ncy < -0.3 * target_box or ncy > P + 0.3 * target_box:
                continue
            ns = target_box * float(rng.uniform(0.88, 1.08))
            nch = char
            for _ in range(8):
                cand = fchars[int(rng.integers(0, len(fchars)))]
                if cand != char:
                    nch = cand
                    break
            nG, _ = render_glyph(font, nch, P, rng, layout={"w": ns, "h": ns, "cx": ncx, "cy": ncy})
            if float(nG.max()) < 0.1:
                continue
            all_glyph = np.maximum(all_glyph, nG)
            neighbors.append({"char": nch, "bbox": [ncx - ns / 2.0, ncy - ns / 2.0, ncx + ns / 2.0, ncy + ns / 2.0]})
    all_glyph = np.clip(all_glyph, 0, 1).astype(np.float32)
    # clean height field on full page (target + neighbors)
    h = build_clean_height(all_glyph, P, rng, style=page.get("height_style", {}))
    H_clean, D, B, d0 = h["H_clean"], h["D"], h["B"], h["d0"]
    # damage on full page
    dmg = simulate_damage(G_target, D, B, d0, lib, split, P, rng, damage_group, target_bin,
                          scenario=scenario, context_mask=all_glyph,
                          layout={"cx": tcx, "cy": tcy, "w": target_box, "h": target_box})
    page_tone = {"gamma": page.get("gamma", 1.0), "bias": page.get("bias", 0.0),
                 "grain": page.get("grain", 3.2), "grain_seed": page.get("grain_seed", 0)}
    clean_page, damaged_page = render_pair(G_target, D, B_tex, W_tex, dmg, d0, page_tone, G_all=all_glyph)
    # crop window: target center in 25%-75%, mostly inside crop
    tf = target_box / size
    lo_frac = max(0.25, tf / 2.0 - 0.04)
    hi_frac = min(0.75, 1.0 - tf / 2.0 + 0.04)
    if lo_frac > hi_frac:
        lo_frac = hi_frac = 0.5
    cx_frac = float(rng.uniform(lo_frac, hi_frac))
    cy_frac = float(rng.uniform(lo_frac, hi_frac))
    cx0 = int(round(tcx - cx_frac * size))
    cy0 = int(round(tcy - cy_frac * size))
    cx0 = max(0, min(P - size, cx0))
    cy0 = max(0, min(P - size, cy0))

    def crop_arr(a):
        return a[cy0:cy0 + size, cx0:cx0 + size]

    clean_u8 = crop_arr(clean_page)
    damaged_u8 = crop_arr(damaged_page)
    G_crop = crop_arr(G_target)
    A_2d = crop_arr(dmg["A_2d"])
    A_3d = crop_arr(dmg["A_3d"])
    H_clean_crop = crop_arr(H_clean).astype(np.float32)
    H_dam_crop = crop_arr(dmg["H_damaged"]).astype(np.float32)
    # actual target bbox in crop
    ys, xs = np.where(G_target > 0.5)
    if len(xs):
        actual_bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    else:
        actual_bbox = [int(tcx - target_box / 2), int(tcy - target_box / 2), int(tcx + target_box / 2), int(tcy + target_box / 2)]
    tbox_crop = [actual_bbox[0] - cx0, actual_bbox[1] - cy0, actual_bbox[2] - cx0, actual_bbox[3] - cy0]
    center_frac = [round(((actual_bbox[0] + actual_bbox[2]) / 2.0 - cx0) / size, 4),
                   round(((actual_bbox[1] + actual_bbox[3]) / 2.0 - cy0) / size, 4)]
    size_frac = [round((actual_bbox[2] - actual_bbox[0]) / size, 4),
                 round((actual_bbox[3] - actual_bbox[1]) / size, 4)]
    neighbor_visible = []
    for nb in neighbors:
        bx0, by0, bx1, by1 = nb["bbox"]
        if bx1 > cx0 and bx0 < cx0 + size and by1 > cy0 and by0 < cy0 + size:
            neighbor_visible.append({"char": nb["char"],
                                     "bbox_crop": [round(bx0 - cx0, 1), round(by0 - cy0, 1),
                                                   round(bx1 - cx0, 1), round(by1 - cy0, 1)]})
    # reference clean char, same font / textures, complete, no neighbors/damage
    rng_ref = np.random.default_rng(page["ref_seed"])
    G_ref, _ = render_glyph(font, ref_char, size, rng_ref, layout=None)
    H_ref = build_clean_height(G_ref, size, np.random.default_rng(page["ref_seed"] + 1), style=page.get("height_style", {}))
    ref_vis = np.clip(H_ref["D"] / max(H_ref["d0"], 1e-6), 0, 1)
    B_ref = B_tex[cy0:cy0 + size, cx0:cx0 + size]
    W_ref = W_tex[cy0:cy0 + size, cx0:cx0 + size]
    ref_grain = _norm_field(np.random.default_rng(page["ref_seed"] + 2), size, 0.8) * page.get("grain", 4.0)
    ref_raw = np.clip((1 - ref_vis) * B_ref + ref_vis * W_ref + ref_grain, 0, 255)
    ref_img = np.clip(255.0 * (ref_raw / 255.0) ** page.get("gamma", 1.0) + page.get("bias", 0.0), 0, 255).astype(np.uint8)
    # labels on full target glyph (page coords, before crop) for integrity
    G_bin = G_target > 0.5
    damage_types = dmg["damage_types"]
    appearance_true = sorted({a for t in damage_types for a in APPEARANCE_MAP.get(t, [])})
    geometric = bool(dmg.get("geometric", False))
    eff_loss = float(dmg.get("effective_loss_ratio", 0.0))
    mask_stroke = float(dmg.get("mask_stroke_ratio", 0.0))
    groove_loss = 1.0 - float(dmg["D_eff"][G_bin].sum() / max(1e-6, D[G_bin].sum())) if G_bin.any() else 0.0
    groove_loss = float(np.clip(groove_loss, 0, 1))
    r_d = float(dmg.get("r_d", 1.0))
    depth_level = depth_level_from_ratio(r_d, geometric)
    legibility = "light" if damage_group == "intact" else legibility_label(eff_loss, groove_loss)
    dist_target = cv2.distanceTransform((G_target > 0.5).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    loc = _location_labels(G_target, dist_target, dmg["A_2d"], dmg.get("cross_character", False))
    normal, raking = _normals_and_raking(H_dam_crop, k=float(page.get("normal_k", 14.0)))
    preserve = np.clip(1.0 - A_2d, 0, 1)
    depth_valid = np.full((size, size), 255, dtype=np.uint8)
    # ---------------- condition noise / dropout for training ----------------
    # damage mask condition: small shift/dilation/noise, 8% drop
    A_cond = A_2d.copy()
    if rng.random() < 0.08:
        A_cond = np.zeros_like(A_cond)
    else:
        dx, dy = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        A_cond = cv2.warpAffine(A_cond, M, (size, size), borderValue=0)
        if rng.random() < 0.5:
            A_cond = cv2.dilate(A_cond, np.ones((3, 3), np.uint8))
        else:
            A_cond = cv2.erode(A_cond, np.ones((3, 3), np.uint8))
        A_cond = np.clip(A_cond + rng.normal(0, 0.04, A_cond.shape).astype(np.float32), 0, 1)
    appearance_cond = list(appearance_true)
    app_noise = "none"
    if rng.random() < 0.10:
        appearance_cond = []
        app_noise = "dropped"
    elif rng.random() < 0.10 and appearance_true:
        others = [a for a in APPEARANCE_TYPES if a not in appearance_true]
        if others:
            appearance_cond = [str(rng.choice(others))]
            app_noise = "label_noise"
    legibility_cond = legibility
    if rng.random() < 0.10:
        legibility_cond = "unknown"
    tbox_cond = list(tbox_crop)
    if rng.random() < 0.25:
        tbox_cond = [v + int(rng.integers(-2, 3)) for v in tbox_cond]
    scenario_label = {
        "intact": "intact", "A": "A_2d_severe_3d_intact", "B": "B_2d_severe_3d_shallow",
        "C": "C_2d_3d_lost", "D_single": "D_3d_nonglyph_crack", "D_comp": "D_3d_nonglyph_crack",
        "E": "E_other_single", "F": "F_composite",
    }.get(scenario, "F_composite")
    meta = {
        "sample_id": sample_id,
        "character": char,
        "reference_character": ref_char,
        "font": font,
        "resolution": size,
        "split": split,
        "page_id": page["page_id"],
        "provenance": "synthetic",
        "condition_scenario": scenario_label,
        "physical_damage_types": damage_types,
        "appearance_types": appearance_true,
        "appearance_types_cond": appearance_cond,
        "damage_types": damage_types,
        "damage_group": damage_group,
        "damage_bin": target_bin,
        "generator_params": dmg.get("params", {}),
        "layout": {
            "target_center_frac": center_frac,
            "target_size_frac": size_frac,
            "target_bbox_xyxy": tbox_crop,
            "target_bbox_xyxy_cond": tbox_cond,
            "target_scale_frac": round(s_frac, 4),
            "crop_box_in_page": [cx0, cy0, cx0 + size, cy0 + size],
            "page_size": P,
            "neighbor_count": len(neighbor_visible),
            "neighbors_visible": neighbor_visible,
            "context": "context.png",
        },
        "location": loc,
        "severity": {
            "affected_stroke_ratio": round(eff_loss, 5),
            "effective_stroke_loss_ratio": round(eff_loss, 5),
            "damage_mask_stroke_ratio": round(mask_stroke, 5),
            "groove_loss_ratio": round(groove_loss, 5),
            "legibility": legibility,
            "legibility_cond": legibility_cond,
        },
        "geometry": {
            "available": True,
            "unit": "normalized",
            "reference_depth": 1.0,
            "residual_depth": round(r_d, 5),
            "residual_depth_ratio": round(r_d, 5),
            "depth_level": depth_level,
            "raw_d0": round(float(d0), 4),
            "geometric": geometric,
            "surface_loss_mean": round(float(np.mean(np.maximum(0.0, B - dmg["surface"])[dmg["A_3d"] > 0.3])) if (dmg["A_3d"] > 0.3).any() else 0.0, 5),
            "crack_width_px": round(float(dmg.get("crack_width_px", 0.0)), 2),
            "roughness_delta": round(float(np.mean(np.abs(dmg["H_damaged"] - H_clean))), 5),
            "micro_pits_total": int(dmg.get("micro_pits_total", 0)),
        },
        "deformation": glyph_meta,
        "damage_ops": dmg["ops"],
        "damage_sources": [op.get("shape") for op in dmg["ops"] if op.get("shape")],
        "condition_noise": {"mask": "drop" if A_2d.sum() > 0 and A_cond.sum() == 0 else "shift/morph/noise",
                            "appearance": app_noise, "legibility": legibility_cond != legibility,
                            "bbox_shifted": tbox_cond != tbox_crop},
        "texture_source": {"mode": page.get("texture_mode", "real"), "split": split},
        "seed": int(seed),
        "files": {
            "clean": "clean.png", "damaged": "damaged.png", "context": "context.png",
            "glyph_mask": "glyph_mask.png",
            "damage_mask_2d": "damage_mask_2d.png", "damage_mask_3d": "damage_mask_3d.png",
            "damage_mask_2d_cond": "damage_mask_2d_cond.png",
            "preserve_mask": "preserve_mask.png", "height_clean": "height_clean.npy",
            "height_damaged": "height_damaged.npy", "depth_valid_mask": "depth_valid_mask.png",
            "normal": "normal.png", "raking_light_dir": "raking_light/", "reference": "reference.png",
        },
    }
    files = {
        "clean.png": Image.fromarray(clean_u8, mode="L"),
        "damaged.png": Image.fromarray(damaged_u8, mode="L"),
        "context.png": Image.fromarray(damaged_u8, mode="L"),  # damaged local context (no clean leak)
        "glyph_mask.png": Image.fromarray(np.clip(G_crop * 255, 0, 255).astype(np.uint8), mode="L"),
        "damage_mask_2d.png": Image.fromarray(np.clip(A_2d * 255, 0, 255).astype(np.uint8), mode="L"),
        "damage_mask_3d.png": Image.fromarray(np.clip(A_3d * 255, 0, 255).astype(np.uint8), mode="L"),
        "damage_mask_2d_cond.png": Image.fromarray(np.clip(A_cond * 255, 0, 255).astype(np.uint8), mode="L"),
        "preserve_mask.png": Image.fromarray(np.clip(preserve * 255, 0, 255).astype(np.uint8), mode="L"),
        "depth_valid_mask.png": Image.fromarray(depth_valid, mode="L"),
        "normal.png": Image.fromarray(normal, mode="RGB"),
        "reference.png": Image.fromarray(ref_img, mode="L"),
    }
    return {"files": files, "raking": raking, "H_clean": H_clean_crop, "H_damaged": H_dam_crop,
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
