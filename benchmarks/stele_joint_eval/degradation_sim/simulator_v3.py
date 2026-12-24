"""V3 Fracture-Floor Stele Damage Simulator (CPU-only, 2.5D height field).

Integrates the separated fracture-floor physics from `stele_visual_v3` into the
project's dataset schema while addressing the open issues noted in its README:
  1) Separates macroscopic bulk stone loss (`bulk`) from exposed fracture-floor
     micro-terrain (`rough * m * pits`): S = bulk + rough * m * pits,
     H_1 = min(H_0, B - S). Strictly removes material only; zero glyph warp.
  2) Multi-scale morphological-closing paper support (`support(h, r)`) creates
     authentic dark residual ink islands inside pale spalled regions.
  3) Multi-family fracture floor textures (`mixed_soft`, `spectral`, `islands`,
     `mixed`) reduce the overly-regular Voronoi cell mesh of pure `mixed`.
  4) Weakened, gently tilted background anisotropy eliminates strong horizontal
     stripes on dark intact stone.
  5) Scales all spatial radii proportionally with `size / 128` so 128x128 and
     256x256 share identical physical fracture scale.
  6) Preserves pure-2D `rubbing_artifact` (`depth=rough=0`, intact 3D geometry
     with real ink-failure blotches) and optional brittle 1-2px cracks.
  7) Supports BOTH `round4_raw` presets (partial/heavy/extreme verbatim) and
     project-standard 3-tier capped severity (none / light~10% / medium~30% /
     severe~60%, strictly <= ~65%).
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from scipy.special import expit

cv2.setNumThreads(1)

EPS = 1e-7

FONTS = {
    "simkai": "/root/models/fonts/simkai.ttf",
    "STKAITI": "/root/models/fonts/STKAITI.TTF",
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
    "train": ["simkai"],
    "val": ["simkai"],
    "test": ["simkai"],
}

REAL_PAGES = {
    "FS159": "/root/Test/UniHIR/examples/FS_12_159_2.jpg",
    "FS138": "/root/Test/UniHIR/examples/FS_12_138_2.jpg",
}

# Verbatim recipes from stele_visual_v3/round4/recipes.json
ROUND4_RECIPES = {
    "partial": dict(cov=0.52, depth=0.38, rough=0.75, texture="mixed", ink=0.58,
                    pressure=0.11, grain=1.15, mode="soft", tone="pale_rubbing",
                    edge=1.05, depth_var=0.8),
    "heavy": dict(cov=0.77, depth=0.64, rough=0.95, texture="mixed", ink=0.65,
                  pressure=0.105, grain=1.10, mode="soft", tone="pale_rubbing",
                  edge=0.85, depth_var=0.9),
    "extreme": dict(cov=0.91, depth=1.10, rough=1.00, texture="mixed", ink=0.67,
                    pressure=0.09, grain=1.05, mode="soft", tone="pale_rubbing",
                    edge=0.75, depth_var=0.7),
}

# Fonts with verified full traditional CJK coverage (bold Kai-shu preferred)
TRAD_SAFE_FONTS = ("simkai", "STKAITI", "KaiXinSongA", "TH-Tshyn-P0", "NotoSerifTC")


@lru_cache(maxsize=4096)
def font_has_glyph(font_path: str, ch: str) -> bool:
    """Return True if `font_path` has a real non-tofu glyph for `ch`."""
    try:
        from fontTools.ttLib import TTFont
        cmap = _load_font_cmap(font_path)
        return ord(ch) in cmap
    except Exception:
        # Fallback: compare rasterized bitmap against U+FFFD replacement tofu
        try:
            f = ImageFont.truetype(font_path, 32)
            m = np.asarray(f.getmask(ch), dtype=np.uint8)
            return m.size > 0 and int(m.max()) > 0
        except Exception:
            return False


@lru_cache(maxsize=32)
def _load_font_cmap(font_path: str) -> frozenset[int]:
    from fontTools.ttLib import TTFont
    tt = TTFont(font_path, fontNumber=0)
    cmap = tt.getBestCmap() or {}
    tt.close()
    return frozenset(cmap.keys())


def resolve_font_for_char(font_name: str, ch: str) -> tuple[str, str]:
    """Return (resolved_font_name, resolved_font_path), falling back if tofu."""
    fp = FONTS[font_name]
    if font_has_glyph(fp, ch):
        return font_name, fp
    for fb in TRAD_SAFE_FONTS:
        if fb in FONTS and Path(FONTS[fb]).exists() and font_has_glyph(FONTS[fb], ch):
            return fb, FONTS[fb]
    return font_name, fp

APPEARANCE_TYPES = ["block", "granular", "linear", "faded"]
APPEARANCE_MAP = {
    "rubbing_artifact": ["block"],
    "spalling": ["block"],
    "erosion": ["faded"],
    "granular_decay": ["granular"],
    "crack": ["linear"],
    "intact": [],
}

# 3-tier target visible stroke loss bands (lighter overall, strictly capped <= 0.60)
TIER_BANDS = {
    "none": (0.0, 0.0),
    "light": (0.04, 0.15),
    "medium": (0.18, 0.32),
    "severe": (0.40, 0.58),
}


# ---------------------------------------------------------------------------
# Low-level fields & optics
# ---------------------------------------------------------------------------
def _norm(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float32)
    return (a - a.mean()) / (a.std() + EPS)


def _clip01(a: np.ndarray) -> np.ndarray:
    return np.clip(a, 0.0, 1.0).astype(np.float32)


def _blur(a: np.ndarray, s: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), float(s)) if s > 0 else a.copy()


def _softstep(a: np.ndarray) -> np.ndarray:
    a = np.clip(a, 0.0, 1.0)
    return (a * a * (3.0 - 2.0 * a)).astype(np.float32)


def _field(rng: np.random.Generator, n_canvas: int, scale: float) -> np.ndarray:
    n = max(3, round(n_canvas / max(0.5, 2.0 * scale)))
    return _norm(cv2.resize(rng.normal(size=(n, n)).astype(np.float32),
                            (n_canvas, n_canvas), interpolation=cv2.INTER_CUBIC))


def _signed_dist(a: np.ndarray) -> np.ndarray:
    u = np.asarray(a, dtype=np.uint8)
    return (cv2.distanceTransform(u, cv2.DIST_L2, 5)
            - cv2.distanceTransform(1 - u, cv2.DIST_L2, 5)).astype(np.float32)


@lru_cache(maxsize=64)
def _ellipse_kernel(r: int) -> np.ndarray:
    rr = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))


def _support(h: np.ndarray, r: float) -> np.ndarray:
    return cv2.morphologyEx(h, cv2.MORPH_CLOSE, _ellipse_kernel(max(1, round(r))))


def _smooth_mask(f: np.ndarray, cov: float, xy: tuple[int, int], size: int,
                 edge: float = 0.24) -> np.ndarray:
    if cov <= 0.0:
        return np.zeros_like(f, dtype=np.float32)
    if cov >= 1.0:
        return np.ones_like(f, dtype=np.float32)
    x0, y0 = xy
    roi = f[y0:y0 + size, x0:x0 + size]
    q = float(np.quantile(roi, 1.0 - cov))
    return _softstep((f - q) / max(1e-3, edge) + 0.5)


def _rotated_anis(rng: np.random.Generator, n_canvas: int, px_scale: float,
                  sx: float | None = None, sy: float | None = None,
                  angle_deg: float | None = None) -> np.ndarray:
    """Gentle anisotropic stone-grain noise (randomized angle eliminates fixed horizontal bands)."""
    raw = rng.normal(size=(n_canvas, n_canvas)).astype(np.float32)
    if sx is None:
        sx = float(rng.uniform(1.5, 3.3)) * px_scale
    if sy is None:
        sy = float(rng.uniform(0.55, 1.15)) * px_scale
    if angle_deg is None:
        angle_deg = float(rng.uniform(-22.0, 22.0))
    if abs(angle_deg) > 0.5:
        M = cv2.getRotationMatrix2D((n_canvas / 2.0, n_canvas / 2.0), angle_deg, 1.0)
        rot = cv2.warpAffine(raw, M, (n_canvas, n_canvas), borderMode=cv2.BORDER_REFLECT_101)
        bl = cv2.GaussianBlur(rot, (0, 0), sigmaX=sx, sigmaY=sy)
        M_inv = cv2.getRotationMatrix2D((n_canvas / 2.0, n_canvas / 2.0), -angle_deg, 1.0)
        out = cv2.warpAffine(bl, M_inv, (n_canvas, n_canvas), borderMode=cv2.BORDER_REFLECT_101)
    else:
        out = cv2.GaussianBlur(raw, (0, 0), sigmaX=sx, sigmaY=sy)
    return _norm(out)


def _island_field(rng: np.random.Generator, n_canvas: int, px_scale: float,
                  scale: float = 0.9, fine: float = 0.65) -> np.ndarray:
    """Multiscale elongated residual contact mesas (breaks round cow-spot shapes)."""
    a = np.zeros((n_canvas, n_canvas), np.uint8)
    s_tot = max(0.35, scale * px_scale)
    area_ratio = (n_canvas / 384.0) ** 2
    for r, n in ((2.0, 5000), (4.5, 1050), (9.0, 170), (18.0, 28)):
        cnt = max(1, int(n * area_ratio / (s_tot * s_tot)))
        pad = int(round(10 * px_scale))
        for _ in range(cnt):
            x = int(rng.integers(-pad, n_canvas + pad))
            y = int(rng.integers(-pad, n_canvas + pad))
            v = r * s_tot * float(rng.uniform(0.45, 1.55))
            ell = float(rng.uniform(0.45, 1.55))
            cv2.ellipse(a, (x, y), (max(1, round(v)), max(1, round(v * ell))),
                        float(rng.uniform(0, 180)), 0, 360, 1, -1)
    d = _signed_dist(a)
    return _norm(-d + fine * _field(rng, n_canvas, 1.0 * px_scale)
                 + 0.6 * _field(rng, n_canvas, 3.0 * px_scale))


def _cells_field(rng: np.random.Generator, n_canvas: int, px_scale: float,
                 scale: float = 0.85, warp: float = 2.3) -> np.ndarray:
    """Irregular residual stone cells with narrow fracture channels between them."""
    area_ratio = (n_canvas / 384.0) ** 2
    s_tot = max(0.35, scale * px_scale)
    n = max(24, int(900 * area_ratio / (s_tot * s_tot)))
    pad = 8.0 * px_scale
    p = rng.uniform(-pad, n_canvas + pad, (n, 2))
    y, x = np.mgrid[:n_canvas, :n_canvas].astype(np.float32)
    x = x + (warp * px_scale) * _field(rng, n_canvas, 6.0 * px_scale)
    y = y + (warp * px_scale) * _field(rng, n_canvas, 6.0 * px_scale)
    dd, _ = cKDTree(p).query(np.column_stack([x.ravel(), y.ravel()]), k=2, workers=1)
    margin = (dd[:, 1] - dd[:, 0]).reshape(n_canvas, n_canvas)
    return _norm(-margin + 0.8 * _field(rng, n_canvas, 2.5 * px_scale)
                 + 0.4 * _field(rng, n_canvas, 0.8 * px_scale))


def _crack_field(rng: np.random.Generator, n_canvas: int, px_scale: float,
                 n_cracks: int = 2,
                 crop_xy: tuple[int, int] | None = None,
                 crop_size: int | None = None) -> tuple[np.ndarray, float]:
    """Brittle jagged 1-2px rock fracture grooves (scaled by px_scale).

    When `crop_xy` and `crop_size` are given, anchors at least the primary cracks
    through/near the target crop window at diverse offsets and angles (with optional
    secondary branching) instead of randomly missing the crop on the 3x canvas.
    """
    im = np.zeros((n_canvas, n_canvas), np.float32)
    widths = []
    for ci in range(n_cracks):
        if crop_xy is not None and crop_size is not None:
            x0, y0 = crop_xy
            R = float(crop_size)
            # Pick a pass-through point inside the crop (diverse edges/corners/center)
            tx = x0 + float(rng.uniform(0.08, 0.92)) * R
            ty = y0 + float(rng.uniform(0.08, 0.92)) * R
            # Choose crack direction (full 360°, with slight preference for diagonal/horiz/vert)
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            back = float(rng.uniform(0.35, 0.85)) * R
            p = np.array([tx - math.cos(ang) * back, ty - math.sin(ang) * back], dtype=np.float32)
        else:
            p = np.array([rng.uniform(0.1 * n_canvas, 0.9 * n_canvas),
                          rng.uniform(0.1 * n_canvas, 0.9 * n_canvas)], dtype=np.float32)
            ang = float(rng.uniform(0, 2 * math.pi))
        w = max(1, int(round(rng.uniform(1.0, 2.4) * px_scale)))
        widths.append(w)
        n_seg = int(rng.integers(10, 20))
        branch_pts = []
        for k in range(n_seg):
            ang += float(rng.normal(0.0, 0.34))
            step = float(rng.uniform(8.0, 24.0)) * px_scale
            z = p + np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * step
            cv2.line(im, (int(p[0]), int(p[1])), (int(z[0]), int(z[1])),
                     float(rng.uniform(0.75, 1.35)), w)
            if ci == 0 and 2 <= k <= n_seg - 4 and rng.random() < 0.12:
                branch_pts.append((z.copy(), ang + float(rng.choice([-1, 1]) * rng.uniform(0.45, 1.15))))
            p = z
        # Optional hairline secondary fracture branch
        if branch_pts and rng.random() < 0.55:
            bp, bang = branch_pts[int(rng.integers(0, len(branch_pts)))]
            bw = max(1, int(round(w * 0.65)))
            for _k in range(int(rng.integers(4, 10))):
                bang += float(rng.normal(0.0, 0.32))
                bstep = float(rng.uniform(6.0, 16.0)) * px_scale
                bz = bp + np.array([math.cos(bang), math.sin(bang)], dtype=np.float32) * bstep
                cv2.line(im, (int(bp[0]), int(bp[1])), (int(bz[0]), int(bz[1])),
                         float(rng.uniform(0.55, 1.05)), bw)
                bp = bz
    return np.maximum(0.0, _blur(im, 0.55 * px_scale)), float(np.mean(widths)) if widths else 0.0


# ---------------------------------------------------------------------------
# Real-stele PSD estimation
# ---------------------------------------------------------------------------
def estimate_psd(refs: list[np.ndarray], size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    f = np.fft.fftfreq(size)
    rr = np.hypot(f[:, None], f[None, :])
    bins = np.arange(size // 2 + 1) / float(size)
    win = np.outer(np.hanning(size), np.hanning(size))
    ps = []
    for a in refs:
        arr = np.asarray(a, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        if arr.shape != (size, size):
            arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_AREA)
        power = np.abs(np.fft.fft2((arr - arr.mean()) * win)) ** 2
        idx = np.minimum(np.rint(rr * size).astype(int), size // 2)
        ps.append(np.bincount(idx.ravel(), weights=power.ravel(), minlength=size // 2 + 1)
                  / np.maximum(1, np.bincount(idx.ravel(), minlength=size // 2 + 1)))
    p = np.mean(ps, axis=0)
    p[0] = p[1]
    p = np.maximum(p, 1e-9)
    p = _blur(np.log(p)[None, :].astype(np.float32), 0.9).ravel()
    return bins.astype(np.float32), np.exp(p).astype(np.float32)


def load_or_build_psd(npz_path: str | Path | None = None,
                      real_pages: dict[str, str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    if npz_path is not None and Path(npz_path).exists():
        with np.load(npz_path) as z:
            refs = list(z["refs"])[:3]
        return estimate_psd(refs, size=refs[0].shape[0])
    pages = real_pages or REAL_PAGES
    crops = []
    rng = np.random.default_rng(2026)
    for pp in pages.values():
        p = Path(pp)
        if not p.exists():
            continue
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0
        H, W = arr.shape
        for _ in range(12):
            y0 = int(rng.integers(int(0.1 * H), max(int(0.1 * H) + 1, int(0.9 * H) - 128)))
            x0 = int(rng.integers(int(0.1 * W), max(int(0.1 * W) + 1, int(0.9 * W) - 128)))
            c = arr[y0:y0 + 128, x0:x0 + 128]
            if 0.15 < float((c > 0.5).mean()) < 0.72:
                crops.append(c)
    if crops:
        return estimate_psd(crops, size=128)
    # Fallback 1/f^1.6 spectrum
    bins = np.arange(65) / 128.0
    p = 1.0 / np.maximum(bins, 1.0 / 128.0) ** 1.6
    return bins.astype(np.float32), p.astype(np.float32)


def _spectral_field(rng: np.random.Generator, n_canvas: int,
                    psd: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    f = np.fft.fftfreq(n_canvas)
    r = np.hypot(f[:, None], f[None, :])
    b, p = psd
    amp = np.sqrt(np.interp(r, b, p)) * np.minimum(3.0, np.exp(2.5 * (r / 0.5) ** 2))
    amp[0, 0] = 0.0
    return _norm(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n_canvas, n_canvas))) * amp).real)


# ---------------------------------------------------------------------------
# Normal & raking light preview
# ---------------------------------------------------------------------------
def normals_and_raking(h: np.ndarray, k: float = 4.0) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    dy, dx = np.gradient(h.astype(np.float32))
    n = np.stack([-dx * k, -dy * k, np.ones_like(dx)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + EPS
    normal_u8 = (np.clip(n * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
    raking = {}
    for deg in (0, 90, 180, 270):
        rad = math.radians(deg)
        lv = np.array([math.cos(rad) * 0.89, math.sin(rad) * 0.89, 0.45], dtype=np.float32)
        lv /= np.linalg.norm(lv)
        raking[f"az{deg:03d}"] = (np.clip(0.20 + 0.80 * (n @ lv), 0.0, 1.0) * 255.0).astype(np.uint8)
    return normal_u8, raking


# ---------------------------------------------------------------------------
# FractureFloorScene (upgraded from stele_visual_v3.FloorScene)
# ---------------------------------------------------------------------------
class FractureFloorScene:
    def __init__(self, seed: int, psd: tuple[np.ndarray, np.ndarray],
                 char: str, font_path: str, neighbor_chars: list[str] | None = None,
                 size: int = 128, dense: bool = True, organic_bg: bool = True,
                 stroke_weight_frac: float = 0.022):
        self.seed = int(seed)
        self.size = int(size)
        self.px_scale = self.size / 128.0
        self.N = 3 * self.size
        self.psd = psd
        self.organic_bg = bool(organic_bg)
        self.stroke_weight_frac = float(stroke_weight_frac)
        rng = np.random.default_rng(self.seed)
        self.rng = rng

        N, R, s = self.N, self.size, self.px_scale
        sz_base = int(rng.integers(88, 115) if dense else rng.integers(82, 108))
        sz = max(16, int(round(sz_base * s)))
        font_px = sz * 2
        sw = max(0, int(round(font_px * self.stroke_weight_frac)))
        self.stroke_width_2x = sw
        pitch = int(round((108 if dense else 124) * s))
        count = 3
        font = ImageFont.truetype(font_path, font_px)
        im = Image.new("L", (N * 2, N * 2), 0)
        it = Image.new("L", im.size, 0)
        d = ImageDraw.Draw(im)
        dt = ImageDraw.Draw(it)

        pool = neighbor_chars or list("觀佛三昧海經如來福德諸天眾生昔說法菩薩善業無量")
        ti = tj = 1
        offset = (N - (count - 1) * pitch) / 2.0
        self.neighbors = []
        for j in range(count):
            for i in range(count):
                if (i, j) == (ti, tj):
                    c = char
                else:
                    c = pool[int(rng.integers(0, len(pool)))]
                jit = max(2, int(round(8 * s)))
                cx = int(offset + pitch * i + rng.integers(-jit, jit + 1))
                cy = int(offset + pitch * j + rng.integers(-jit, jit + 1))
                bb = d.textbbox((0, 0), c, font=font, stroke_width=sw)
                pos = (2 * cx - (bb[0] + bb[2]) / 2.0, 2 * cy - (bb[1] + bb[3]) / 2.0)
                d.text(pos, c, font=font, fill=255, stroke_width=sw, stroke_fill=255)
                if (i, j) == (ti, tj):
                    dt.text(pos, c, font=font, fill=255, stroke_width=sw, stroke_fill=255)
                    self.center = (cx, cy)
                    self.char = c
                else:
                    self.neighbors.append({"char": c, "center": [cx, cy]})

        # Stronger crop-center perturbation so target glyph is often off-center
        cjit = max(2, int(round(27 * s)))
        ox = int(rng.integers(-cjit, cjit + 1))
        oy = int(rng.integers(-cjit, cjit + 1))
        # Avoid tiny near-zero offsets half the time so position diversity is visible
        if abs(ox) < round(8 * s) and abs(oy) < round(8 * s) and rng.random() < 0.75:
            if rng.random() < 0.5:
                ox = int(rng.choice([-1, 1]) * rng.integers(max(1, round(10 * s)), cjit + 1))
            else:
                oy = int(rng.choice([-1, 1]) * rng.integers(max(1, round(10 * s)), cjit + 1))
        self.xy = (
            int(np.clip(self.center[0] - R // 2 + ox, 0, N - R)),
            int(np.clip(self.center[1] - R // 2 + oy, 0, N - R)),
        )
        self.g = np.asarray(im.resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        self.target = np.asarray(it.resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

        dist = cv2.distanceTransform((self.g > 0.42).astype(np.uint8), cv2.DIST_L2, 5)
        self.cut = ((0.27 + 0.83 * (1.0 - np.exp(-dist / (1.8 * s))))
                    * self.g * np.clip(1.0 + 0.10 * _field(rng, N, 14 * s), 0.75, 1.25))
        self.target_cut = self.cut * (self.target > 0.025)
        self.base = (0.042 * _field(rng, N, 18 * s)
                     + 0.017 * _field(rng, N, 3 * s)
                     + 0.009 * _field(rng, N, 0.7 * s))
        self.h0 = self.base - self.cut
        self.h0empty = self.h0 + self.target_cut

        # Shared multi-scale stochastic fields
        self.coarse = _field(rng, N, 27 * s)
        self.zone = _field(rng, N, 13 * s)
        self.lf = _field(rng, N, 20 * s)
        self.reg = _field(rng, N, 9 * s)
        self.meso = _field(rng, N, 6 * s)
        self.fine = _field(rng, N, 1.8 * s)
        self.micro = _field(rng, N, 0.7 * s)
        self.spec = _spectral_field(rng, N, psd)
        self.press = _field(rng, N, 8 * s)
        self.ink_f = _field(rng, N, 2.2 * s)
        self.paper = _field(rng, N, 0.65 * s)
        self.scan = _field(rng, N, 1.0 * s)

        # Fracture-floor independent fields
        rf = np.random.default_rng(self.seed + 543219)
        self.frac_spec = _spectral_field(rf, N, psd)
        self._rf = rf
        self._frac_cells_cache: dict[float, np.ndarray] = {}
        self._frac_islands_cache: np.ndarray | None = None
        if organic_bg:
            self.anis = _rotated_anis(rf, N, s)
        else:
            # Original stele_visual_v3 horizontal anisotropy (for ablation / round4 exact)
            self.anis = _norm(cv2.GaussianBlur(rf.normal(size=(N, N)).astype(np.float32),
                                               (0, 0), sigmaX=5.0 * s, sigmaY=0.55 * s))
        self.pitnoise = _field(rf, N, 1.3 * s)
        self.drift = _field(rf, N, 4.0 * s)

    def _get_cells(self, warp: float = 2.3) -> np.ndarray:
        if warp not in self._frac_cells_cache:
            rc = np.random.default_rng(self.seed + 713001 + int(round(warp * 100)))
            self._frac_cells_cache[warp] = _cells_field(rc, self.N, self.px_scale, 0.85, warp=warp)
        return self._frac_cells_cache[warp]

    def _get_islands(self) -> np.ndarray:
        if self._frac_islands_cache is None:
            ri = np.random.default_rng(self.seed + 824003)
            self._frac_islands_cache = _island_field(ri, self.N, self.px_scale, 0.9)
        return self._frac_islands_cache

    def _crop(self, a: np.ndarray) -> np.ndarray:
        x0, y0 = self.xy
        return a[y0:y0 + self.size, x0:x0 + self.size]

    def _camera(self, a: np.ndarray, mode: str) -> np.ndarray:
        s = self.px_scale
        if mode == "native":
            return _clip01(self._crop(_blur(a, 0.62 * s)) + 0.007 * self._crop(self.scan))
        if mode == "soft":
            return _clip01(self._crop(_blur(a, 1.13 * s)) + 0.008 * self._crop(self.scan))
        if mode in ("scan64", "scan80"):
            n = int(round((64 if mode == "scan64" else 80) * s))
            v = self._crop(_blur(a, 0.50 * s))
            v = cv2.resize(v, (n, n), interpolation=cv2.INTER_AREA)
            v = cv2.resize(v, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
            return _clip01(v + 0.006 * self._crop(self.scan))
        raise ValueError(f"Unknown camera mode: {mode}")

    def _spatial_bias(self, loc_mode: str, loc_angle: float, loc_offset: tuple[float, float],
                      loc_strength: float, loc_anchor: str = "glyph",
                      loc_extra: dict | None = None) -> np.ndarray:
        """Spatial bias field in glyph- or crop-anchored coordinates covering 12 modes:
        corner, opposite_corners, edge, half_cliff, spot, center, multi_spot,
        diagonal, strip, ring, neighbor_gap, uniform.
        """
        if loc_mode == "uniform" or loc_strength <= 0.0:
            return np.zeros((self.N, self.N), dtype=np.float32)
        x0, y0 = self.xy
        R = float(self.size)
        yy, xx = np.mgrid[:self.N, :self.N].astype(np.float32)
        if loc_anchor == "glyph":
            ax, ay = float(self.center[0]), float(self.center[1])
            scale_r = R * 0.42  # normalized to typical glyph half-extent
        else:
            ax, ay = x0 + R * 0.5, y0 + R * 0.5
            scale_r = R * 0.5
        nx = (xx - ax) / max(1.0, scale_r)
        ny = (yy - ay) / max(1.0, scale_r)
        dx, dy = float(loc_offset[0]), float(loc_offset[1])
        ca, sa = math.cos(loc_angle), math.sin(loc_angle)
        ex = loc_extra or {}

        if loc_mode == "edge":
            raw = ca * nx + sa * ny
        elif loc_mode == "half_cliff":
            # Sharp linear step cutting across the glyph at arbitrary angle & offset
            u = ca * (nx - dx * 0.55) + sa * (ny - dy * 0.55)
            steep = float(ex.get("steep", 4.5))
            raw = expit(u * steep) - 0.5
        elif loc_mode == "corner":
            r2 = ((nx - dx) / 0.95) ** 2 + ((ny - dy) / 0.95) ** 2
            raw = -0.85 * r2 + 1.0
        elif loc_mode == "opposite_corners":
            # Two diagonally opposite corners simultaneously damaged
            r1 = (nx - dx) ** 2 + (ny - dy) ** 2
            r2 = (nx + dx) ** 2 + (ny + dy) ** 2
            raw = np.maximum(np.exp(-0.95 * r1), np.exp(-0.95 * r2))
        elif loc_mode == "spot":
            rx = float(ex.get("rx", 0.72))
            ry = float(ex.get("ry", 0.85))
            ux = ca * (nx - dx) + sa * (ny - dy)
            uy = -sa * (nx - dx) + ca * (ny - dy)
            r2 = (ux / rx) ** 2 + (uy / ry) ** 2
            raw = 1.6 * np.exp(-0.75 * r2) - 0.5
        elif loc_mode == "center":
            # Damage concentrated inside the middle of the character (outer radicals survive)
            rx = float(ex.get("rx", 0.70))
            ry = float(ex.get("ry", 0.70))
            ux = ca * (nx - dx * 0.25) + sa * (ny - dy * 0.25)
            uy = -sa * (nx - dx * 0.25) + ca * (ny - dy * 0.25)
            raw = 1.8 * np.exp(-1.05 * ((ux / rx) ** 2 + (uy / ry) ** 2)) - 0.5
        elif loc_mode == "multi_spot":
            # 2-3 disjoint pockets scattered asymmetrically on different strokes/radicals
            spots = ex.get("spots") or [(dx, dy, 0.52, 0.62, 0.0), (-dx * 0.85, -dy * 0.75, 0.48, 0.58, 0.8)]
            acc = np.zeros_like(nx)
            for sx_c, sy_c, rx, ry, ang_s in spots:
                cs, sn = math.cos(ang_s), math.sin(ang_s)
                ux = cs * (nx - sx_c) + sn * (ny - sy_c)
                uy = -sn * (nx - sx_c) + cs * (ny - sy_c)
                r2 = (ux / max(0.2, rx)) ** 2 + (uy / max(0.2, ry)) ** 2
                acc = np.maximum(acc, np.exp(-1.15 * r2))
            raw = acc
        elif loc_mode == "diagonal":
            bw = float(ex.get("band_w", 1.1))
            u = ca * (nx - dx * 0.5) + sa * (ny - dy * 0.5)
            raw = 1.4 * np.exp(-bw * (u ** 2)) - 0.4
        elif loc_mode == "strip":
            # Narrow horizontal or vertical band/seam cutting across any offset
            bw = float(ex.get("band_w", 3.2))
            u = ca * (nx - dx * 0.65) + sa * (ny - dy * 0.65)
            raw = 1.6 * np.exp(-bw * (u ** 2)) - 0.4
        elif loc_mode == "ring":
            # Perimeter/frame erosion around outer edges while center survives
            rad = np.sqrt(((nx - dx * 0.15) * 1.0) ** 2 + ((ny - dy * 0.15) * 1.0) ** 2)
            raw = np.clip(rad - 0.35, -0.5, 2.0)
        elif loc_mode == "neighbor_gap":
            # Bleed damage along the border between target glyph and an adjacent neighbor
            if self.neighbors:
                ni = int(ex.get("neighbor_idx", 0)) % len(self.neighbors)
                ncx, ncy = self.neighbors[ni]["center"]
                mx = 0.5 * (self.center[0] + ncx)
                my = 0.5 * (self.center[1] + ncy)
                gx = (xx - mx) / max(1.0, scale_r)
                gy = (yy - my) / max(1.0, scale_r)
                raw = np.exp(-1.1 * (gx * gx + gy * gy))
            else:
                raw = ca * nx + sa * ny
        else:
            raw = np.zeros_like(nx)
        roi = raw[y0:y0 + self.size, x0:x0 + self.size]
        raw = (raw - float(roi.mean())) / (float(roi.std()) + EPS)
        return (raw * float(loc_strength)).astype(np.float32)

    def material(self, cov: float, depth: float, texture: str = "mixed_soft",
                 rough: float = 0.75, macro: float = 0.75, grain: float = 1.0,
                 edge: float = 0.90, depth_var: float = 0.8,
                 add_crack: bool = False, n_cracks: int = 2,
                 loc_mode: str = "edge", loc_angle: float = 0.0,
                 loc_offset: tuple[float, float] = (0.65, 0.55),
                 loc_strength: float = 0.95, loc_anchor: str = "glyph",
                 loc_extra: dict | None = None):
        z_stoch = _norm(macro * (1.15 * self.coarse + 0.65 * self.lf + 0.45 * self.reg) + 0.18 * self.spec)
        bias = self._spatial_bias(loc_mode, loc_angle, loc_offset, loc_strength,
                                  loc_anchor=loc_anchor, loc_extra=loc_extra)
        z = _norm(z_stoch + bias)
        env = _smooth_mask(z, cov, self.xy, self.size, edge)

        if texture == "spectral":
            v = _norm(0.94 * self.frac_spec + 0.24 * self.fine + 0.24 * self.reg)
        elif texture == "cells":
            v = _norm(0.90 * self._get_cells(2.3) + 0.50 * self.frac_spec + 0.16 * self.reg)
        elif texture == "islands":
            v = _norm(0.80 * self._get_islands() + 0.55 * self.frac_spec + 0.23 * self.reg)
        elif texture == "mixed":
            # Exact stele_visual_v3 round4 recipe
            v = _norm(0.68 * self._get_cells(2.3) + 0.70 * self.frac_spec
                      + 0.22 * self._get_islands() + 0.30 * self.fine + 0.16 * self.reg)
        elif texture == "mixed_soft":
            # Upgraded: less regular cell mesh, stronger domain warp, more natural rock mesas
            v = _norm(0.32 * self._get_cells(3.8) + 0.72 * self.frac_spec
                      + 0.42 * self._get_islands() + 0.25 * self.fine + 0.18 * self.reg)
        else:
            raise ValueError(f"Unknown texture: {texture}")

        if abs(grain - 1.0) > 1e-3:
            n = max(16, round(self.N * grain))
            w = cv2.resize(v, (n, n), interpolation=cv2.INTER_CUBIC)
            if n >= self.N:
                o = (n - self.N) // 2
                v = w[o:o + self.N, o:o + self.N]
            else:
                k = self.N - n
                v = cv2.copyMakeBorder(w, k // 2, k - k // 2, k // 2, k - k // 2, cv2.BORDER_REFLECT_101)
        v = _norm(v + 0.16 * self.drift)
        pits = expit((v + 0.10) / 0.43).astype(np.float32)

        if depth <= 0.0 and rough <= 0.0:
            S = np.zeros_like(self.h0, dtype=np.float32)
        else:
            m = _clip01(env + 0.12 * _softstep((self.spec - 0.40) / 0.95) * (1.0 - env))
            bulk = depth * m * np.clip(
                0.85 + 0.18 * self.lf + 0.08 * self.reg
                + depth_var * (0.30 * self.zone + 0.22 * self.meso + 0.08 * self.fine),
                0.10, 1.65,
            )
            S = np.maximum(bulk + rough * m * pits, 0.0).astype(np.float32)

        crack_w = 0.0
        crack_s = np.zeros_like(S)
        if add_crack:
            rc = np.random.default_rng(self.seed + 9193)
            cf, crack_w = _crack_field(rc, self.N, self.px_scale, n_cracks=n_cracks,
                                       crop_xy=self.xy, crop_size=self.size)
            crack_s = cf * max(0.85, depth)
            S = np.maximum(S, crack_s)

        h = np.minimum(self.h0, self.base - S).astype(np.float32)
        he = np.minimum(self.h0empty, self.base - S).astype(np.float32)
        return h, he, S, env, v, pits, crack_s, crack_w, bias

    def rub(self, h: np.ndarray, env: np.ndarray, v: np.ndarray, ink: float,
            obs_cov: float | None, mode: str = "soft", tone: str = "dark_stele",
            contact: str = "local", pressure: float = 0.105, sharp_2d: bool = False,
            spatial_bias: np.ndarray | None = None):
        s = self.px_scale
        if contact == "global":
            P = 0.40 * _support(h, 4 * s) + 0.60 * _support(h, 16 * s)
        elif contact == "local":
            P = 0.64 * _support(h, 3 * s) + 0.36 * _support(h, 8 * s)
        elif contact == "mixed_support":
            P = 0.35 * _support(h, 3 * s) + 0.40 * _support(h, 8 * s) + 0.25 * _support(h, 16 * s)
        elif contact == "drape":
            local = 0.72 * _support(h, 3 * s) + 0.28 * _support(h, 7 * s)
            broad = _support(h, 18 * s)
            P = local + 0.10 * _clip01(env) * (broad - local) + 0.13 * (1.0 - env) * (broad - local)
        else:
            raise ValueError(f"Unknown contact: {contact}")

        gap = np.maximum(P - h, 0.0)
        t = np.clip(pressure + 0.037 * self.press + 0.025 * self.drift, 0.045, 0.31)
        sig_w = 0.042 if tone == "dark_stele" else 0.055
        q = expit((gap - t) / sig_w)

        if obs_cov is None:
            obs = env
        elif obs_cov <= 0.0:
            obs = np.zeros_like(env, dtype=np.float32)
        else:
            base_obs = _norm(0.8 * self.coarse + 0.55 * self.lf + 0.5 * self.spec)
            if spatial_bias is not None:
                base_obs = _norm(base_obs + spatial_bias)
            obs = _smooth_mask(base_obs, obs_cov, self.xy, self.size, 0.55 if sharp_2d else 0.6)

        if sharp_2d:
            # High-contrast dry-paper / chalk blotches (visually realistic pure-2D damage)
            f = _clip01(ink * obs * (0.08 + 0.92 * expit((v - 0.05) / 0.36)))
        else:
            f = _clip01(ink * obs * (0.18 + 0.82 * expit((v - 0.12) / 0.65)))
        k = (1.0 - q) * (1.0 - f)
        anis_w = 0.020 if self.organic_bg else 0.035
        k *= _clip01(0.99 + 0.12 * self.ink_f + anis_w * self.anis + 0.03 * self.paper)
        k = 0.88 * k + 0.12 * _blur(k, 0.55 * s)

        if tone == "dark_stele":
            # Calibrated to FS159/FS138 deep-ink black stone + crisp rubbing white (p05~0, p95~198)
            white = _clip01(0.81 + 0.035 * self.press + 0.032 * self.paper + 0.030 * self.drift - 0.020 * obs)
            black = _clip01(0.008 + 0.022 * self.ink_f + 0.012 * self.anis + 0.015 * obs)
            vout = (np.exp(-1.55 * k) - math.exp(-1.55)) / (1.0 - math.exp(-1.55))
            vout = _clip01(vout + 0.015 * self.anis + 0.022 * self.pitnoise * obs)
        elif tone in ("rubbing", "pale_rubbing"):
            base_w = 0.93 if tone == "pale_rubbing" else 0.89
            white = _clip01(base_w + 0.032 * self.press + 0.035 * self.paper + 0.035 * self.drift - 0.025 * obs)
            black = _clip01(0.035 + 0.042 * self.ink_f + (0.015 if self.organic_bg else 0.025) * self.anis + 0.04 * obs)
            vout = (np.exp(-1.30 * k) - math.exp(-1.30)) / (1.0 - math.exp(-1.30))
            vout = _clip01(vout + (0.022 if self.organic_bg else 0.045) * self.anis + 0.022 * self.pitnoise * obs)
        else:
            white = _clip01(0.97 + 0.018 * self.paper)
            black = _clip01(0.02 + 0.015 * self.ink_f)
            vout = 1.0 - k
        return self._camera(black + (white - black) * vout, mode), f

    def render(self, cov: float = 0.32, depth: float = 0.38, rough: float = 0.65,
               texture: str = "mixed_soft", macro: float = 0.75, grain: float = 1.05,
               ink: float = 0.55, obs_cov: float | None = None, mode: str = "soft",
               tone: str = "dark_stele", contact: str = "local", pressure: float = 0.115,
               edge: float = 0.90, depth_var: float = 0.8,
               add_crack: bool = False, n_cracks: int = 2, sharp_2d: bool = False,
               loc_mode: str = "edge", loc_angle: float = 0.0,
               loc_offset: tuple[float, float] = (0.65, 0.55),
               loc_strength: float = 0.95, loc_anchor: str = "glyph",
               loc_extra: dict | None = None) -> dict:
        h, he, S, env, v, pits, crack_s, crack_w, bias = self.material(
            cov=cov, depth=depth, texture=texture, rough=rough, macro=macro,
            grain=grain, edge=edge, depth_var=depth_var,
            add_crack=add_crack, n_cracks=n_cracks,
            loc_mode=loc_mode, loc_angle=loc_angle,
            loc_offset=loc_offset, loc_strength=loc_strength,
            loc_anchor=loc_anchor, loc_extra=loc_extra,
        )
        z = np.zeros_like(env, dtype=np.float32)
        clean, _ = self.rub(self.h0, z, v, 0.0, 0.0, mode=mode, tone=tone,
                            contact=contact, pressure=pressure, sharp_2d=False)
        dam, f = self.rub(h, env, v, ink, obs_cov, mode=mode, tone=tone,
                          contact=contact, pressure=pressure, sharp_2d=sharp_2d,
                          spatial_bias=bias)
        # Counterfactual empty-glyph renders for exact 2D glyph visibility-loss measurement
        ec, _ = self.rub(self.h0empty, z, v, 0.0, 0.0, mode=mode, tone=tone,
                         contact=contact, pressure=pressure, sharp_2d=False)
        ed, _ = self.rub(he, env, v, ink, obs_cov, mode=mode, tone=tone,
                         contact=contact, pressure=pressure, sharp_2d=sharp_2d,
                         spatial_bias=bias)
        assert float(np.max(h - self.h0)) <= 1e-6

        # Metrics on cropped target glyph
        clean_h = self._crop(self.h0)
        dam_h = self._crop(h)
        target_crop = self._crop(self.target)
        t_cut = self._crop(self.target_cut)
        S_crop = self._crop(S)
        env_crop = self._crop(env)
        f_crop = self._crop(f)
        crack_crop = self._crop(crack_s)
        g_roi = target_crop > 0.40

        remaining = np.maximum(t_cut - S_crop, 0.0)
        groove_loss = float(np.clip(1.0 - remaining[g_roi].sum() / max(EPS, t_cut[g_roi].sum()), 0.0, 1.0)) if g_roi.any() else 0.0
        # Exact counterfactual glyph signal loss (same formula as stele_visual_v3/base.py)
        k_dil = max(3, int(round(9 * self.px_scale)) | 1)
        sr = cv2.dilate(g_roi.astype(np.uint8), np.ones((k_dil, k_dil), np.uint8)).astype(bool)
        ref_sig = float(np.abs(clean - ec)[sr].sum()) if sr.any() else 0.0
        rem_sig = float(np.abs(dam - ed)[sr].sum()) if sr.any() else 0.0
        vis_loss = float(np.clip(1.0 - rem_sig / max(ref_sig, EPS), 0.0, 1.0))
        # Residual 3D depth ratio
        r_d = float(np.clip(1.0 - groove_loss, 0.0, 1.0))
        a2d = _clip01(np.maximum(env_crop * (0.45 + 0.55 * f_crop), (crack_crop > 0.1).astype(np.float32)))
        a3d = _clip01((clean_h - dam_h) / 0.25)

        return {
            "clean": clean,
            "damaged": dam,
            "clean_h": clean_h,
            "damaged_h": dam_h,
            "target_mask": target_crop,
            "damage_zone": env_crop,
            "damage_mask_2d": a2d,
            "damage_mask_3d": a3d,
            "material_loss": S_crop,
            "material_removed": clean_h - dam_h,
            "ink_failure": f_crop,
            "fracture_texture": self._crop(pits),
            "crack_width_px": crack_w,
            "vis_loss": vis_loss,
            "groove_loss": groove_loss,
            "residual_depth": r_d,
            "crop_xy": self.xy,
            "target_center": [self.center[0] - self.xy[0], self.center[1] - self.xy[1]],
        }


# ---------------------------------------------------------------------------
# Sample generator (matches simulator.py schema)
# ---------------------------------------------------------------------------
def _depth_level(r_d: float, geometric: bool) -> str:
    if not geometric:
        return "D0"
    if r_d >= 0.85:
        return "D1"
    if r_d >= 0.55:
        return "D2"
    if r_d >= 0.25:
        return "D3"
    return "D4"


def sample_v3_recipe(tier: str, scenario: str, rng: np.random.Generator) -> dict:
    """Sample a lighter, spatially off-center V3 fracture-floor recipe."""
    if tier == "none" or scenario == "intact":
        return dict(cov=0.0, depth=0.0, rough=0.0, texture="spectral", ink=0.0,
                    obs_cov=0.0, pressure=0.115, grain=1.0, mode="soft",
                    tone="dark_stele", contact="local", edge=1.0, depth_var=0.5,
                    add_crack=False, sharp_2d=False,
                    loc_mode="uniform", loc_angle=0.0, loc_offset=(0.0, 0.0), loc_strength=0.0,
                    phys_types=[], app_types=[])

    # Multi-family fracture floor texture (reduces overly regular cell mesh)
    texture = str(rng.choice(["mixed_soft", "spectral", "islands", "mixed"],
                             p=[0.35, 0.25, 0.25, 0.15]))
    contact = str(rng.choice(["local", "mixed_support", "drape"], p=[0.45, 0.35, 0.20]))
    mode = str(rng.choice(["soft", "native", "scan80"], p=[0.55, 0.30, 0.15]))
    # Mix dark-stele rubbing (matches FS159/FS138) and pale_rubbing (matches v3 weathered patches)
    tone = str(rng.choice(["dark_stele", "rubbing", "pale_rubbing"], p=[0.68, 0.20, 0.12]))
    grain = float(rng.uniform(0.85, 1.35))
    edge = float(rng.uniform(0.60, 1.15))
    depth_var = float(rng.uniform(0.50, 1.15))

    # 12 diverse spatial damage location modes anchored mostly to target glyph
    loc_modes = [
        ("corner", 0.14),
        ("opposite_corners", 0.07),
        ("edge", 0.14),
        ("half_cliff", 0.08),
        ("spot", 0.11),
        ("center", 0.08),
        ("multi_spot", 0.12),
        ("diagonal", 0.07),
        ("strip", 0.06),
        ("ring", 0.05),
        ("neighbor_gap", 0.04),
        ("uniform", 0.04),
    ]
    lm_names = [m for m, _ in loc_modes]
    lm_probs = [p for _, p in loc_modes]
    loc_mode = str(rng.choice(lm_names, p=lm_probs))
    loc_anchor = "crop" if (loc_mode in ("neighbor_gap", "ring") or rng.random() < 0.20) else "glyph"
    loc_angle = float(rng.uniform(0.0, 2.0 * math.pi))
    loc_extra: dict = {}
    if loc_mode == "corner":
        # Full 4-quadrant coverage with angular jitter
        q_ang = float(rng.choice([0.25, 0.75, 1.25, 1.75]) * math.pi + rng.uniform(-0.28, 0.28))
        rad_off = float(rng.uniform(0.65, 1.20))
        loc_offset = (round(rad_off * math.cos(q_ang), 3), round(rad_off * math.sin(q_ang), 3))
    elif loc_mode == "opposite_corners":
        q_ang = float(rng.choice([0.25, 0.75]) * math.pi + rng.uniform(-0.25, 0.25))
        rad_off = float(rng.uniform(0.72, 1.15))
        loc_offset = (round(rad_off * math.cos(q_ang), 3), round(rad_off * math.sin(q_ang), 3))
    elif loc_mode == "edge":
        # Slight emphasis on cardinal axes (L/R/T/B radicals) + full arbitrary angles
        if rng.random() < 0.55:
            loc_angle = float(rng.choice([0.0, 0.5, 1.0, 1.5]) * math.pi + rng.uniform(-0.22, 0.22))
        loc_offset = (0.0, 0.0)
    elif loc_mode == "half_cliff":
        if rng.random() < 0.55:
            loc_angle = float(rng.choice([0.0, 0.5, 1.0, 1.5]) * math.pi + rng.uniform(-0.25, 0.25))
        shift = float(rng.uniform(-0.55, 0.55))
        loc_offset = (round(shift * math.cos(loc_angle), 3), round(shift * math.sin(loc_angle), 3))
        loc_extra = {"steep": round(float(rng.uniform(3.2, 6.5)), 2)}
    elif loc_mode == "spot":
        ang_off = float(rng.uniform(0.0, 2.0 * math.pi))
        rad_off = float(rng.uniform(0.25, 1.12))
        loc_offset = (round(rad_off * math.cos(ang_off), 3), round(rad_off * math.sin(ang_off), 3))
        loc_extra = {
            "rx": round(float(rng.uniform(0.45, 0.90)), 2),
            "ry": round(float(rng.uniform(0.45, 0.95)), 2),
        }
    elif loc_mode == "center":
        loc_offset = (round(float(rng.uniform(-0.35, 0.35)), 3), round(float(rng.uniform(-0.35, 0.35)), 3))
        loc_extra = {
            "rx": round(float(rng.uniform(0.45, 0.85)), 2),
            "ry": round(float(rng.uniform(0.45, 0.85)), 2),
        }
    elif loc_mode == "multi_spot":
        k_spots = int(rng.integers(2, 4))
        spots = []
        for si in range(k_spots):
            sa = float(si * (2.0 * math.pi / k_spots) + rng.uniform(-0.55, 0.55))
            sr = float(rng.uniform(0.40, 1.10))
            spots.append([
                round(sr * math.cos(sa), 3),
                round(sr * math.sin(sa), 3),
                round(float(rng.uniform(0.36, 0.68)), 2),
                round(float(rng.uniform(0.36, 0.72)), 2),
                round(float(rng.uniform(0.0, math.pi)), 2),
            ])
        loc_offset = (spots[0][0], spots[0][1])
        loc_extra = {"spots": spots}
    elif loc_mode == "diagonal":
        loc_angle = float(rng.choice([0.25, 0.75]) * math.pi + rng.uniform(-0.30, 0.30))
        shift = float(rng.uniform(-0.75, 0.75))
        loc_offset = (round(shift * math.cos(loc_angle), 3), round(shift * math.sin(loc_angle), 3))
        loc_extra = {"band_w": round(float(rng.uniform(0.9, 2.2)), 2)}
    elif loc_mode == "strip":
        loc_angle = float(rng.choice([0.0, 0.5]) * math.pi + rng.uniform(-0.22, 0.22))
        shift = float(rng.uniform(-0.85, 0.85))
        loc_offset = (round(shift * math.cos(loc_angle), 3), round(shift * math.sin(loc_angle), 3))
        loc_extra = {"band_w": round(float(rng.uniform(2.0, 4.8)), 2)}
    elif loc_mode == "ring":
        loc_offset = (round(float(rng.uniform(-0.35, 0.35)), 3), round(float(rng.uniform(-0.35, 0.35)), 3))
    elif loc_mode == "neighbor_gap":
        loc_offset = (0.0, 0.0)
        loc_extra = {"neighbor_idx": int(rng.integers(0, 8))}
    else:
        loc_offset = (0.0, 0.0)
    loc_strength = 0.0 if loc_mode == "uniform" else float(rng.uniform(0.65, 2.15))

    if tier == "light":
        cov = float(rng.uniform(0.08, 0.18))
        depth_base = float(rng.uniform(0.16, 0.30))
        rough_base = float(rng.uniform(0.32, 0.58))
        ink = float(rng.uniform(0.36, 0.55))
        pressure = float(rng.uniform(0.125, 0.165))
    elif tier == "medium":
        cov = float(rng.uniform(0.20, 0.35))
        depth_base = float(rng.uniform(0.28, 0.52))
        rough_base = float(rng.uniform(0.48, 0.78))
        ink = float(rng.uniform(0.44, 0.64))
        pressure = float(rng.uniform(0.11, 0.14))
    elif tier == "severe":
        # Lighter cap: preserves substantial readable context & unharmed side
        cov = float(rng.uniform(0.38, 0.56))
        depth_base = float(rng.uniform(0.50, 0.84))
        rough_base = float(rng.uniform(0.65, 0.96))
        ink = float(rng.uniform(0.50, 0.70))
        pressure = float(rng.uniform(0.095, 0.125))
    else:
        raise ValueError(f"Unknown tier: {tier}")

    add_crack = False
    obs_cov = None
    sharp_2d = False
    if scenario == "A":
        # Pure-2D rubbing artifact: intact 3D geometry (depth=rough=0), crisp dry-paper white blotches
        depth, rough = 0.0, 0.0
        obs_cov = cov
        ink = min(0.92, ink + 0.22)
        sharp_2d = True
        phys_types = ["rubbing_artifact"]
    elif scenario == "B":
        # Shallow erosion + weathering
        depth, rough = depth_base * 0.45, rough_base * 0.55
        phys_types = ["erosion"]
    elif scenario == "D":
        # Brittle crack (+ light localized weathering)
        depth, rough = depth_base * 0.30, rough_base * 0.35
        cov = min(cov, 0.22)
        add_crack = True
        phys_types = ["crack"]
    elif scenario == "C":
        # 3D spalling with rough fracture floor
        depth, rough = depth_base, rough_base
        phys_types = ["spalling"]
    else:
        # Composite spalling + crack or erosion
        depth, rough = depth_base, rough_base
        if rng.random() < 0.45:
            add_crack = True
            phys_types = ["spalling", "crack"]
        else:
            phys_types = ["spalling", "erosion"]

    app_types = sorted({a for t in phys_types for a in APPEARANCE_MAP.get(t, [])})
    return dict(cov=cov, depth=depth, rough=rough, texture=texture, ink=ink,
                obs_cov=obs_cov, pressure=pressure, grain=grain, mode=mode,
                tone=tone, contact=contact, edge=edge, depth_var=depth_var,
                add_crack=add_crack, sharp_2d=sharp_2d,
                loc_mode=loc_mode, loc_angle=loc_angle,
                loc_offset=loc_offset, loc_strength=loc_strength,
                loc_anchor=loc_anchor, loc_extra=loc_extra,
                phys_types=phys_types, app_types=app_types)


def generate_sample_v3(sample_id: str, char: str, font: str, split: str, size: int,
                       seed: int, psd: tuple[np.ndarray, np.ndarray],
                       tier: str = "medium", scenario: str = "C",
                       neighbor_chars: list[str] | None = None,
                       calibrate_tier: bool = True,
                       stroke_weight_frac: float | None = None) -> dict:
    rng = np.random.default_rng(seed)
    font, font_path = resolve_font_for_char(font, char)
    if stroke_weight_frac is None:
        # Match user-selected simkai sw=1 @ 112px (~0.0089 of font_px), range 0.006-0.014
        sw_frac = float(rng.uniform(0.006, 0.014)) if font in ("simkai", "STKAITI") else 0.0
    else:
        sw_frac = float(stroke_weight_frac)
    scene = FractureFloorScene(seed=seed, psd=psd, char=char, font_path=font_path,
                               neighbor_chars=neighbor_chars, size=size,
                               dense=True, organic_bg=True, stroke_weight_frac=sw_frac)
    rec = sample_v3_recipe(tier, scenario, rng)
    rec["stroke_weight_frac"] = round(sw_frac, 4)

    def _run_once(cov_val: float, obs_val: float | None):
        return scene.render(
            cov=cov_val, depth=rec["depth"], rough=rec["rough"],
            texture=rec["texture"], grain=rec["grain"], ink=rec["ink"],
            obs_cov=obs_val, mode=rec["mode"], tone=rec["tone"],
            contact=rec["contact"], pressure=rec["pressure"], edge=rec["edge"],
            depth_var=rec["depth_var"], add_crack=rec["add_crack"],
            sharp_2d=rec.get("sharp_2d", False),
            loc_mode=rec["loc_mode"], loc_angle=rec["loc_angle"],
            loc_offset=rec["loc_offset"], loc_strength=rec["loc_strength"],
            loc_anchor=rec.get("loc_anchor", "glyph"),
            loc_extra=rec.get("loc_extra"),
        )

    cov_cur = rec["cov"]
    r = _run_once(cov_cur, cov_cur if scenario == "A" else rec["obs_cov"])
    # Fast bisection/proportional calibration so vis_loss hits its tier band tightly
    if calibrate_tier and tier in ("light", "medium", "severe") and scenario not in ("D",):
        lo_t, hi_t = TIER_BANDS[tier]
        cov_lo, cov_hi = 0.02, 0.85
        for _ in range(4):
            vl = r["vis_loss"]
            if lo_t <= vl <= hi_t:
                break
            if vl > hi_t:
                cov_hi = cov_cur
                cov_cur = max(cov_lo, cov_cur * 0.60 if vl > hi_t * 1.4 else 0.5 * (cov_lo + cov_cur))
            else:
                cov_lo = cov_cur
                cov_cur = min(cov_hi, cov_cur * 1.45 if vl < lo_t * 0.65 else 0.5 * (cov_cur + cov_hi))
            r = _run_once(cov_cur, cov_cur if scenario == "A" else rec["obs_cov"])
        rec["cov"] = round(cov_cur, 4)
        if scenario == "A":
            rec["obs_cov"] = rec["cov"]
    normal_u8, raking = normals_and_raking(r["damaged_h"], k=4.0)
    clean_u8 = (np.clip(r["clean"], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    dam_u8 = (np.clip(r["damaged"], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    a2d = r["damage_mask_2d"]
    a3d = r["damage_mask_3d"]
    geometric = rec["depth"] > 0.0 or rec["rough"] > 0.0 or rec["add_crack"]
    damage_group = "intact" if tier == "none" else ("single" if len(rec["phys_types"]) == 1 else "composite")
    depth_lvl = _depth_level(r["residual_depth"], geometric)

    # Target bbox in crop coords
    ys, xs = np.where(r["target_mask"] > 0.4)
    if len(xs):
        tbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    else:
        tbox = [size // 4, size // 4, 3 * size // 4, 3 * size // 4]

    # Glyph-relative damage centroid & 3x3 spatial cell for distribution auditing
    tx1, ty1, tx2, ty2 = tbox
    tw, th = max(1.0, float(tx2 - tx1)), max(1.0, float(ty2 - ty1))
    tcx, tcy = 0.5 * (tx1 + tx2), 0.5 * (ty1 + ty2)
    dm_roi = a2d[ty1:ty2, tx1:tx2]
    gm_roi = np.clip(r["target_mask"][ty1:ty2, tx1:tx2], 0.0, 1.0)
    w_dm = dm_roi * (0.25 + 0.75 * gm_roi)
    w_sum = float(w_dm.sum())
    if tier == "none" or w_sum < 1e-4:
        dmg_centroid_norm = [0.0, 0.0]
        dmg_loc_cell = -1
        dmg_spread = 0.0
    else:
        ry, rx = np.mgrid[ty1:ty2, tx1:tx2].astype(np.float32)
        cx_d = float((rx * w_dm).sum() / w_sum)
        cy_d = float((ry * w_dm).sum() / w_sum)
        ndx = float(np.clip((cx_d - tcx) / (0.5 * tw), -1.0, 1.0))
        ndy = float(np.clip((cy_d - tcy) / (0.5 * th), -1.0, 1.0))
        dmg_centroid_norm = [round(ndx, 4), round(ndy, 4)]
        gx = min(2, max(0, int((cx_d - tx1) / tw * 3.0)))
        gy = min(2, max(0, int((cy_d - ty1) / th * 3.0)))
        dmg_loc_cell = int(gy * 3 + gx)
        var_r = float(((((rx - cx_d) / (0.5 * tw)) ** 2 + ((ry - cy_d) / (0.5 * th)) ** 2) * w_dm).sum()) / w_sum
        dmg_spread = round(float(math.sqrt(max(0.0, var_r))), 4)

    meta = {
        "sample_id": sample_id,
        "generator_version": "v3_fracture_floor",
        "character": char,
        "font": font,
        "resolution": size,
        "split": split,
        "provenance": "synthetic",
        "condition_scenario": scenario,
        "physical_damage_types": rec["phys_types"],
        "appearance_types": rec["app_types"],
        "appearance_types_cond": rec["app_types"],
        "damage_types": rec["phys_types"],
        "damage_group": damage_group,
        "damage_bin": tier,
        "generator_params": {k: v for k, v in rec.items() if k not in ("phys_types", "app_types")},
        "layout": {
            "target_bbox_xyxy": tbox,
            "target_bbox_xyxy_cond": tbox,
            "crop_box_in_page": [r["crop_xy"][0], r["crop_xy"][1], r["crop_xy"][0] + size, r["crop_xy"][1] + size],
            "page_size": 3 * size,
            "damage_centroid_norm": dmg_centroid_norm,
            "damage_loc_cell": dmg_loc_cell,
            "damage_spread": dmg_spread,
        },
        "severity": {
            "affected_stroke_ratio": round(r["vis_loss"], 5),
            "effective_stroke_loss_ratio": round(r["vis_loss"], 5),
            "groove_loss_ratio": round(r["groove_loss"], 5),
        },
        "geometry": {
            "available": True,
            "unit": "normalized",
            "residual_depth_ratio": round(r["residual_depth"], 5),
            "depth_level": depth_lvl,
            "geometric": geometric,
            "crack_width_px": round(r["crack_width_px"], 2),
        },
        "seed": int(seed),
    }
    files = {
        "clean.png": Image.fromarray(clean_u8, mode="L"),
        "damaged.png": Image.fromarray(dam_u8, mode="L"),
        "context.png": Image.fromarray(dam_u8, mode="L"),
        "glyph_mask.png": Image.fromarray((np.clip(r["target_mask"], 0, 1) * 255).astype(np.uint8), mode="L"),
        "damage_mask_2d.png": Image.fromarray((np.clip(a2d, 0, 1) * 255).astype(np.uint8), mode="L"),
        "damage_mask_3d.png": Image.fromarray((np.clip(a3d, 0, 1) * 255).astype(np.uint8), mode="L"),
        "damage_mask_2d_cond.png": Image.fromarray((np.clip(a2d, 0, 1) * 255).astype(np.uint8), mode="L"),
        "preserve_mask.png": Image.fromarray((np.clip(1.0 - a2d, 0, 1) * 255).astype(np.uint8), mode="L"),
        "depth_valid_mask.png": Image.fromarray(np.full((size, size), 255, dtype=np.uint8), mode="L"),
        "normal.png": Image.fromarray(normal_u8, mode="RGB"),
    }
    return {"files": files, "raking": raking, "H_clean": r["clean_h"],
            "H_damaged": r["damaged_h"], "metadata": meta}
