"""Zero-leak full FPHDR real rubbing bank (excludes real490, no per-page quota).

Stores only a compact metadata index on disk (~15 MB) and preloads the 1,174 grayscale
pages into RAM (~2.1 GiB) so `sample_batch` runs in <2 ms with zero disk I/O and
supplies a TRUE wide neighborhood `context` crop.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from .common import ROOT, digest, dump, read

cv2.setNumThreads(1)

FPHDR_ROOT = Path("/root/Downloads/FPHDR_ACL2025/FPHDR")
REAL490_INPUTS = Path("/root/bagel_exp/fphdr_ours_1223/real490/inputs.json")
BANK_DIR = ROOT / "real_full_fphdr"
FORMAT = "fphdr-full-excl490-v1"

SPLIT_NAMES = ("train", "val", "test")
SPLIT_TO_ID = {s: i for i, s in enumerate(SPLIT_NAMES)}
KIND_NAMES = ("intact", "partial", "severe")
KIND_TO_ID = {k: i for i, k in enumerate(KIND_NAMES)}
GRADE_TO_KIND = {
    None: "intact",
    "None": "intact",
    "light": "partial",
    "medium": "partial",
    "severe": "severe",
}


def build(
    fphdr_root: Path = FPHDR_ROOT,
    real490_inputs: Path = REAL490_INPUTS,
    out_dir: Path = BANK_DIR,
    val_vols: tuple[str, ...] = ("2",),
    test_vols: tuple[str, ...] = ("21",),
) -> dict:
    labels_dir = fphdr_root / "labels"
    images_dir = fphdr_root / "images"
    if not labels_dir.is_dir() or not images_dir.is_dir():
        raise FileNotFoundError(f"missing FPHDR dirs under {fphdr_root}")

    excluded_pages = {x["page_id"] for x in read(real490_inputs)}
    if len(excluded_pages) != 490:
        raise ValueError(f"expected 490 excluded pages, got {len(excluded_pages)}")

    pages: list[dict] = []
    page_idx_rows: list[int] = []
    cx_rows: list[int] = []
    cy_rows: list[int] = []
    side_rows: list[int] = []
    kind_rows: list[int] = []
    split_rows: list[int] = []
    stats = Counter()
    page_counts = Counter()
    inverted_pages: list[str] = []
    kept_stems: set[str] = set()

    for label_path in sorted(labels_dir.glob("*.json")):
        stem = label_path.stem
        if stem in excluded_pages:
            continue
        img_path = images_dir / f"{stem}.jpg"
        if not img_path.exists():
            continue
        data = read(label_path)
        vol = stem.split("_")[1] if "_" in stem else ""
        if vol in val_vols:
            split = "val"
        elif vol in test_vols:
            split = "test"
        else:
            split = "train"

        w = int(data["width"])
        h = int(data["height"])
        pidx = len(pages)
        pages.append({"stem": stem, "path": str(img_path), "width": w, "height": h, "split": split})
        kept_stems.add(stem)
        page_counts[split] += 1

        sid = SPLIT_TO_ID[split]
        for c in data.get("chars", []):
            x, y, bw, bh = (round(float(c[k])) for k in ("x", "y", "w", "h"))
            if (
                min(bw, bh) < 14
                or min(x, y) < 0
                or x + bw > w
                or y + bh > h
                or not (0.45 <= bw / max(1, bh) <= 2.2)
            ):
                continue
            kind = GRADE_TO_KIND.get(c.get("grade"))
            if kind is None:
                continue
            cx = x + bw // 2
            cy = y + bh // 2
            side = max(24, round(max(bw, bh) / 0.68))
            page_idx_rows.append(pidx)
            cx_rows.append(cx)
            cy_rows.append(cy)
            side_rows.append(side)
            kind_rows.append(KIND_TO_ID[kind])
            split_rows.append(sid)
            stats[f"{split}/{kind}"] += 1

    # Hard zero-leak assertion against real490
    overlap = kept_stems & excluded_pages
    if overlap:
        raise AssertionError(f"LEAK detected with real490: {len(overlap)} pages")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Sample polarity check across 40 kept pages
    step = max(1, len(pages) // 40)
    meds = []
    for p in pages[::step]:
        im = cv2.imread(p["path"], cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise IOError(p["path"])
        med = float(np.median(im))
        meds.append(med)
        if med > 140.0:
            inverted_pages.append(p["stem"])

    np.savez_compressed(
        out_dir / "index.npz",
        page_idx=np.asarray(page_idx_rows, dtype=np.int32),
        cx=np.asarray(cx_rows, dtype=np.int16),
        cy=np.asarray(cy_rows, dtype=np.int16),
        side=np.asarray(side_rows, dtype=np.int16),
        kind=np.asarray(kind_rows, dtype=np.uint8),
        split=np.asarray(split_rows, dtype=np.uint8),
    )
    dump(out_dir / "pages.json", pages)
    manifest = {
        "version": FORMAT,
        "source": str(fphdr_root),
        "excluded_source": str(real490_inputs),
        "excluded_pages_count": len(excluded_pages),
        "excluded_sha": digest(real490_inputs),
        "real490_overlap": len(overlap),
        "val_vols": list(val_vols),
        "test_vols": list(test_vols),
        "page_counts": dict(page_counts),
        "total_chars": len(page_idx_rows),
        "stats": dict(sorted(stats.items())),
        "polarity_sample_medians_p10_p50_p90": [
            round(float(x), 1) for x in np.percentile(meds, [10, 50, 90])
        ],
        "polarity_inverted_sample": inverted_pages,
        "index_sha": digest(out_dir / "index.npz"),
    }
    dump(out_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)
    return manifest


def _crop_patch(img: np.ndarray, cx: int, cy: int, side: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    half = side // 2
    x, y = cx - half, cy - half
    h, w = img.shape
    cut = img[max(0, y) : min(h, y + side), max(0, x) : min(w, x + side)]
    top = max(0, -y)
    bot = max(0, y + side - h)
    left = max(0, -x)
    right = max(0, x + side - w)
    if top or bot or left or right:
        full = cv2.copyMakeBorder(cut, top, bot, left, right, cv2.BORDER_REFLECT_101)
        valid = cv2.copyMakeBorder(
            np.full(cut.shape, 255, dtype=np.uint8),
            top,
            bot,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=0,
        )
    else:
        full = cut
        valid = None
    interp = cv2.INTER_AREA if full.shape[0] > out_size else cv2.INTER_CUBIC
    img_out = cv2.resize(full, (out_size, out_size), interpolation=interp)
    if valid is None:
        val_out = np.full((out_size, out_size), 255, dtype=np.uint8)
    else:
        val_out = cv2.resize(valid, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
    return img_out, val_out


class RealFullBank:
    """In-RAM FPHDR page bank serving fast zero-disk-I/O character + wide-context crops."""

    def __init__(self, folder: Path = BANK_DIR, preload: bool = True):
        self.path = Path(folder)
        self.manifest = read(self.path / "manifest.json")
        if self.manifest.get("version") != FORMAT:
            raise ValueError(f"unexpected real bank format: {self.manifest.get('version')}")
        if self.manifest.get("real490_overlap", 1) != 0:
            raise ValueError("real490 overlap must be 0")
        self.pages = read(self.path / "pages.json")
        npz = np.load(self.path / "index.npz")
        self.page_idx = npz["page_idx"]
        self.cx = npz["cx"]
        self.cy = npz["cy"]
        self.side = npz["side"]
        self.kind = npz["kind"]
        self.split = npz["split"]

        self.choices = {
            s: np.flatnonzero(self.split == i) for i, s in enumerate(SPLIT_NAMES)
        }
        # Also track per-split damage kinds for balanced sampling if desired
        self.kind_choices = {
            (s, k): np.flatnonzero((self.split == si) & (self.kind == ki))
            for si, s in enumerate(SPLIT_NAMES)
            for ki, k in enumerate(KIND_NAMES)
        }
        self._images: list[np.ndarray | None] = [None] * len(self.pages)
        if preload:
            for i, p in enumerate(self.pages):
                im = cv2.imread(p["path"], cv2.IMREAD_GRAYSCALE)
                if im is None:
                    raise IOError(p["path"])
                self._images[i] = im

    def _get_page(self, pidx: int) -> np.ndarray:
        im = self._images[pidx]
        if im is None:
            im = cv2.imread(self.pages[pidx]["path"], cv2.IMREAD_GRAYSCALE)
            if im is None:
                raise IOError(self.pages[pidx]["path"])
            self._images[pidx] = im
        return im

    def sample_batch(
        self,
        split: str,
        seed: int,
        batch: int,
        size: int,
        device: torch.device,
        balanced_kinds: bool = False,
    ):
        rng = np.random.default_rng(seed)
        if balanced_kinds and split == "train":
            # Cap oversampling strictly <= 3x of natural FPHDR distribution
            # (natural: intact 80.26%, partial 17.35%, severe 2.39% -> 0.52x / 2.94x / 2.93x)
            probs = {"intact": 0.42, "partial": 0.51, "severe": 0.07}
            picked = []
            ks = rng.choice(KIND_NAMES, size=batch, p=[probs[k] for k in KIND_NAMES])
            for k in ks:
                pool = self.kind_choices[(split, str(k))]
                picked.append(int(pool[rng.integers(len(pool))]))
            ids = np.asarray(picked, dtype=np.int64)
        else:
            pool = self.choices[split]
            ids = rng.choice(pool, batch, replace=batch > len(pool))

        ctx_size = size // 4
        imgs = np.empty((batch, 1, size, size), dtype=np.uint8)
        vals = np.empty((batch, 1, size, size), dtype=np.uint8)
        ctxs = np.empty((batch, 1, ctx_size, ctx_size), dtype=np.uint8)
        for bi, idx in enumerate(ids):
            im = self._get_page(int(self.page_idx[idx]))
            cx = int(self.cx[idx])
            cy = int(self.cy[idx])
            side = int(self.side[idx])
            crop_im, crop_val = _crop_patch(im, cx, cy, side, size)
            ctx_im, _ = _crop_patch(im, cx, cy, side * 3, ctx_size)
            imgs[bi, 0] = crop_im
            vals[bi, 0] = crop_val
            ctxs[bi, 0] = ctx_im

        t_img = torch.from_numpy(imgs).to(device=device, dtype=torch.float32) / 255.0
        t_val = torch.from_numpy(vals).to(device=device, dtype=torch.float32) / 255.0
        t_ctx = torch.from_numpy(ctxs).to(device=device, dtype=torch.float32) / 255.0
        return t_img, t_val, t_ctx, ids.tolist()

    def sample_parent_batch(
        self,
        split: str,
        seed: int,
        batch: int,
        parent_size: int = 384,
        roi_size: int = 256,
        device: torch.device = torch.device("cpu"),
        balanced_kinds: bool = False,
        kinds: tuple[str, ...] | None = None,
    ):
        """Sample full `parent_size` (e.g. 384) real crops for halo-safe R1s re-rendering.

        Returns `(parent_img, parent_valid, roi_img, roi_valid, context, ids)` where the
        central `roi_size` slice of `parent_img` matches `roi_img` pixel-for-pixel.
        """
        rng = np.random.default_rng(seed)
        if kinds is not None:
            pools = np.concatenate([self.kind_choices[(split, k)] for k in kinds])
            ids = rng.choice(pools, batch, replace=batch > len(pools))
        elif balanced_kinds and split == "train":
            # Cap oversampling strictly <= 3x of natural FPHDR distribution (0.52x / 2.94x / 2.93x)
            probs = {"intact": 0.42, "partial": 0.51, "severe": 0.07}
            picked = []
            ks = rng.choice(KIND_NAMES, size=batch, p=[probs[k] for k in KIND_NAMES])
            for k in ks:
                pool = self.kind_choices[(split, str(k))]
                picked.append(int(pool[rng.integers(len(pool))]))
            ids = np.asarray(picked, dtype=np.int64)
        else:
            pool = self.choices[split]
            ids = rng.choice(pool, batch, replace=batch > len(pool))

        ctx_size = roi_size // 4
        a = (parent_size - roi_size) // 2
        p_imgs = np.empty((batch, 1, parent_size, parent_size), dtype=np.uint8)
        p_vals = np.empty((batch, 1, parent_size, parent_size), dtype=np.uint8)
        ctxs = np.empty((batch, 1, ctx_size, ctx_size), dtype=np.uint8)
        for bi, idx in enumerate(ids):
            im = self._get_page(int(self.page_idx[idx]))
            cx = int(self.cx[idx])
            cy = int(self.cy[idx])
            side = int(self.side[idx])
            # Scale parent side proportionally so central roi_size covers exact `side`!
            p_side = max(side + 4, round(side * parent_size / roi_size))
            crop_im, crop_val = _crop_patch(im, cx, cy, p_side, parent_size)
            ctx_im, _ = _crop_patch(im, cx, cy, side * 3, ctx_size)
            p_imgs[bi, 0] = crop_im
            p_vals[bi, 0] = crop_val
            ctxs[bi, 0] = ctx_im

        t_pimg = torch.from_numpy(p_imgs).to(device=device, dtype=torch.float32) / 255.0
        t_pval = torch.from_numpy(p_vals).to(device=device, dtype=torch.float32) / 255.0
        t_ctx = torch.from_numpy(ctxs).to(device=device, dtype=torch.float32) / 255.0
        t_roi = t_pimg[..., a : a + roi_size, a : a + roi_size]
        t_rval = t_pval[..., a : a + roi_size, a : a + roi_size]
        return t_pimg, t_pval, t_roi, t_rval, t_ctx, ids.tolist()

    def sample_native_patch_batch(
        self,
        split: str,
        seed: int,
        batch: int,
        parent_size: int = 608,
        roi_size: int = 512,
        device: torch.device = torch.device("cpu"),
        balanced_kinds: bool = False,
        kinds: tuple[str, ...] | None = None,
        jitter_frac: float = 0.35,
    ):
        """Sample TRUE 1:1 native-resolution page patches (no character upscaling).

        Anchor chars follow the <=3x capped damage ratios on train:
          intact 0.42 / partial 0.51 / severe 0.07 (0.52x / 2.94x / 2.93x natural).
        Each crop center is jittered around the anchor char and clamped inward so the
        central `roi_size` window stays fully inside the real page whenever possible.
        """
        rng = np.random.default_rng(seed)
        if kinds is not None:
            pools = np.concatenate([self.kind_choices[(split, k)] for k in kinds])
            ids = rng.choice(pools, batch, replace=batch > len(pools))
        elif balanced_kinds and split == "train":
            probs = {"intact": 0.42, "partial": 0.51, "severe": 0.07}
            picked = []
            ks = rng.choice(KIND_NAMES, size=batch, p=[probs[k] for k in KIND_NAMES])
            for k in ks:
                pool = self.kind_choices[(split, str(k))]
                picked.append(int(pool[rng.integers(len(pool))]))
            ids = np.asarray(picked, dtype=np.int64)
        else:
            pool = self.choices[split]
            ids = rng.choice(pool, batch, replace=batch > len(pool))

        ctx_size = roi_size // 4
        a = (parent_size - roi_size) // 2
        r_half = roi_size // 2
        p_half = parent_size // 2
        jit_lim = max(0, int(round(roi_size * jitter_frac)))
        p_imgs = np.empty((batch, 1, parent_size, parent_size), dtype=np.uint8)
        p_vals = np.empty((batch, 1, parent_size, parent_size), dtype=np.uint8)
        ctxs = np.empty((batch, 1, ctx_size, ctx_size), dtype=np.uint8)
        for bi, idx in enumerate(ids):
            im = self._get_page(int(self.page_idx[idx]))
            ph, pw = im.shape
            ax = int(self.cx[idx])
            ay = int(self.cy[idx])
            jx = int(rng.integers(-jit_lim, jit_lim + 1)) if jit_lim > 0 else 0
            jy = int(rng.integers(-jit_lim, jit_lim + 1)) if jit_lim > 0 else 0
            cx = ax + jx
            cy = ay + jy
            # Clamp inward when page is larger than parent_size, keeping anchor inside ROI.
            if pw >= parent_size:
                lo_x = max(p_half, ax - r_half + 32)
                hi_x = min(pw - p_half, ax + r_half - 32)
                if lo_x <= hi_x:
                    cx = int(np.clip(cx, lo_x, hi_x))
                else:
                    cx = int(np.clip(cx, p_half, pw - p_half))
            elif pw >= roi_size:
                cx = int(np.clip(cx, r_half, pw - r_half))
            if ph >= parent_size:
                lo_y = max(p_half, ay - r_half + 32)
                hi_y = min(ph - p_half, ay + r_half - 32)
                if lo_y <= hi_y:
                    cy = int(np.clip(cy, lo_y, hi_y))
                else:
                    cy = int(np.clip(cy, p_half, ph - p_half))
            elif ph >= roi_size:
                cy = int(np.clip(cy, r_half, ph - r_half))
            crop_im, crop_val = _crop_patch(im, cx, cy, parent_size, parent_size)
            ctx_im, _ = _crop_patch(im, cx, cy, min(max(pw, ph), parent_size * 2), ctx_size)
            p_imgs[bi, 0] = crop_im
            p_vals[bi, 0] = crop_val
            ctxs[bi, 0] = ctx_im

        t_pimg = torch.from_numpy(p_imgs).to(device=device, dtype=torch.float32) / 255.0
        t_pval = torch.from_numpy(p_vals).to(device=device, dtype=torch.float32) / 255.0
        t_ctx = torch.from_numpy(ctxs).to(device=device, dtype=torch.float32) / 255.0
        t_roi = t_pimg[..., a : a + roi_size, a : a + roi_size]
        t_rval = t_pval[..., a : a + roi_size, a : a + roi_size]
        return t_pimg, t_pval, t_roi, t_rval, t_ctx, ids.tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BANK_DIR)
    args = ap.parse_args()
    build(out_dir=args.out)
