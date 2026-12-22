"""Extract reusable real-damage / real-texture feature libraries for the simulator.

Sources (used ONLY as feature/shape/texture donors, not copied as target glyphs):
  - FS159 / FS138 real stele rubbings: blank-stone B patches, bright-stroke W patches,
    glyph-free chalk/damage texture patches.
  - HDR28K zips: real damage mask shapes (character removal / ink erosion / paper holes)
    plus degradation statistics (contrast/erosion/hole brightness) for calibration.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_fill_holes

sys.path.insert(0, "/root/Test")
from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8  # noqa: E402

HDR_ROOT = Path("/root/Test/dataset/HDR28K")
HDR_ZIPS = {
    "character_missing": "character_missing.zip",
    "ink_erosion": "ink_erosion.zip",
    "paper_damage": "paper_damage.zip",
}
STELE_PAGES = {
    "FS159": "/root/Test/UniHIR/examples/FS_12_159_2.jpg",
    "FS138": "/root/Test/UniHIR/examples/FS_12_138_2.jpg",
}


def _source_group(stem: str) -> str:
    base = re.sub(r"_degrade\d+$", "", stem)
    return "_".join(base.split("_")[:4])


def _hash_split(group_id: str, hdr_split: str) -> str:
    if hdr_split == "test":
        return "test"
    h = int(hashlib.md5(group_id.encode()).hexdigest()[:8], 16)
    return "val" if h % 10 == 0 else "train"


def extract_stele_patches(out_root: Path, seed: int = 42) -> dict:
    """Extract B (blank stone), W (bright stroke) and chalk/damage texture patches."""
    rng = random.Random(seed)
    idx_rows = []
    counts = defaultdict(lambda: defaultdict(int))
    for page_id, path in STELE_PAGES.items():
        g = locate_grid_v8(path, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        mats = g["materials"]
        img = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
        H, W = img.shape
        bs, ci, cd, op = mats["blank_stone"], mats["carved_ink"], mats["chalk_damage"], mats["outer_paper"]

        def scan(kind: str, S: int, cond, stride: int = 8, max_patches: int = 300):
            cands = []
            for y in range(0, H - S + 1, stride):
                for x in range(0, W - S + 1, stride):
                    if cond(x, y):
                        cands.append((x, y))
            rng.shuffle(cands)
            cands = cands[:max_patches]
            d = out_root / "stele_patches" / kind
            d.mkdir(parents=True, exist_ok=True)
            for i, (x, y) in enumerate(cands):
                patch = img[y:y + S, x:x + S]
                fn = f"{page_id}_{kind}_{i:04d}.png"
                Image.fromarray(patch, mode="L").save(d / fn)
                # texture sources: train = FS159; FS138 split by spatial group hash for val/test
                if page_id == "FS159":
                    split = "train"
                else:
                    split = "val" if int(hashlib.md5(f"{page_id}_{kind}_{x}_{y}".encode()).hexdigest()[:8], 16) % 2 == 0 else "test"
                group_id = f"{page_id}:{kind}:{x//128}:{y//128}"
                idx_rows.append({"kind": kind, "page_id": page_id, "path": f"stele_patches/{kind}/{fn}",
                                 "bbox": [x, y, x + S, y + S], "size": S, "split": split, "group_id": group_id})
                counts[kind][split] += 1
            print(f"[stele] {page_id} {kind} S={S}: {len(cands)} patches", flush=True)

        scan("B", 32, lambda x, y: bs[y:y + 32, x:x + 32].mean() > 0.85 and ci[y:y + 32, x:x + 32].mean() < 0.02
             and cd[y:y + 32, x:x + 32].mean() < 0.02 and op[y:y + 32, x:x + 32].mean() < 0.02, max_patches=160)
        scan("W", 24, lambda x, y: ci[y:y + 24, x:x + 24].mean() > 0.65 and cd[y:y + 24, x:x + 24].mean() < 0.03, max_patches=220)
        scan("chalk", 48, lambda x, y: cd[y:y + 48, x:x + 48].mean() > 0.45 and ci[y:y + 48, x:x + 48].mean() < 0.05, max_patches=180)
        scan("speckle", 48, lambda x, y: mats["loc_std"][y:y + 48, x:x + 48].mean() > 35 and ci[y:y + 48, x:x + 48].mean() < 0.08
             and cd[y:y + 48, x:x + 48].mean() < 0.35, max_patches=120)
    with open(out_root / "stele_patches_index.jsonl", "w", encoding="utf-8") as f:
        for r in idx_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"counts": {k: dict(v) for k, v in counts.items()}, "total": len(idx_rows)}


def extract_hdr_masks(out_root: Path, train_per_type: int = 300, test_per_type: int = 80,
                      max_components: int = 3, seed: int = 42) -> dict:
    """Extract connected-component damage mask shapes A (128x128 soft masks) from HDR28K."""
    rng = random.Random(seed)
    rows = []
    counts = defaultdict(lambda: defaultdict(int))
    stats = {}
    for deg_type, zname in HDR_ZIPS.items():
        zf = zipfile.ZipFile(HDR_ROOT / zname)
        names = [n for n in zf.namelist() if n.endswith(".png")]
        orig = {"train": [], "test": []}
        for n in names:
            if "/original_images/" in n:
                orig["train" if "/train/" in n else "test"].append(n)
        sel = []
        for split, want in (("train", train_per_type), ("test", test_per_type)):
            pool = sorted(orig[split]); rng.shuffle(pool)
            sel.extend((split, n) for n in pool[:want])
        d = out_root / "hdr_masks" / deg_type
        d.mkdir(parents=True, exist_ok=True)
        # stats accumulators
        acc = defaultdict(list)
        for split, orig_name in sel:
            stem = Path(orig_name).stem
            prefix = "/".join(orig_name.split("/")[:-2])
            # mask path
            mpath = None
            suffix = None
            for suf in ("char", "para"):
                cand = f"{prefix}/char_mask_images/{stem}_char_mask_{suf}.png"
                if cand in set(names):
                    mpath = cand; suffix = suf; break
            if mpath is None:
                continue
            mask = np.asarray(Image.open(io.BytesIO(zf.read(mpath))).convert("L"), dtype=np.uint8)
            # optionally compute degradation statistics from a subset
            if len(acc["mask_frac"]) < 40:
                try:
                    o = np.asarray(Image.open(io.BytesIO(zf.read(f"{prefix}/original_images/{stem}.png"))).convert("L"), dtype=np.float32)
                    g = np.asarray(Image.open(io.BytesIO(zf.read(f"{prefix}/degraded_images/{stem}.png"))).convert("L"), dtype=np.float32)
                    m = mask > 127
                    if m.any():
                        d_abs = np.abs(o - g)
                        acc["mask_frac"].append(float(m.mean()))
                        acc["diff_in_mask"].append(float(d_abs[m].mean() / 255.0))
                        acc["orig_mean_in_mask"].append(float(o[m].mean() / 255.0))
                        acc["deg_mean_in_mask"].append(float(g[m].mean() / 255.0))
                        acc["orig_std_in_mask"].append(float(o[m].std() / 255.0))
                        acc["deg_std_in_mask"].append(float(g[m].std() / 255.0))
                        # edge contrast ratio (ink vs paper) inside mask
                        ink = o[m] < 100
                        if ink.any() and (~ink).any():
                            c_clean = float(o[m][~ink].mean() - o[m][ink].mean())
                            # degraded contrast using same ink locations
                            c_deg = float(g[m][~ink].mean() - g[m][ink].mean())
                            acc["contrast_ratio"].append(c_deg / max(1.0, c_clean))
                except KeyError:
                    pass
            binm = (mask > 127).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(binm, 8)
            comps = []
            for i in range(1, n):
                x, y, w, h, area = [int(v) for v in st[i]]
                if area >= 80 and area <= 0.55 * 512 * 512:
                    comps.append((area, x, y, w, h, i))
            comps.sort(key=lambda t: -t[0])
            group_id = _source_group(stem)
            split_final = _hash_split(group_id, split)
            for ci, (area, x, y, w, h, lab_id) in enumerate(comps[:max_components]):
                pad = 8
                x0, y0 = max(0, x - pad), max(0, y - pad)
                x1, y1 = min(512, x + w + pad), min(512, y + h + pad)
                sub = (lab[y0:y1, x0:x1] == lab_id).astype(np.uint8) * 255
                im = Image.fromarray(sub, mode="L").resize((128, 128), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(1.2))
                fn = f"{deg_type}_{split}_{stem}_c{ci}.png"
                im.save(d / fn)
                rows.append({"kind": "hdr_mask", "degradation_type": deg_type, "path": f"hdr_masks/{deg_type}/{fn}",
                             "hdr_split": split, "split": split_final, "group_id": group_id,
                             "source_stem": stem, "component_index": ci, "bbox": [x0, y0, x1, y1],
                             "area_frac": round(area / (512 * 512), 4)})
                counts[deg_type][split_final] += 1
        stats[deg_type] = {k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4), "n": len(v)}
                           for k, v in acc.items() if v}
        zf.close()
        print(f"[hdr] {deg_type}: shapes={sum(counts[deg_type].values())} splits={dict(counts[deg_type])} stats={list(stats[deg_type])}", flush=True)
    with open(out_root / "hdr_masks_index.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_root / "hdr_degradation_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"counts": {k: dict(v) for k, v in counts.items()}, "total": len(rows), "stats": stats}


def extract_white_blotches(out_root: Path, seed: int = 42) -> dict:
    """Extract real white-blotch morphology: hull mask A + internal real texture T (including
    black residual islands), from FS159/FS138 chalk regions with low clear-stroke contamination."""
    rows = []
    stats = []
    counts = defaultdict(lambda: defaultdict(int))
    for page_id, path in STELE_PAGES.items():
        g = locate_grid_v8(path, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        mats = g["materials"]
        cd, ci = mats["chalk_damage"], mats["carved_ink"]
        img = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
        H, W = img.shape
        n, lab, st, _ = cv2.connectedComponentsWithStats((cd > 0).astype(np.uint8), 8)
        d = out_root / "white_blotch" / page_id
        d.mkdir(parents=True, exist_ok=True)
        idx = 0
        for i in range(1, n):
            x, y, w, h, area = [int(v) for v in st[i]]
            if area < 80 or area > 40000:
                continue
            comp = (lab == i).astype(np.uint8)
            # hull closes gaps/bridges and fills holes so real dark islands are included
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            hull = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, k, iterations=2)
            hull = binary_fill_holes(hull).astype(np.uint8)
            hull_area = int(hull.sum())
            if hull_area > 0.35 * H * W:
                continue
            ink_frac = float(ci[hull > 0].mean())
            if ink_frac > 0.45:
                continue  # too much clear glyph content; avoid copying real strokes
            pad = 10
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
            A = hull[y0:y1, x0:x1]
            T = img[y0:y1, x0:x1]
            if A.shape[0] < 12 or A.shape[1] < 12:
                continue
            A_soft = cv2.GaussianBlur((A * 255).astype(np.uint8), (0, 0), sigmaX=1.0, sigmaY=1.0)
            fn = f"{page_id}_wb_{idx:04d}"
            Image.fromarray(A_soft, mode="L").save(d / f"{fn}_A.png")
            Image.fromarray(T, mode="L").save(d / f"{fn}_T.png")
            # edge roughness: perimeter^2 / (4*pi*area)
            cnts, _ = cv2.findContours((A > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            per = float(sum(cv2.arcLength(c, True) for c in cnts))
            rough = (per * per) / max(1.0, 4 * math.pi * float(A.sum()))
            dark_frac = float((T[A > 0] < 100).mean()) if (A > 0).any() else 0.0
            bright_mean = float(T[A > 0].mean()) if (A > 0).any() else 0.0
            bright_std = float(T[A > 0].std()) if (A > 0).any() else 0.0
            if page_id == "FS159":
                split = "train"
            else:
                split = "val" if int(hashlib.md5(f"{page_id}:{x}:{y}".encode()).hexdigest()[:8], 16) % 2 == 0 else "test"
            group_id = f"{page_id}:wb:{x//160}:{y//160}"
            rows.append({
                "kind": "white_blotch", "page_id": page_id, "id": fn,
                "A_path": f"white_blotch/{page_id}/{fn}_A.png",
                "T_path": f"white_blotch/{page_id}/{fn}_T.png",
                "bbox": [x0, y0, x1, y1], "area": hull_area, "chalk_area": area,
                "ink_frac": round(ink_frac, 4), "dark_frac": round(dark_frac, 4),
                "bright_mean": round(bright_mean, 2), "bright_std": round(bright_std, 2),
                "edge_roughness": round(rough, 3), "split": split, "group_id": group_id,
            })
            stats.append(rows[-1])
            counts[page_id][split] += 1
            idx += 1
        print(f"[white_blotch] {page_id}: {idx} shapes", flush=True)
    with open(out_root / "white_blotch_index.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "counts": {k: dict(v) for k, v in counts.items()},
        "total": len(rows),
        "area_median": float(np.median([r["area"] for r in rows])) if rows else 0,
        "area_p90": float(np.percentile([r["area"] for r in rows], 90)) if rows else 0,
        "ink_frac_mean": round(float(np.mean([r["ink_frac"] for r in rows])), 4) if rows else 0,
        "dark_frac_mean": round(float(np.mean([r["dark_frac"] for r in rows])), 4) if rows else 0,
        "edge_roughness_mean": round(float(np.mean([r["edge_roughness"] for r in rows])), 3) if rows else 0,
        "bright_std_mean": round(float(np.mean([r["bright_std"] for r in rows])), 2) if rows else 0,
    }
    (out_root / "white_blotch_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="/root/bagel_exp/stele_degradation_sim/library")
    ap.add_argument("--hdr-train-per-type", type=int, default=300)
    ap.add_argument("--hdr-test-per-type", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out_root)
    out.mkdir(parents=True, exist_ok=True)
    s = extract_stele_patches(out, args.seed)
    wb = extract_white_blotches(out, args.seed)
    h = extract_hdr_masks(out, args.hdr_train_per_type, args.hdr_test_per_type, seed=args.seed)
    summary = {"stele": s, "white_blotch": wb, "hdr": {k: h[k] for k in ("counts", "total")}, "hdr_stats_keys": list(h["stats"])}
    (out / "library_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:4000])


if __name__ == "__main__":
    main()
