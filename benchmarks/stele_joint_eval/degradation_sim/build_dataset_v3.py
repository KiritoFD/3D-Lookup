"""Build the full 32k V3 Fracture-Floor Stele Damage dataset (CPU multiprocessing).

Default: 32,000 samples (25,600 train / 3,200 val / 3,200 test; 75% 128x128, 25% 256x256).
  - Lighter, calibrated 3-tier vis_loss bands:
      none: 0% | light: 4-15% (~9%) | medium: 18-32% (~23%) | severe: 40-58% (~45%, cap <= 0.58)
  - Quotas: intact 5% / light 30% / medium 35% / severe 30%
  - Scenarios: A (pure-2D rubbing_artifact, depth=0), B (shallow erosion),
               C (3D spalling), D (brittle crack), E (composite spalling+crack/erosion)
  - Strong off-center character crop perturbation (±27px @ 128) + spatial damage bias
    (corner / edge / spot / diagonal / uniform).
  - Split strictly grouped by font family (no font leakage across train/val/test).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .build_dataset import load_charset
from .simulator_v3 import (
    FONT_SPLITS,
    FONTS,
    REAL_PAGES,
    font_has_glyph,
    generate_sample_v3,
    load_or_build_psd,
)

_W = {}


def _seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:8]
    return int(h, 16) % (2 ** 31 - 1)


def _init_worker(psd_b: np.ndarray, psd_p: np.ndarray, out_root: str,
                 font_charsets: dict[str, list[str]]):
    cv2.setNumThreads(1)
    _W["psd"] = (psd_b, psd_p)
    _W["out_root"] = Path(out_root)
    _W["font_charsets"] = font_charsets


def _save_sample(out_root: Path, sample: dict) -> Path:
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


def _run_task(task: dict) -> dict:
    fchars = _W["font_charsets"][task["font"]]
    sample = generate_sample_v3(
        sample_id=task["sample_id"],
        char=task["char"],
        font=task["font"],
        split=task["split"],
        size=task["size"],
        seed=task["seed"],
        psd=_W["psd"],
        tier=task["tier"],
        scenario=task["scenario"],
        neighbor_chars=fchars,
        calibrate_tier=True,
        stroke_weight_frac=task.get("stroke_weight_frac"),
    )
    sample["metadata"]["requested_font"] = task["font"]
    _save_sample(_W["out_root"], sample)
    return sample["metadata"]


def _assign_tiers_and_scenarios(n: int, seed: int) -> list[tuple[str, str]]:
    """Global quotas: intact 5% / light 30% / medium 35% / severe 30%.
    Scenarios over damaged: A (pure-2D) 18%, B (shallow) 17%, C (spalling) 30%,
                            D (crack) 12%, E (composite) 23%.
    """
    rng = random.Random(seed)
    n_intact = int(round(0.05 * n))
    n_light = int(round(0.30 * n))
    n_med = int(round(0.35 * n))
    n_sev = n - n_intact - n_light - n_med
    tiers = ["light"] * n_light + ["medium"] * n_med + ["severe"] * n_sev
    rng.shuffle(tiers)
    n_dmg = len(tiers)
    sc_weights = [("A", 0.18), ("B", 0.17), ("C", 0.30), ("D", 0.12), ("E", 0.23)]
    scens = []
    for k, w in sc_weights[:-1]:
        scens.extend([k] * int(round(w * n_dmg)))
    scens.extend([sc_weights[-1][0]] * (n_dmg - len(scens)))
    rng.shuffle(scens)
    out = [("none", "intact")] * n_intact
    for t, sc in zip(tiers, scens):
        # Cracks (D) naturally stay light/medium
        if sc == "D" and t == "severe":
            t = "medium"
        out.append((t, sc))
    rng.shuffle(out)
    return out


def make_contact_sheet(root: Path, rows: list[dict], out_path: Path):
    picks = []
    for target in [("none",), ("light", "A"), ("light", "C"), ("light", "D"),
                   ("medium", "B"), ("medium", "C"), ("medium", "E"),
                   ("severe", "A"), ("severe", "C"), ("severe", "E")]:
        for r in rows:
            if r["resolution"] != 128:
                continue
            if len(target) == 1 and r["damage_bin"] == "none":
                picks.append(r); break
            if len(target) == 2 and r["damage_bin"] == target[0] and r["condition_scenario"] == target[1]:
                picks.append(r); break
    if not picks:
        return
    cols = [("clean.png", "clean"), ("damaged.png", "damaged"), ("damage_mask_2d.png", "mask_2d"),
            ("damage_mask_3d.png", "mask_3d"), ("normal.png", "normal"), ("raking_light/az000.png", "raking")]
    sz = 144
    sheet = Image.new("RGB", (len(cols) * sz, len(picks) * (sz + 20) + 20), (16, 18, 22))
    dr = ImageDraw.Draw(sheet)
    for ci, (_, lbl) in enumerate(cols):
        dr.text((ci * sz + 4, 3), lbl, fill=(255, 232, 130))
    for ri, r in enumerate(picks):
        d = root / "samples" / r["split"] / r["sample_id"]
        y = 20 + ri * (sz + 20)
        for ci, (fn, _) in enumerate(cols):
            im = Image.open(d / fn).convert("RGB").resize((sz - 4, sz - 4), Image.Resampling.NEAREST)
            sheet.paste(im, (ci * sz + 2, y))
        bb = r["layout"]["target_bbox_xyxy"]
        cx, cy = (bb[0] + bb[2]) // 2, (bb[1] + bb[3]) // 2
        lm = r["generator_params"].get("loc_mode", "-")
        dr.text((4, y + sz - 2),
                f"{r['sample_id']} {r['damage_bin']} sc={r['condition_scenario']} loc={lm} c=({cx},{cy}) "
                f"vis={r['severity']['effective_stroke_loss_ratio']:.2f} rd={r['geometry']['residual_depth_ratio']:.2f}",
                fill=(235, 235, 235))
    sheet.save(out_path, quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--total", type=int, default=32000)
    ap.add_argument("--frac-256", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--psd-npz", default="")
    ap.add_argument("--font", default="simkai", help="Comma-separated fonts override (default: simkai sw~1)")
    ap.add_argument("--sw-min", type=float, default=0.006)
    ap.add_argument("--sw-max", type=float, default=0.014)
    args = ap.parse_args()

    t0 = time.time()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    psd_npz = args.psd_npz if args.psd_npz and Path(args.psd_npz).exists() else None
    psd_b, psd_p = load_or_build_psd(psd_npz, REAL_PAGES)
    print(f"Loaded real-stele PSD (len={len(psd_b)})", flush=True)

    req_fonts = [x.strip() for x in args.font.split(",") if x.strip()] if args.font else None
    charset = load_charset()
    font_charsets = {}
    for fname, fpath in FONTS.items():
        if req_fonts and fname not in req_fonts:
            continue
        if Path(fpath).exists():
            ok = [ch for ch in charset if font_has_glyph(fpath, ch)]
            font_charsets[fname] = ok if ok else list("觀佛三昧海經如來福德諸天眾生昔說法菩薩善業無量")
            print(f"  font {fname}: {len(ok)}/{len(charset)} glyphs supported", flush=True)

    n_train = int(round(args.total * 0.80))
    n_val = int(round(args.total * 0.10))
    n_test = args.total - n_train - n_val
    split_counts = {"train": n_train, "val": n_val, "test": n_test}

    tasks = []
    gid = 0
    for split, n in split_counts.items():
        pairs = _assign_tiers_and_scenarios(n, _seed(args.seed, split, "assign"))
        rng = random.Random(_seed(args.seed, split, "layout"))
        n256 = int(round(args.frac_256 * n))
        res_list = [256] * n256 + [128] * (n - n256)
        rng.shuffle(res_list)
        fonts = [f for f in (req_fonts or FONT_SPLITS[split]) if f in font_charsets]
        for i, ((tier, scen), sz) in enumerate(zip(pairs, res_list)):
            font = fonts[i % len(fonts)]
            fchars = font_charsets[font]
            ch = fchars[rng.randrange(len(fchars))]
            sw_frac = rng.uniform(args.sw_min, args.sw_max)
            tasks.append({
                "sample_id": f"{split}_{i:06d}",
                "char": ch,
                "font": font,
                "split": split,
                "size": sz,
                "tier": tier,
                "scenario": scen,
                "seed": _seed(args.seed, split, gid, i),
                "stroke_weight_frac": sw_frac,
            })
            gid += 1

    print(f"Building {len(tasks)} V3 fracture-floor samples -> {out_root} (workers={args.workers})", flush=True)
    ctx = mp.get_context("fork")
    by_split = {"train": [], "val": [], "test": []}
    with ctx.Pool(args.workers, initializer=_init_worker, initargs=(psd_b, psd_p, str(out_root), font_charsets)) as pool:
        done = 0
        for meta in pool.imap_unordered(_run_task, tasks, chunksize=16):
            by_split[meta["split"]].append(meta)
            done += 1
            if done % 1000 == 0 or done == len(tasks):
                el = time.time() - t0
                rate = done / max(1e-6, el)
                eta = (len(tasks) - done) / max(1e-6, rate)
                print(f"  {done}/{len(tasks)} ({rate:.1f} items/s, elapsed={el:.0f}s, eta={eta:.0f}s)", flush=True)

    all_rows = []
    for split in ("train", "val", "test"):
        rs = sorted(by_split[split], key=lambda r: r["sample_id"])
        p = out_root / f"index_{split}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        all_rows.extend(rs)

    # Stats summary
    tier_stats = {}
    for t in ("none", "light", "medium", "severe"):
        vals = [r["severity"]["effective_stroke_loss_ratio"] for r in all_rows if r["damage_bin"] == t]
        tier_stats[t] = {
            "count": len(vals),
            "vis_mean": round(float(np.mean(vals)), 4) if vals else 0.0,
            "vis_p95": round(float(np.percentile(vals, 95)), 4) if vals else 0.0,
            "vis_max": round(float(np.max(vals)), 4) if vals else 0.0,
        }
    offsets = []
    for r in all_rows:
        sz = float(r["resolution"])
        bb = r["layout"]["target_bbox_xyxy"]
        offsets.append(float(np.hypot(0.5 * (bb[0] + bb[2]) - sz * 0.5,
                                      0.5 * (bb[1] + bb[3]) - sz * 0.5) * (128.0 / sz)))
    summary = {
        "generator_version": "v3_fracture_floor",
        "total": len(all_rows),
        "splits": {s: len(by_split[s]) for s in ("train", "val", "test")},
        "resolutions": dict(Counter(r["resolution"] for r in all_rows)),
        "tiers": tier_stats,
        "scenarios": dict(Counter(r["condition_scenario"] for r in all_rows)),
        "textures": dict(Counter(r["generator_params"].get("texture", "none") for r in all_rows)),
        "loc_modes": dict(Counter(r["generator_params"].get("loc_mode", "none") for r in all_rows)),
        "char_offset_px_at128_mean": round(float(np.mean(offsets)), 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    make_contact_sheet(out_root, by_split["val"], out_root / "v3_samples_contact.jpg")
    print("V3 DATASET DONE:\n" + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
