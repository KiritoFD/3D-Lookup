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

DEFAULT_DIC31K = "/root/bagel_exp/AutoHDR/ckpt/dic_31524.txt"
CORE_CHAR_SOURCES = [
    "/root/bagel_exp/gt_corrected.json",
    "/root/Test/results/demo_jobs/fed92f3822/ledger.json",
    "/root/Test/results/demo_jobs/d9b8786cb2/ledger.json",
    "/root/Test/configs/corpus/stele_corpus.jsonl",
]


def _is_cjk(ch: str, include_exta: bool = True) -> bool:
    if len(ch) != 1:
        return False
    cp = ord(ch)
    if 0x4E00 <= cp <= 0x9FFF:
        return True
    return bool(include_exta and 0x3400 <= cp <= 0x4DBF)


def load_core_stele_chars() -> list[str]:
    chars = set(load_charset())
    for fp in CORE_CHAR_SOURCES:
        p = Path(fp)
        if not p.exists():
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            chars.update(ch for ch in txt if _is_cjk(ch, include_exta=True))
        except Exception:
            pass
    return sorted(chars)


def load_expanded_charset(charset_mode: str, charset_file: str = "",
                          include_exta: bool = True) -> tuple[list[str], list[str], list[str]]:
    """Return (core_chars, basic_chars, exta_chars)."""
    core = load_core_stele_chars()
    if charset_mode == "core":
        b = [c for c in core if 0x4E00 <= ord(c) <= 0x9FFF]
        e = [c for c in core if 0x3400 <= ord(c) <= 0x4DBF]
        return core, b, e

    src = Path(charset_file) if charset_file else Path(DEFAULT_DIC31K)
    dic_chars = set()
    if src.exists():
        raw = src.read_text(encoding="utf-8", errors="ignore")
        for line in raw.splitlines():
            s = line.strip()
            if _is_cjk(s, include_exta=include_exta):
                dic_chars.add(s)
    else:
        raise FileNotFoundError(f"Charset file not found: {src}")
    dic_chars.update(core)
    basic = sorted(c for c in dic_chars if 0x4E00 <= ord(c) <= 0x9FFF)
    exta = sorted(c for c in dic_chars if 0x3400 <= ord(c) <= 0x4DBF) if include_exta else []
    return core, basic, exta


class _CycleBag:
    """Deterministic shuffled cycle sampler ensuring even coverage across all chars."""
    def __init__(self, items: list[str], seed: int):
        self.items = list(items)
        self.rng = random.Random(seed)
        self.buf: list[str] = []

    def next(self) -> str:
        if not self.buf:
            self.buf = list(self.items)
            self.rng.shuffle(self.buf)
        return self.buf.pop()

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
    sample["metadata"]["char_pool"] = task.get("char_pool", "core")
    sample["metadata"]["char_seen_in_train"] = bool(task.get("char_seen_in_train", True))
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
    """Show one representative sample per spatial loc_mode (all 12 modes + intact)."""
    loc_order = [
        "corner", "opposite_corners", "edge", "half_cliff",
        "spot", "center", "multi_spot", "diagonal",
        "strip", "ring", "neighbor_gap", "uniform",
    ]
    picks = []
    for r in rows:
        if r["damage_bin"] == "none":
            picks.append(r); break
    for lm in loc_order:
        cand = next((r for r in rows if r["damage_bin"] in ("medium", "severe", "light")
                     and r["generator_params"].get("loc_mode") == lm), None)
        if cand is not None:
            picks.append(cand)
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
        anc = r["generator_params"].get("loc_anchor", "-")
        cell = r["layout"].get("damage_loc_cell", -1)
        dr.text((4, y + sz - 2),
                f"{r['sample_id']} {r['damage_bin']} sc={r['condition_scenario']} loc={lm}({anc}) cell={cell} "
                f"c=({cx},{cy}) vis={r['severity']['effective_stroke_loss_ratio']:.2f} "
                f"pool={r.get('char_pool','-')}",
                fill=(235, 235, 235))
    sheet.save(out_path, quality=92)


def make_diversity_grid(root: Path, rows: list[dict], out_path: Path, n_rows: int = 6, n_cols: int = 10):
    """Quick visual grid of random damaged characters showing glyph & location diversity."""
    pool = [r for r in rows if r["damage_bin"] != "none"]
    if not pool:
        return
    rng = random.Random(12345)
    sample = rng.sample(pool, min(n_rows * n_cols, len(pool)))
    sz = 128
    sheet = Image.new("RGB", (n_cols * sz, n_rows * (sz + 16)), (18, 20, 24))
    dr = ImageDraw.Draw(sheet)
    for idx, r in enumerate(sample):
        rr, cc = divmod(idx, n_cols)
        d = root / "samples" / r["split"] / r["sample_id"]
        im = Image.open(d / "damaged.png").convert("RGB").resize((sz - 2, sz - 2), Image.Resampling.BILINEAR)
        x, y = cc * sz, rr * (sz + 16)
        sheet.paste(im, (x + 1, y))
        lm = r["generator_params"].get("loc_mode", "-")[:6]
        sc = r["condition_scenario"]
        dr.text((x + 3, y + sz), f"{sc}:{lm} {r['damage_bin'][0]}", fill=(225, 225, 200))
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
    ap.add_argument("--charset-mode", choices=["core", "dic31k"], default="dic31k",
                    help="'core' = legacy ~318 stele chars; 'dic31k' = full AutoHDR 31K CJK + core stele chars")
    ap.add_argument("--charset-file", default="", help="Optional override dict file (defaults to AutoHDR dic_31524.txt)")
    ap.add_argument("--no-exta", action="store_true", help="Exclude CJK Ext-A (U+3400-U+4DBF)")
    ap.add_argument("--core-frac", type=float, default=0.15, help="Fraction of train samples from core stele chars")
    ap.add_argument("--exta-frac", type=float, default=0.10, help="Fraction of train samples from Ext-A rare chars")
    ap.add_argument("--unseen-chars", type=int, default=1500,
                    help="Hold out N non-core Basic CJK chars strictly for val/test unseen-char evaluation")
    ap.add_argument("--unseen-val-frac", type=float, default=0.50,
                    help="Fraction of val/test samples drawn from held-out unseen chars")
    args = ap.parse_args()

    t0 = time.time()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    psd_npz = args.psd_npz if args.psd_npz and Path(args.psd_npz).exists() else None
    psd_b, psd_p = load_or_build_psd(psd_npz, REAL_PAGES)
    print(f"Loaded real-stele PSD (len={len(psd_b)})", flush=True)

    req_fonts = [x.strip() for x in args.font.split(",") if x.strip()] if args.font else None
    core_all, basic_all, exta_all = load_expanded_charset(
        args.charset_mode, args.charset_file, include_exta=(not args.no_exta)
    )
    print(f"Loaded charset mode={args.charset_mode}: core={len(core_all)} basic={len(basic_all)} exta={len(exta_all)}", flush=True)

    # Filter each font by real glyph support (cmap check)
    font_charsets = {}
    font_pools = {}
    for fname, fpath in FONTS.items():
        if req_fonts and fname not in req_fonts:
            continue
        if not Path(fpath).exists():
            continue
        core_ok = [ch for ch in core_all if font_has_glyph(fpath, ch)]
        basic_ok = [ch for ch in basic_all if font_has_glyph(fpath, ch)]
        exta_ok = [ch for ch in exta_all if font_has_glyph(fpath, ch)]
        if not basic_ok:
            basic_ok = core_ok or list("觀佛三昧海經如來福德諸天眾生昔說法菩薩善業無量")
        core_set = set(core_ok)
        non_core_basic = [c for c in basic_ok if c not in core_set]
        rng_split = random.Random(_seed(args.seed, "unseen_holdout", fname))
        rng_split.shuffle(non_core_basic)
        n_unseen = min(args.unseen_chars, len(non_core_basic) // 5) if args.charset_mode == "dic31k" else 0
        unseen_ok = sorted(non_core_basic[:n_unseen])
        train_basic_ok = sorted(non_core_basic[n_unseen:])
        font_charsets[fname] = sorted(set(core_ok) | set(basic_ok) | set(exta_ok))
        font_pools[fname] = {
            "core": core_ok,
            "train_basic": train_basic_ok,
            "exta": exta_ok,
            "unseen": unseen_ok,
        }
        print(f"  font {fname}: core={len(core_ok)} train_basic={len(train_basic_ok)} "
              f"exta={len(exta_ok)} unseen_holdout={len(unseen_ok)} "
              f"total={len(font_charsets[fname])}", flush=True)

    n_train = int(round(args.total * 0.80))
    n_val = int(round(args.total * 0.10))
    n_test = args.total - n_train - n_val
    split_counts = {"train": n_train, "val": n_val, "test": n_test}

    # Build deterministic cycle-bag samplers per font & pool
    bags = {}
    for fname, pools in font_pools.items():
        bags[fname] = {
            k: _CycleBag(v, _seed(args.seed, "bag", fname, k))
            for k, v in pools.items() if v
        }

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
            fb = bags[font]
            if split == "train" or "unseen" not in fb or rng.random() >= args.unseen_val_frac:
                r_p = rng.random()
                if "core" in fb and r_p < args.core_frac:
                    pool_name = "core"
                elif "exta" in fb and r_p < args.core_frac + args.exta_frac:
                    pool_name = "exta"
                elif "train_basic" in fb:
                    pool_name = "train_basic"
                else:
                    pool_name = next(iter(fb.keys()))
                seen = True
            else:
                pool_name = "unseen"
                seen = False
            ch = fb[pool_name].next()
            sw_frac = rng.uniform(args.sw_min, args.sw_max)
            tasks.append({
                "sample_id": f"{split}_{i:06d}",
                "char": ch,
                "char_pool": pool_name,
                "char_seen_in_train": seen,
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

    # Stats summary (including unique char counts & 3x3 damage spatial grid!)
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
    grid_3x3 = np.zeros((3, 3), dtype=int)
    for r in all_rows:
        sz = float(r["resolution"])
        bb = r["layout"]["target_bbox_xyxy"]
        offsets.append(float(np.hypot(0.5 * (bb[0] + bb[2]) - sz * 0.5,
                                      0.5 * (bb[1] + bb[3]) - sz * 0.5) * (128.0 / sz)))
        cell = int(r["layout"].get("damage_loc_cell", -1))
        if 0 <= cell < 9:
            grid_3x3[cell // 3, cell % 3] += 1

    tr_chars = {r["character"] for r in by_split["train"]}
    va_chars = {r["character"] for r in by_split["val"]}
    te_chars = {r["character"] for r in by_split["test"]}
    summary = {
        "generator_version": "v3_fracture_floor_expanded",
        "charset_mode": args.charset_mode,
        "total": len(all_rows),
        "splits": {s: len(by_split[s]) for s in ("train", "val", "test")},
        "unique_chars": {
            "total": len(tr_chars | va_chars | te_chars),
            "train": len(tr_chars),
            "val": len(va_chars),
            "test": len(te_chars),
            "val_unseen_samples": sum(not r.get("char_seen_in_train", True) for r in by_split["val"]),
            "test_unseen_samples": sum(not r.get("char_seen_in_train", True) for r in by_split["test"]),
        },
        "char_pools": dict(Counter(r.get("char_pool", "core") for r in all_rows)),
        "resolutions": dict(Counter(r["resolution"] for r in all_rows)),
        "tiers": tier_stats,
        "scenarios": dict(Counter(r["condition_scenario"] for r in all_rows)),
        "textures": dict(Counter(r["generator_params"].get("texture", "none") for r in all_rows)),
        "loc_modes": dict(Counter(r["generator_params"].get("loc_mode", "none") for r in all_rows)),
        "loc_anchors": dict(Counter(r["generator_params"].get("loc_anchor", "none") for r in all_rows)),
        "damage_grid_3x3": grid_3x3.tolist(),
        "char_offset_px_at128_mean": round(float(np.mean(offsets)), 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    make_contact_sheet(out_root, by_split["val"], out_root / "v3_samples_contact.jpg")
    make_diversity_grid(out_root, by_split["train"], out_root / "v3_diversity_chars_locs.jpg")
    print("V3 DATASET DONE:\n" + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
