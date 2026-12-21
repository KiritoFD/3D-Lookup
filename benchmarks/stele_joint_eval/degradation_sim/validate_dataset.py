"""Validate the generated Stele Damage Simulator dataset and build visual contact sheets."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..turbo_repair.common import load_font

VALID_TYPES = {"intact", "rubbing_artifact", "deposit", "erosion", "spalling", "crack", "granular_decay"}
REQUIRED_FILES = ["clean.png", "damaged.png", "glyph_mask.png", "damage_mask_2d.png", "damage_mask_3d.png",
                  "preserve_mask.png", "height_clean.npy", "height_damaged.npy", "depth_valid_mask.png",
                  "normal.png", "reference.png", "metadata.json",
                  "raking_light/az000.png", "raking_light/az090.png", "raking_light/az180.png", "raking_light/az270.png"]


def _load_rows(root: Path):
    rows = []
    for split in ("train", "val", "test"):
        p = root / f"index_{split}.jsonl"
        if p.exists():
            for l in open(p, encoding="utf-8"):
                if l.strip():
                    rows.append(json.loads(l))
    return rows


def _height_preview(h: np.ndarray, size: int = 128) -> Image.Image:
    h = np.asarray(h, dtype=np.float32)
    lo, hi = np.percentile(h, [1, 99])
    h = np.clip((h - lo) / max(1e-6, hi - lo), 0, 1)
    im = Image.fromarray((h * 255).astype(np.uint8), mode="L")
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    return im.convert("RGB")


def make_contact_sheets(root: Path, rows: list[dict], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    font = load_font(13)
    # 1) one sample per damage type + intact + composite; prefer 128 for readability
    by_key = {}
    for r in rows:
        if r["resolution"] != 128:
            continue
        if r["damage_group"] == "intact":
            key = ("intact",)
        elif r["damage_group"] == "single":
            key = ("single", r["damage_types"][0])
        else:
            key = ("composite", tuple(sorted(r["damage_types"])))
        by_key.setdefault(key, r)
    # ensure all 6 single types + intact + several composites
    picks = []
    for t in ["intact", "rubbing_artifact", "deposit", "erosion", "spalling", "crack", "granular_decay"]:
        k = ("intact",) if t == "intact" else ("single", t)
        if k in by_key:
            picks.append(by_key[k])
    comps = [v for k, v in by_key.items() if k[0] == "composite"]
    picks.extend(comps[:5])
    cols = [("clean.png", "clean"), ("damaged.png", "damaged"), ("glyph_mask.png", "glyph_mask"),
            ("damage_mask_2d.png", "damage_2d"), ("damage_mask_3d.png", "damage_3d"),
            ("reference.png", "reference"), ("height", "height_damaged"), ("normal.png", "normal"),
            ("raking_light/az000.png", "raking az000")]
    tile = 128
    W = len(cols) * tile
    H = len(picks) * (tile + 30) + 18
    sheet = Image.new("RGB", (W, H), (18, 18, 18))
    dr = ImageDraw.Draw(sheet)
    for ci, (_, label) in enumerate(cols):
        dr.text((ci * tile + 3, 2), label, fill=(255, 230, 120), font=font)
    for ri, r in enumerate(picks):
        d = root / "samples" / r["split"] / r["sample_id"]
        y = 18 + ri * (tile + 30)
        for ci, (fn, _) in enumerate(cols):
            if fn == "height":
                im = _height_preview(np.load(d / "height_damaged.npy"), tile - 4)
            else:
                im = Image.open(d / fn).convert("RGB")
                if im.size != (tile - 4, tile - 4):
                    im = im.resize((tile - 4, tile - 4), Image.Resampling.LANCZOS)
            sheet.paste(im, (ci * tile + 2, y))
        txt = (f"{r['sample_id']} {r['font']} char={r['character']} {r['damage_group']} "
               f"{','.join(r['damage_types'])} bin={r['damage_bin']} r_a={r['severity']['affected_stroke_ratio']:.2f} "
               f"r_g={r['severity']['groove_loss_ratio']:.2f} {r['geometry']['depth_level']}")
        dr.text((4, y + tile + 2), txt[:190], fill=(255, 255, 255), font=font)
    sheet.save(out_dir / "samples_by_type.jpg", quality=90)

    # 2) resolution comparison 128 vs 256 (two examples each)
    picks2 = []
    for res in (128, 256):
        rs = [r for r in rows if r["resolution"] == res and r["damage_group"] != "intact"]
        for t in ("erosion", "spalling", "crack"):
            rr = next((r for r in rs if t in r["damage_types"]), None)
            if rr:
                picks2.append(rr)
    if picks2:
        cols2 = [("clean.png", "clean"), ("damaged.png", "damaged"), ("damage_mask_3d.png", "mask3d"),
                 ("height", "height_damaged"), ("normal.png", "normal"), ("raking_light/az000.png", "raking")]
        tile2 = 192
        sheet2 = Image.new("RGB", (len(cols2) * tile2, len(picks2) * (tile2 + 26) + 16), (18, 18, 18))
        dr2 = ImageDraw.Draw(sheet2)
        for ci, (_, label) in enumerate(cols2):
            dr2.text((ci * tile2 + 3, 2), label, fill=(255, 230, 120), font=font)
        for ri, r in enumerate(picks2):
            d = root / "samples" / r["split"] / r["sample_id"]
            y = 16 + ri * (tile2 + 26)
            for ci, (fn, _) in enumerate(cols2):
                if fn == "height":
                    im = _height_preview(np.load(d / "height_damaged.npy"), tile2 - 4)
                else:
                    im = Image.open(d / fn).convert("RGB").resize((tile2 - 4, tile2 - 4), Image.Resampling.LANCZOS)
                sheet2.paste(im, (ci * tile2 + 2, y))
            dr2.text((4, y + tile2 + 2), f"{r['sample_id']} res={r['resolution']} {r['font']} {r['character']} {','.join(r['damage_types'])}", fill=(255, 255, 255), font=font)
        sheet2.save(out_dir / "resolution_128_vs_256.jpg", quality=90)


def validate(root: Path, max_check: int = 2000, make_sheets: bool = True) -> dict:
    rows = _load_rows(root)
    errors = []
    warnings = []
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    # basic count checks
    if not rows:
        errors.append("no rows found")
    ids = [r["sample_id"] for r in rows]
    if len(ids) != len(set(ids)):
        errors.append("duplicate sample_ids")
    if summary and summary.get("total") != len(rows):
        errors.append(f"summary total {summary.get('total')} != rows {len(rows)}")
    # group / bin / resolution distributions
    by_split = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)
    # group leakage checks
    fonts_by_split = {s: {r["font"] for r in rs} for s, rs in by_split.items()}
    pages_by_split = {s: {r["page_id"] for r in rs} for s, rs in by_split.items()}
    for a in ("train", "val", "test"):
        for b in ("train", "val", "test"):
            if a >= b:
                continue
            if fonts_by_split[a] & fonts_by_split[b]:
                errors.append(f"font overlap {a}/{b}: {sorted(fonts_by_split[a] & fonts_by_split[b])}")
            if pages_by_split[a] & pages_by_split[b]:
                errors.append(f"page overlap {a}/{b}: {sorted(pages_by_split[a] & pages_by_split[b])}")
    # HDR source group overlap (damage_sources list)
    hdr_stems_by_split = defaultdict(set)
    for r in rows:
        for ds in r.get("damage_sources", []):
            if isinstance(ds, dict) and ds.get("source_stem"):
                hdr_stems_by_split[r["split"]].add(ds["source_stem"])
    for a in ("train", "val", "test"):
        for b in ("train", "val", "test"):
            if a >= b:
                continue
            ov = hdr_stems_by_split[a] & hdr_stems_by_split[b]
            if ov:
                warnings.append(f"HDR source stem overlap {a}/{b}: {len(ov)} e.g. {sorted(ov)[:3]}")
    # distribution checks
    stats = {}
    for split, rs in by_split.items():
        n = len(rs)
        stats[split] = {
            "n": n,
            "resolution": dict(Counter(r["resolution"] for r in rs)),
            "group": dict(Counter(r["damage_group"] for r in rs)),
            "bin": dict(Counter(r["damage_bin"] for r in rs)),
            "legibility": dict(Counter(r["severity"]["legibility"] for r in rs)),
            "depth_level": dict(Counter(r["geometry"]["depth_level"] for r in rs)),
            "damage_types": dict(Counter(t for r in rs for t in r["damage_types"])),
        }
        g = stats[split]["group"]
        for k, target in (("intact", 0.10), ("single", 0.60), ("composite", 0.30)):
            frac = g.get(k, 0) / n
            if abs(frac - target) > 0.02:
                warnings.append(f"{split} group {k} frac {frac:.3f} != {target}")
    # per-sample checks on up to max_check random sample
    rng = np.random.default_rng(123)
    check_rows = rows if len(rows) <= max_check else [rows[i] for i in rng.choice(len(rows), max_check, replace=False)]
    bad_files = 0
    label_issues = []
    polarity_stats = []
    diff_stats = []
    for r in check_rows:
        d = root / "samples" / r["split"] / r["sample_id"]
        for fn in REQUIRED_FILES:
            if not (d / fn).exists():
                bad_files += 1
                if bad_files <= 20:
                    errors.append(f"missing {d / fn}")
                break
        else:
            try:
                clean = np.asarray(Image.open(d / "clean.png").convert("L"), dtype=np.float32)
                dam = np.asarray(Image.open(d / "damaged.png").convert("L"), dtype=np.float32)
                G = np.asarray(Image.open(d / "glyph_mask.png").convert("L"), dtype=np.float32) / 255.0
                m2 = np.asarray(Image.open(d / "damage_mask_2d.png").convert("L"), dtype=np.float32) / 255.0
                m3 = np.asarray(Image.open(d / "damage_mask_3d.png").convert("L"), dtype=np.float32) / 255.0
                hc = np.load(d / "height_clean.npy")
                hd = np.load(d / "height_damaged.npy")
                sz = r["resolution"]
                if clean.shape != (sz, sz) or dam.shape != (sz, sz) or hc.shape != (sz, sz):
                    label_issues.append(f"{r['sample_id']} shape mismatch")
                if not (np.isfinite(hc).all() and np.isfinite(hd).all()):
                    label_issues.append(f"{r['sample_id']} nonfinite height")
                # polarity: background darker than glyph
                bg = clean[G < 0.1]
                fg = clean[G > 0.8]
                if len(bg) > 10 and len(fg) > 10:
                    polarity_stats.append(float(fg.mean() - bg.mean()))
                diff = float(np.abs(clean - dam).mean())
                diff_stats.append(diff)
                if r["damage_group"] == "intact":
                    if diff > 1e-3:
                        label_issues.append(f"{r['sample_id']} intact changed diff={diff:.3f}")
                else:
                    if diff < 0.5:
                        label_issues.append(f"{r['sample_id']} damaged nearly identical diff={diff:.3f}")
                    if m2.max() < 0.2:
                        label_issues.append(f"{r['sample_id']} damage_mask_2d empty")
                if r["damage_types"] == ["rubbing_artifact"] and m3.max() > 0.04:
                    label_issues.append(f"{r['sample_id']} rubbing_artifact changed geometry mask")
                if r["damage_types"] == ["rubbing_artifact"] and r["geometry"]["depth_level"] != "D0":
                    label_issues.append(f"{r['sample_id']} rubbing_artifact depth != D0")
            except Exception as e:
                label_issues.append(f"{r['sample_id']} read error {e}")
    if bad_files:
        errors.append(f"missing files in {bad_files}/{len(check_rows)} checked samples")
    if label_issues:
        errors.append(f"label/file issues {len(label_issues)}: {label_issues[:8]}")
    # bin range check
    bin_ranges = {"none": (0, 0), "light": (0.05, 0.20), "medium": (0.20, 0.50), "severe": (0.50, 0.80), "extreme": (0.80, 1.0)}
    bin_ok = defaultdict(lambda: [0, 0])
    for r in rows:
        b = r["damage_bin"]
        lo, hi = bin_ranges[b]
        ra = r["severity"]["affected_stroke_ratio"]
        bin_ok[b][1] += 1
        if lo - 0.03 <= ra <= hi + 0.03:
            bin_ok[b][0] += 1
    bin_hit = {b: round(v[0] / max(1, v[1]), 3) for b, v in bin_ok.items()}
    for b, hit in bin_hit.items():
        if hit < 0.90:
            warnings.append(f"bin {b} in-range hit rate {hit}")
    result = {
        "total": len(rows),
        "splits": stats,
        "checks": {"checked": len(check_rows), "bad_files": bad_files, "label_issues": len(label_issues)},
        "polarity_contrast_mean": round(float(np.mean(polarity_stats)), 2) if polarity_stats else None,
        "damaged_diff_mean": round(float(np.mean(diff_stats)), 2) if diff_stats else None,
        "bin_in_range_hit": bin_hit,
        "hdr_source_overlap": {f"{a}-{b}": len(hdr_stems_by_split[a] & hdr_stems_by_split[b])
                               for a in ("train", "val", "test") for b in ("train", "val", "test") if a < b},
        "errors": errors,
        "warnings": warnings,
    }
    (root / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if make_sheets:
        make_contact_sheets(root, rows, root / "contact_sheets")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/bagel_exp/stele_degradation_sim/stele_sim_v1")
    ap.add_argument("--max-check", type=int, default=2000)
    ap.add_argument("--no-sheets", action="store_true")
    args = ap.parse_args()
    res = validate(Path(args.root), args.max_check, not args.no_sheets)
    print(json.dumps({k: res[k] for k in ["total", "checks", "polarity_contrast_mean", "damaged_diff_mean", "bin_in_range_hit", "hdr_source_overlap", "errors", "warnings"]}, ensure_ascii=False, indent=2))
    print(json.dumps(res["splits"], ensure_ascii=False, indent=2)[:4000])


if __name__ == "__main__":
    main()
