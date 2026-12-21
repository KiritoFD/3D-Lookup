"""Build the frozen 24-task manifest for Qwen-Image-2.1-Turbo repair experiments.

24 tasks = 6 dev + 18 eval (partial_stroke / severe_missing / background, 2 dev + 6 eval each).
Real ROIs use the frozen FS159/FS138 ledgers; synthetic-damage tasks are derived from clean
cells/background of the same pages with clean originals kept as GT (never fed to the model).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

sys.path.insert(0, "/root/Test")
from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8  # noqa: E402

from .common import (  # noqa: E402
    GT_CORRECTED,
    LEDGERS,
    PAGES,
    RUN_ROOT,
    crop_roi,
    load_font,
    sha256_file,
    target_box_in_roi,
)

ROI_SIZE = 640
CELL_PAD = 4

# case_id, page, cell_id, category, damage_type, split, real(bool), synthetic_kind
TASKS = [
    # ---------------- dev (6) ----------------
    ("dev_partial_1", "FS159", "C27_R12", "partial_stroke", "partial_stroke", "dev", True, None),
    ("dev_partial_2", "FS138", "C03_R09", "partial_stroke", "partial_stroke", "dev", True, None),
    ("dev_severe_1", "FS159", "C26_R03", "severe_missing", "severe_missing", "dev", True, None),
    ("dev_severe_2", "FS138", "C03_R07", "severe_missing", "severe_missing", "dev", True, None),
    ("dev_bg_1", "FS159", "C28_R15", "background", "background_chalk", "dev", True, None),
    ("dev_bg_2", "FS138", "C01_R11", "background", "background_chalk", "dev", False, "background_chalk"),
    # ---------------- eval (18) ----------------
    ("eval_partial_1", "FS159", "C16_R16", "partial_stroke", "partial_stroke", "eval", True, None),   # 釋
    ("eval_partial_2", "FS159", "C28_R03", "partial_stroke", "partial_stroke", "eval", True, None),   # 尊
    ("eval_partial_3", "FS138", "C27_R11", "partial_stroke", "partial_stroke", "eval", True, None),   # 心
    ("eval_partial_4", "FS138", "C02_R13", "partial_stroke", "partial_stroke", "eval", True, None),   # 應
    ("eval_partial_5", "FS138", "C02_R17", "partial_stroke", "partial_stroke", "eval", False, "partial_stroke"),  # 二 synthetic
    ("eval_partial_6", "FS159", "C02_R04", "partial_stroke", "partial_stroke", "eval", False, "partial_stroke"),  # 十 synthetic
    ("eval_severe_1", "FS159", "C15_R17", "severe_missing", "severe_missing", "eval", True, None),    # 中
    ("eval_severe_2", "FS159", "C22_R02", "severe_missing", "severe_missing", "eval", True, None),    # 身
    ("eval_severe_3", "FS159", "C27_R15", "severe_missing", "severe_missing", "eval", True, None),    # 因
    ("eval_severe_4", "FS138", "C03_R08", "severe_missing", "severe_missing", "eval", True, None),    # 想
    ("eval_severe_5", "FS138", "C14_R11", "severe_missing", "severe_missing", "eval", False, "severe_missing"),  # 滅 synthetic
    ("eval_severe_6", "FS159", "C06_R03", "severe_missing", "severe_missing", "eval", False, "severe_missing"),  # 心 synthetic
    ("eval_bg_1", "FS159", "C28_R14", "background", "background_chalk", "eval", True, None),
    ("eval_bg_2", "FS159", "C16_R17", "background", "background_chalk", "eval", True, None),
    ("eval_bg_3", "FS159", "C28_R17", "background", "background_chalk", "eval", True, None),
    ("eval_bg_4", "FS159", "C28_R10", "background", "background_chalk", "eval", False, "background_chalk"),
    ("eval_bg_5", "FS159", "C28_R11", "background", "background_crack", "eval", False, "background_crack"),
    ("eval_bg_6", "FS159", "C28_R12", "background", "background_noise", "eval", False, "background_noise"),
]


def _gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.float32)


def _make_chalk_blob(h: int, w: int, rng: np.random.Generator, frac: float = 0.75) -> np.ndarray:
    """Boolean noisy elliptical chalk blotch mask."""
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h * rng.uniform(0.42, 0.58), w * rng.uniform(0.42, 0.58)
    ry, rx = h * np.sqrt(frac) * rng.uniform(0.45, 0.60), w * np.sqrt(frac) * rng.uniform(0.45, 0.60)
    d = ((yy - cy) / max(1.0, ry)) ** 2 + ((xx - cx) / max(1.0, rx)) ** 2
    m = d <= 1.0
    # rough the boundary
    noise = rng.normal(0, 1, size=(h, w))
    m = (d <= 1.0 + 0.18 * noise) & (rng.random((h, w)) < 0.94)
    return m


def _synthetic_damage(clean_full: Image.Image, bbox: list[int], kind: str, rng: np.random.Generator,
                      mats: dict | None = None):
    """Return (damaged_full RGB ndarray uint8, damage_mask full-page bool)."""
    arr = np.asarray(clean_full.convert("RGB"), dtype=np.float32).copy()
    gray = arr.mean(axis=2)
    x0, y0, x1, y1 = [int(v) for v in bbox]
    h, w = y1 - y0, x1 - x0
    patch = gray[y0:y1, x0:x1]
    ink_thr = max(105.0, float(np.percentile(patch, 78)))
    ink = patch >= ink_thr
    # local stone background distribution: non-ink pixels of the cell + nearby ring
    ring = gray[max(0, y0 - 6):min(gray.shape[0], y1 + 6), max(0, x0 - 6):min(gray.shape[1], x1 + 6)]
    bg_vals = ring[ring < np.percentile(ring, 55)]
    if bg_vals.size < 20:
        bg_vals = np.array([35.0, 45.0, 55.0], dtype=np.float32)
    bg_mean, bg_std = float(bg_vals.mean()), max(8.0, float(bg_vals.std()))
    dmg_mask = np.zeros(gray.shape, dtype=bool)

    if kind in ("partial_stroke", "severe_missing"):
        yy, xx = np.mgrid[0:h, 0:w]
        if kind == "partial_stroke":
            # erase a contiguous spatial band covering ~40% of ink (random side)
            side = rng.integers(0, 4)
            if side == 0:
                region = xx >= w * 0.52
            elif side == 1:
                region = xx <= w * 0.48
            elif side == 2:
                region = yy >= h * 0.55
            else:
                region = yy <= h * 0.45
            erase = ink & region & (rng.random((h, w)) < 0.92)
        else:
            # severe: erase ~90% of ink, keep small residual cluster
            keep = rng.random((h, w)) < 0.10
            # make residual cluster spatially coherent
            cy, cx = rng.uniform(0.2, 0.8) * h, rng.uniform(0.2, 0.8) * w
            keep |= ((yy - cy) ** 2 + (xx - cx) ** 2) <= (0.22 * min(h, w)) ** 2
            keep &= rng.random((h, w)) < 0.55
            erase = ink & ~keep
        # replace erased ink with dark stone texture
        tex = np.clip(rng.normal(bg_mean, bg_std, size=(h, w)), 8, 90).astype(np.float32)
        sub = arr[y0:y1, x0:x1]
        for c in range(3):
            sub[..., c] = np.where(erase, tex, sub[..., c])
        arr[y0:y1, x0:x1] = sub
        dmg_mask[y0:y1, x0:x1] |= erase
        if kind == "severe_missing":
            # overlay chalk blotch covering ~70% of the cell (noisy bright)
            blob = _make_chalk_blob(h, w, rng, frac=0.72)
            chalk = np.clip(rng.normal(188.0, 32.0, size=(h, w)), 120, 245).astype(np.float32)
            # blend 0.86 over blob with soft alpha
            alpha = np.asarray(Image.fromarray((blob.astype(np.uint8) * 255)).filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255.0 * 0.86
            sub = arr[y0:y1, x0:x1]
            for c in range(3):
                sub[..., c] = sub[..., c] * (1 - alpha) + chalk * alpha
            arr[y0:y1, x0:x1] = sub
            dmg_mask[y0:y1, x0:x1] |= blob
    elif kind == "background_chalk":
        blob = _make_chalk_blob(h, w, rng, frac=0.80)
        chalk = np.clip(rng.normal(185.0, 34.0, size=(h, w)), 110, 245).astype(np.float32)
        alpha = np.asarray(Image.fromarray((blob.astype(np.uint8) * 255)).filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32) / 255.0 * 0.88
        sub = arr[y0:y1, x0:x1]
        for c in range(3):
            sub[..., c] = sub[..., c] * (1 - alpha) + chalk * alpha
        arr[y0:y1, x0:x1] = sub
        dmg_mask[y0:y1, x0:x1] |= blob
    elif kind == "background_crack":
        # jagged bright/dark crack line across the cell
        m = Image.new("L", (w, h), 0)
        dr = ImageDraw.Draw(m)
        pts = []
        for k in range(6):
            pts.append((int(w * (k / 5.0)), int(h * (0.5 + rng.uniform(-0.18, 0.18)))))
        dr.line(pts, fill=255, width=max(3, w // 14))
        crack = np.asarray(m) > 0
        # crack is dark fissure with bright edges in rubbing
        sub = arr[y0:y1, x0:x1]
        dark = np.clip(rng.normal(15.0, 6.0, size=(h, w)), 0, 40).astype(np.float32)
        for c in range(3):
            sub[..., c] = np.where(crack, dark, sub[..., c])
        arr[y0:y1, x0:x1] = sub
        dmg_mask[y0:y1, x0:x1] |= crack
    elif kind == "background_noise":
        # salt-and-pepper white speckle + faint chalk smudge
        smudge = _make_chalk_blob(h, w, rng, frac=0.45)
        speck = (rng.random((h, w)) < 0.16) & smudge
        sub = arr[y0:y1, x0:x1]
        bright = np.clip(rng.normal(215.0, 20.0, size=(h, w)), 150, 250).astype(np.float32)
        for c in range(3):
            sub[..., c] = np.where(speck, bright, sub[..., c])
        arr[y0:y1, x0:x1] = sub
        dmg_mask[y0:y1, x0:x1] |= speck
    else:
        raise ValueError(kind)
    return np.clip(arr, 0, 255).astype(np.uint8), dmg_mask


def _clean_refs(target_char: str, exclude_cells: set[str], ledgers: dict) -> list[tuple[str, str, list[int]]]:
    """Find clean same-char reference cells (other cells, visual==GT, low chalk, not DGL-damaged)."""
    out = []
    for page in ("FS159", "FS138"):
        for c in ledgers[page]["cells"]:
            if not (2 <= int(c["column"]) <= 28):
                continue
            cid = c["cell_id"]
            if (page, cid) in exclude_cells:
                continue
            a = c.get("alignment") or {}
            gt = a.get("source_character") or a.get("character") or ""
            if gt != target_char:
                continue
            vis = c.get("visual_char") or ""
            chk = float(c.get("chalk_fraction") or 0.0)
            dgl = bool((c.get("dgl_draft") or {}).get("damaged"))
            if vis == gt and chk < 0.12 and not dgl:
                out.append((page, cid, c["bbox_px"]))
    # prefer other page first for diversity, then same page
    return out[:2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(RUN_ROOT / "run01"))
    args = ap.parse_args()
    out_root = Path(args.out_root)
    cases_root = out_root / "cases"
    cases_root.mkdir(parents=True, exist_ok=True)

    gt_corr = json.loads(Path(GT_CORRECTED).read_text(encoding="utf-8"))["pages"]
    ledgers = {p: json.loads(Path(LEDGERS[p]).read_text(encoding="utf-8")) for p in ("FS159", "FS138")}
    images = {p: Image.open(PAGES[p]).convert("RGB") for p in ("FS159", "FS138")}
    # materials for residual-ink protection (computed once per page)
    mats_by_page = {}
    for p in ("FS159", "FS138"):
        g = locate_grid_v8(PAGES[p], elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        mats_by_page[p] = g["materials"]

    # cells that will be synthetically damaged (must be excluded from clean references)
    synth_cells = {(t[1], t[2]) for t in TASKS if not t[6]}

    manifest_rows = []
    for idx, (case_id, page, cell_id, category, damage_type, split, is_real, synth_kind) in enumerate(TASKS):
        led = ledgers[page]
        cell = next(c for c in led["cells"] if c["cell_id"] == cell_id)
        bbox = [int(v) for v in cell["bbox_px"]]
        # corrected GT for target char (FS159 C10_R16/C14_R04 corrections)
        gt_map = gt_corr[page]["gt"]
        if cell_id in gt_map:
            target_char = gt_map[cell_id] or None
        else:
            a = cell.get("alignment") or {}
            target_char = a.get("source_character") or a.get("character") or None
        if category == "background":
            target_char = None

        case_dir = cases_root / case_id
        if case_dir.exists():
            shutil.rmtree(case_dir)
        (case_dir / "refs").mkdir(parents=True, exist_ok=True)

        clean_full = images[page]
        rng = np.random.default_rng(20261221 + idx * 97)
        damage_mask_full = None
        if is_real:
            source_img = clean_full
            clean_path = None
        else:
            arr_dmg, damage_mask_full = _synthetic_damage(clean_full, bbox, synth_kind, rng, mats_by_page[page])
            source_img = Image.fromarray(arr_dmg, mode="RGB")
            clean_path = str(PAGES[page])
        source_img.save(case_dir / "source.png")

        # ROI 640x640 centered on target cell, clamped to page
        cx, cy = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
        W, H = source_img.size
        rx0 = max(0, min(W - ROI_SIZE, cx - ROI_SIZE // 2))
        ry0 = max(0, min(H - ROI_SIZE, cy - ROI_SIZE // 2))
        roi_xyxy = [rx0, ry0, rx0 + ROI_SIZE, ry0 + ROI_SIZE]
        roi_img = crop_roi(source_img, roi_xyxy)
        roi_img.save(case_dir / "roi.png")
        roi_clean = crop_roi(clean_full, roi_xyxy)
        roi_clean.save(case_dir / "roi_clean.png")

        # masks in ROI-local coords
        tx0, ty0, tx1, ty1 = target_box_in_roi(bbox, roi_xyxy)
        h_roi = w_roi = ROI_SIZE
        edit = np.zeros((h_roi, w_roi), dtype=bool)
        protect = np.zeros((h_roi, w_roi), dtype=bool)
        mats = mats_by_page[page]
        outer = mats["outer_paper"][ry0:ry0 + ROI_SIZE, rx0:rx0 + ROI_SIZE]
        protect |= outer

        # neighbor glyph cells -> protected
        for c in led["cells"]:
            if c["cell_id"] == cell_id:
                continue
            bx0, by0, bx1, by1 = [int(v) for v in c["bbox_px"]]
            if bx1 <= rx0 or bx0 >= rx0 + ROI_SIZE or by1 <= ry0 or by0 >= ry0 + ROI_SIZE:
                continue
            protect[max(0, by0 - ry0):min(ROI_SIZE, by1 - ry0), max(0, bx0 - rx0):min(ROI_SIZE, bx1 - rx0)] = True

        if category == "background":
            if is_real:
                allowed = np.zeros((h_roi, w_roi), dtype=bool)
                allowed[max(0, ty0 - 6):min(h_roi, ty1 + 6), max(0, tx0 - 6):min(w_roi, tx1 + 6)] = True
            else:
                dm_roi = damage_mask_full[ry0:ry0 + ROI_SIZE, rx0:rx0 + ROI_SIZE]
                dm_img = Image.fromarray((dm_roi.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(9))
                allowed = np.asarray(dm_img) > 0
            edit = allowed & ~protect
        else:
            allowed = np.zeros((h_roi, w_roi), dtype=bool)
            allowed[max(0, ty0 - CELL_PAD):min(h_roi, ty1 + CELL_PAD), max(0, tx0 - CELL_PAD):min(w_roi, tx1 + CELL_PAD)] = True
            # trusted residual ink pixels inside target cell
            if is_real:
                ink_full = mats["carved_ink"] & ~mats["chalk_damage"]
                ink_roi = ink_full[ry0:ry0 + ROI_SIZE, rx0:rx0 + ROI_SIZE]
            else:
                # clean strokes outside the synthetic damage mask
                clean_gray = np.asarray(clean_full.convert("L"), dtype=np.float32)
                ink_full = (clean_gray >= 105.0) & ~damage_mask_full
                ink_roi = ink_full[ry0:ry0 + ROI_SIZE, rx0:rx0 + ROI_SIZE]
            # protect residual ink pixels (inside target bbox only)
            resid = np.zeros_like(ink_roi)
            resid[max(0, ty0):min(h_roi, ty1), max(0, tx0):min(w_roi, tx1)] = ink_roi[max(0, ty0):min(h_roi, ty1), max(0, tx0):min(w_roi, tx1)]
            protect |= resid
            edit = allowed & ~protect

        Image.fromarray((edit.astype(np.uint8) * 255), mode="L").save(case_dir / "mask.png")
        Image.fromarray((protect.astype(np.uint8) * 255), mode="L").save(case_dir / "protect.png")
        if damage_mask_full is not None:
            dm_roi = damage_mask_full[ry0:ry0 + ROI_SIZE, rx0:rx0 + ROI_SIZE]
            Image.fromarray((dm_roi.astype(np.uint8) * 255), mode="L").save(case_dir / "fine_mask.png")

        # references: clean same-char cells (excluding target and any synthetic-damaged cells)
        ref_ids = []
        if category != "background" and target_char:
            exclude = set(synth_cells) | {(page, cell_id)}
            refs = _clean_refs(target_char, exclude, ledgers)
            for ri, (rpage, rcid, rbbox) in enumerate(refs, start=1):
                rimg = images[rpage].convert("RGB")
                pad = 10
                crop = rimg.crop((max(0, rbbox[0] - pad), max(0, rbbox[1] - pad),
                                  min(rimg.width, rbbox[2] + pad), min(rimg.height, rbbox[3] + pad)))
                crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)
                crop.save(case_dir / "refs" / f"ref{ri}_{rpage}_{rcid}.png")
                ref_ids.append(f"{rpage}:{rcid}")

        # target bbox in ROI coordinates (store in meta for convenience)
        row = {
            "case_id": case_id,
            "page_id": page,
            "source_path": f"cases/{case_id}/source.png",
            "cell_id": cell_id,
            "target_char": target_char,
            "target_status": "confirmed" if (target_char or category == "background") else "unknown",
            "damage_type": damage_type,
            "category": category,
            "target_bbox_xyxy": bbox,
            "roi_xyxy": roi_xyxy,
            "edit_mask_path": f"cases/{case_id}/mask.png",
            "protect_mask_path": f"cases/{case_id}/protect.png",
            "fine_mask_path": (f"cases/{case_id}/fine_mask.png" if damage_mask_full is not None else None),
            "reference_cell_ids": ref_ids,
            "reference_paths": [f"cases/{case_id}/refs/{fn}" for fn in sorted(p.name for p in (case_dir / "refs").glob("*.png"))],
            "gt_clean_path": clean_path,
            "split": split,
            "is_real": bool(is_real),
            "full_size": [int(clean_full.width), int(clean_full.height)],
            "source_sha256": sha256_file(case_dir / "source.png"),
        }
        manifest_rows.append(row)
        print(f"[{split}] {case_id}: {page} {cell_id} {damage_type} target={target_char} real={is_real} refs={ref_ids}", flush=True)

    manifest_path = out_root / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for r in manifest_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "n_total": len(manifest_rows),
        "n_dev": sum(1 for r in manifest_rows if r["split"] == "dev"),
        "n_eval": sum(1 for r in manifest_rows if r["split"] == "eval"),
        "eval_real": sum(1 for r in manifest_rows if r["split"] == "eval" and r["is_real"]),
        "categories": {c: sum(1 for r in manifest_rows if r["category"] == c) for c in ("partial_stroke", "severe_missing", "background")},
    }
    (out_root / "manifest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", manifest_path, json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
