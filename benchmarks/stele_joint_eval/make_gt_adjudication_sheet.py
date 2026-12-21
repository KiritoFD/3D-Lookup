"""Build a stratified sample sheet for independent visual GT box adjudication.

Samples per page: edge columns, high-chalk cells, random clean body cells, blank cells.
Each tile shows the crop with grid box (yellow) and ink-tight box (cyan); the
adjudicator picks the visually correct reasonable-region box or supplies a custom bbox.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/root/Test")
from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8  # noqa: E402

OUT = Path("/root/bagel_exp/grounding_eval")
PAGES = {
    "FS159": ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", "/root/Test/results/demo_jobs/fed92f3822/ledger.json"),
    "FS138": ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", "/root/Test/results/demo_jobs/d9b8786cb2/ledger.json"),
}


def font(sz):
    for fp in ("/root/Test/UniHIR/font/KaiXinSongA.ttf", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"):
        if Path(fp).exists():
            return ImageFont.truetype(fp, sz)
    return ImageFont.load_default()


def tight_of(ink, bb):
    x0, y0, x1, y1 = [int(v) for v in bb]
    sub = ink[y0:y1, x0:x1]
    ys, xs = np.where(sub)
    if len(xs) >= 8:
        return [int(x0 + np.percentile(xs, 2)), int(y0 + np.percentile(ys, 2)),
                int(x0 + np.percentile(xs, 98)), int(y0 + np.percentile(ys, 98))]
    return [x0, y0, x1, y1]


def main():
    random.seed(20261221)
    OUT.mkdir(parents=True, exist_ok=True)
    all_samples = {}
    for page_id, (img_path, ref_path) in PAGES.items():
        img = Image.open(img_path).convert("RGB")
        ref = json.loads(Path(ref_path).read_text(encoding="utf-8"))
        grid = locate_grid_v8(img_path, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        ink = grid["materials"]["carved_ink"]
        cell_map = {c["cell_id"]: c for c in grid["cells"]}
        ref_map = {c["cell_id"]: c for c in ref["cells"]}
        body = [c for c in ref["cells"] if 2 <= int(c["column"]) <= 28]
        edge = [c for c in body if int(c["column"]) in (2, 3, 27, 28)]
        high_chalk = [c for c in body if float(c.get("chalk_fraction") or 0) >= 0.5]
        blanks = [c for c in body if not ((c.get("alignment") or {}).get("source_character") or (c.get("alignment") or {}).get("character")) and not (c.get("visual_char") or "")]
        clean = [c for c in body if float(c.get("chalk_fraction") or 0) < 0.3 and c not in edge]
        picks = []
        picks += random.sample(edge, min(8, len(edge)))
        picks += random.sample(high_chalk, min(8, len(high_chalk)))
        picks += random.sample(clean, min(10, len(clean)))
        picks += random.sample(blanks, min(4, len(blanks)))
        # dedup
        seen = set()
        uniq = []
        for c in picks:
            if c["cell_id"] not in seen:
                seen.add(c["cell_id"]); uniq.append(c)
        samples = []
        cols, cw, chh, lh = 6, 250, 230, 30
        rows_n = (len(uniq) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cw + 10, 50 + rows_n * (chh + lh) + 10), (28, 28, 32))
        dr = ImageDraw.Draw(sheet)
        dr.text((10, 8), f"{page_id} visual GT adjudication sample | yellow=grid box  cyan=ink-tight box", fill=(255, 230, 140), font=font(17))
        dr.text((10, 28), "Pick per cell: G=grid, T=tight, or custom bbox; write adjudications JSON.", fill=(180, 190, 200), font=font(13))
        f1 = font(14)
        for idx, c in enumerate(uniq):
            cid = c["cell_id"]
            gbb = cell_map[cid]["bbox_px"]
            tbb = tight_of(ink, gbb)
            a = c.get("alignment") or {}
            ch = a.get("source_character") or a.get("character") or ""
            vis = c.get("visual_char") or ""
            x0, y0, x1, y1 = [int(v) for v in gbb]
            pad = int(max(x1 - x0, y1 - y0) * 0.55)
            rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
            rx1, ry1 = min(img.width, x1 + pad), min(img.height, y1 + pad)
            crop = img.crop((rx0, ry0, rx1, ry1)).convert("RGB")
            crop.thumbnail((cw - 8, chh - 8), Image.Resampling.LANCZOS)
            gx, gy = 5 + (idx % cols) * cw, 50 + 5 + (idx // cols) * (chh + lh)
            sheet.paste(crop, (gx + 4, gy + lh + 4))
            od = ImageDraw.Draw(sheet)
            sx = crop.width / max(1, rx1 - rx0); sy = crop.height / max(1, ry1 - ry0)
            def _r(bb, col):
                od.rectangle([gx + 4 + (bb[0] - rx0) * sx, gy + lh + 4 + (bb[1] - ry0) * sy,
                              gx + 4 + (bb[2] - rx0) * sx, gy + lh + 4 + (bb[3] - ry0) * sy], outline=col, width=2)
            _r(gbb, (255, 220, 60)); _r(tbb, (60, 220, 255))
            od.rectangle([gx, gy, gx + cw - 4, gy + lh - 2], fill=(60, 60, 70))
            od.text((gx + 4, gy + 5), f"#{idx+1} {cid} gt={ch or '∅'} vis={vis or '·'} chk={c.get('chalk_fraction', 0):.2f}", font=f1, fill=(255, 255, 255))
            samples.append({"idx": idx + 1, "cell_id": cid, "grid_bbox": [int(v) for v in gbb], "tight_bbox": tbb,
                            "gt": ch, "vis": vis, "chalk": round(float(c.get("chalk_fraction") or 0), 2)})
        sheet.save(OUT / f"{page_id}_gt_adjudication_sheet.jpg", quality=90)
        print(f"{page_id}: samples={len(samples)} sheet={OUT}/{page_id}_gt_adjudication_sheet.jpg", flush=True)
        all_samples[page_id] = samples
    (OUT / "gt_adjudication_samples.json").write_text(json.dumps(all_samples, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
