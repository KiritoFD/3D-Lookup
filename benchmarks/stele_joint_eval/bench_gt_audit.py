"""GT audit: flag body cells where independent reads (Q4P/Q27H/BAGELP/BAGELN/HSR)
majority-vote disagrees with reference-ledger GT (variant-normalized via _sim).
Outputs flagged list + montage crops for visual adjudication._no GPU needed except none.
"""
from __future__ import annotations

import difflib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/root/Test")
from benchmarks.stele_joint_eval.agent_v5_core import _sim  # noqa: E402
from audit_hsr_errors import map_pred, reconstruct, replay  # noqa: E402 (same dir on 4094)

OUT = Path("/root/bagel_exp/hsr_audit")


def font(sz):
    for fp in ("/root/Test/UniHIR/font/KaiXinSongA.ttf", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"):
        if Path(fp).exists():
            return ImageFont.truetype(fp, sz)
    return ImageFont.load_default()


def main():
    bench_rows = [json.loads(l) for l in open("/root/bagel_exp/bench/results.jsonl")]
    pages = {
        "FS159": ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", "/root/Test/results/demo_jobs/fed92f3822/ledger.json"),
        "FS138": ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", "/root/Test/results/demo_jobs/d9b8786cb2/ledger.json"),
    }
    for page_id, (img_path, ref_path) in pages.items():
        img = Image.open(img_path).convert("RGB")
        ref = json.loads(Path(ref_path).read_text(encoding="utf-8"))
        gt_by_cell, ref_bbox = {}, {}
        for c in ref["cells"]:
            if not (2 <= int(c["column"]) <= 28):
                continue
            a = c.get("alignment") or {}
            gt_by_cell[c["cell_id"]] = a.get("source_character") or a.get("character") or ""
            ref_bbox[c["cell_id"]] = c["bbox_px"]
        ordered = sorted(gt_by_cell, key=lambda cid: (int(cid[1:3]), int(cid.split("_R")[1])))
        gt_ids = [c for c in ordered if gt_by_cell[c]]
        gt_seq = "".join(gt_by_cell[c] for c in gt_ids)

        reads: dict[str, dict[str, str]] = defaultdict(dict)  # cell -> variant -> pred
        # bench per-column preds (Q4P/Q27H/BAGELP + BAGELN fullpage handled separately)
        col_pred = {}
        for r in bench_rows:
            if r.get("task") == "M1_column" and r.get("page") == page_id:
                col_pred[(r["variant"], int(r["col"]))] = r.get("pred") or ""
        for (var, col), pred_str in col_pred.items():
            col_gt_ids = [c for c in gt_ids if int(c[1:3]) == col]
            col_gt = "".join(gt_by_cell[c] for c in col_gt_ids)
            mp = map_pred(col_gt, pred_str)
            for gi, cid in enumerate(col_gt_ids):
                if gi in mp:
                    reads[cid][var] = mp[gi]
        # BAGELN + HSR step1/final from saved texts
        bageln_text = (OUT / f"{page_id}_bageln_draft.txt").read_text(encoding="utf-8")
        bseq, _ = reconstruct(bageln_text)
        bmp = map_pred(gt_seq, bseq)
        for gi, cid in enumerate(gt_ids):
            if gi in bmp:
                reads[cid]["BAGELN"] = bmp[gi]
        step1 = Path(f"/root/bagel_exp/hsr_native/{page_id}_step1.txt").read_text(encoding="utf-8")
        sseq, _ = reconstruct(step1)
        smp = map_pred(gt_seq, sseq)
        for gi, cid in enumerate(gt_ids):
            if gi in smp:
                reads[cid]["HSR1"] = smp[gi]

        flagged = []
        for cid in gt_ids:
            gt = gt_by_cell[cid]
            votes = reads.get(cid, {})
            if not votes:
                continue
            norm_votes = Counter(_sim(v) for v in votes.values() if v)
            maj, maj_n = norm_votes.most_common(1)[0]
            if _sim(gt) != maj and maj_n >= 2:
                flagged.append((cid, gt, dict(votes)))
        print(f"\n=== {page_id} GT audit: flagged {len(flagged)} / {len(gt_ids)} ===", flush=True)
        for cid, gt, v in flagged:
            print(f"  {cid} GT={gt} votes={v}", flush=True)

        # montage of flagged crops in batches of 12
        f1 = font(20)
        for bi in range(0, len(flagged), 12):
            batch = flagged[bi:bi + 12]
            if not batch:
                continue
            cols, cw, chh, lh = 4, 300, 250, 64
            rows_n = (len(batch) + cols - 1) // cols
            sheet = Image.new("RGB", (cols * cw + 10, rows_n * (chh + lh) + 10), (30, 30, 30))
            dr = ImageDraw.Draw(sheet)
            for idx, (cid, gt, votes) in enumerate(batch):
                bb = ref_bbox[cid]
                x0, y0, x1, y1 = bb
                px, py = int((x1 - x0) * 0.45), int((y1 - y0) * 0.45)
                crop = img.crop((max(0, x0 - px), max(0, y0 - py), min(img.width, x1 + px), min(img.height, y1 + py)))
                crop.thumbnail((cw - 10, chh - 10), Image.Resampling.LANCZOS)
                gx, gy = 5 + (idx % cols) * cw, 5 + (idx // cols) * (chh + lh)
                sheet.paste(crop, (gx + 5, gy + lh + 3))
                vtxt = " ".join(f"{k}:{v}" for k, v in sorted(votes.items()))
                dr.rectangle([gx, gy, gx + cw - 4, gy + lh - 2], fill=(110, 30, 30))
                dr.text((gx + 5, gy + 3), f"{cid} GT={gt}", font=f1, fill=(255, 255, 255))
                dr.text((gx + 5, gy + 30), vtxt[:34], font=f1, fill=(255, 220, 120))
            path = OUT / f"{page_id}_gt_flagged_{bi//12}.jpg"
            sheet.save(path, quality=90)
            print(f"saved {path}", flush=True)
        (OUT / f"{page_id}_gt_flagged.json").write_text(
            json.dumps([{"cell": c, "gt": g, "votes": v} for c, g, v in flagged], ensure_ascii=False, indent=2),
            encoding="utf-8")


if __name__ == "__main__":
    main()
