"""HSR error audit: per-cell predictions from saved native texts, variant-aware rescoring,
blank-box false alarms, and annotated overlay images with wrong cells marked.
Also reruns BAGELN caption draft (2 calls) to fill its Blank from draft boxes.
"""

from __future__ import annotations

import base64
import difflib
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/root/Test")
from benchmarks.stele_joint_eval.agent_v5_core import _sim  # noqa: E402

sys.path.insert(0, "/root/Test/UniHIR")
from utils import UniHIRInferencer  # noqa: E402

BOX_RE = re.compile(r"<\|box_start\|>(\d+),(\d+),(\d+),(\d+),([^<]+)<\|box_end\|>")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
OUT = Path("/root/bagel_exp/hsr_audit")
OUT.mkdir(parents=True, exist_ok=True)

bare = object.__new__(UniHIRInferencer)


def merge_fn(reflec, corr):
    return UniHIRInferencer.merge_ocr_texts(bare, reflec, corr)


def reconstruct(text: str):
    seq, boxes, pos = [], [], 0
    for m in BOX_RE.finditer(text or ""):
        seq.append("".join(CJK_RE.findall(text[pos:m.start()])))
        ch = (m.group(5) or "").strip()
        seq.append(ch)
        boxes.append((int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), ch))
        pos = m.end()
    seq.append("".join(CJK_RE.findall(text[pos:])))
    return "".join(seq), boxes


def replay(step1: str, step2: str) -> str:
    state = step1 or ""
    for chunk in re.split(r"第\d+次修正\s*\n", step2 or ""):
        if not BOX_RE.search(chunk or "") and "没有发现" not in (chunk or ""):
            continue
        reflec = "".join(f"<|box_start|>{m.group(1)},{m.group(2)},{m.group(3)},{m.group(4)},{m.group(5)}<|box_end|>"
                          for m in BOX_RE.finditer(state))
        try:
            state = merge_fn(reflec, chunk)
        except Exception:
            break
    return state


def caption(im, prompt, max_length=3072):
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    body = {"image_b64": base64.b64encode(buf.getvalue()).decode(), "prompt": prompt,
            "max_length": int(max_length), "do_sample": False, "temperature": 0.0}
    req = urllib.request.Request("http://127.0.0.1:6006/api/caption", data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=1200) as resp:
        return str(json.loads(resp.read().decode("utf-8")).get("text") or "")


def map_pred(gt_seq: str, pred_seq: str) -> dict[int, str]:
    """Per-GT-index predicted char via difflib opcodes (replace blocks map positionally)."""
    sm = difflib.SequenceMatcher(a=gt_seq, b=pred_seq, autojunk=False)
    mapping: dict[int, str] = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                mapping[i1 + k] = pred_seq[j1 + k]
        elif tag == "replace":
            for k in range(min(i2 - i1, j2 - j1)):
                mapping[i1 + k] = pred_seq[j1 + k]
    return mapping


def load_font(size):
    for fp in ("/root/Test/UniHIR/font/KaiXinSongA.ttf", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"):
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def analyze(page_id, img_path, ref_path, step1, step2, text_merge, bageln_text):
    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    ref = json.loads(Path(ref_path).read_text(encoding="utf-8"))
    gt_by_cell, ref_vis, ref_bbox = {}, {}, {}
    for c in ref["cells"]:
        if not (2 <= int(c["column"]) <= 28):
            continue
        a = c.get("alignment") or {}
        gt_by_cell[c["cell_id"]] = a.get("source_character") or a.get("character") or ""
        ref_vis[c["cell_id"]] = c.get("visual_char") or ""
        ref_bbox[c["cell_id"]] = c["bbox_px"]
    ordered = sorted(gt_by_cell, key=lambda cid: (int(cid[1:3]), int(cid.split("_R")[1])))
    gt_ids = [c for c in ordered if gt_by_cell[c]]
    gt_seq = "".join(gt_by_cell[c] for c in gt_ids)
    blanks = [c for c in ordered if not gt_by_cell[c] and not ref_vis[c]]

    seq1, boxes1 = reconstruct(step1)
    final_text = replay(step1, step2) if step2 else step1
    final_boxes = [(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), (m.group(5) or "").strip())
                   for m in BOX_RE.finditer(text_merge or final_text)]
    if not final_boxes:
        final_boxes = [(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), (m.group(5) or "").strip())
                       for m in BOX_RE.finditer(final_text)]

    step1_by_gtidx = map_pred(gt_seq, seq1)

    def box_char(bb_px, boxes):
        cx, cy = 0.5 * (bb_px[0] + bb_px[2]), 0.5 * (bb_px[1] + bb_px[3])
        for (x1, y1, x2, y2, ch) in boxes:
            if x1 / 1000 * W - 10 <= cx <= x2 / 1000 * W + 10 and y1 / 1000 * H - 10 <= cy <= y2 / 1000 * H + 10:
                return ch
        return None

    def blank_false(boxes):
        bad = []
        for cid in blanks:
            if box_char(ref_bbox[cid], boxes) is not None:
                bad.append(cid)
        return bad

    rows = {}
    for label, boxes_used in [("step1", boxes1), ("final", final_boxes)]:
        exact = variant = 0
        errors_exact, errors_variant = [], []
        for gi, cid in enumerate(gt_ids):
            bc = box_char(ref_bbox[cid], boxes_used) if label == "final" else None
            pred = bc if bc else step1_by_gtidx.get(gi, "")
            if pred == gt_by_cell[cid]:
                exact += 1
            else:
                errors_exact.append((cid, pred or "∅", gt_by_cell[cid]))
            if pred and _sim(pred) == _sim(gt_by_cell[cid]):
                variant += 1
            else:
                errors_variant.append((cid, pred or "∅", gt_by_cell[cid]))
        rows[label] = {
            "exact_correct": exact, "variant_correct": variant, "total": len(gt_ids),
            "errors_exact": errors_exact, "errors_variant": errors_variant,
            "blank_false": blank_false(boxes_used),
        }

    # BAGELN rerun blank/acc recompute (positional opcode mapping, same as step1)
    bseq, bboxes = reconstruct(bageln_text)
    bmap = map_pred(gt_seq, bseq)
    bok_exact = sum(1 for gi, cid in enumerate(gt_ids) if bmap.get(gi) == gt_by_cell[cid])
    bok_var = sum(1 for gi, cid in enumerate(gt_ids) if bmap.get(gi) and _sim(bmap[gi]) == _sim(gt_by_cell[cid]))

    print(f"\n=== {page_id} HSR audit ===")
    for label in ("step1", "final"):
        r = rows[label]
        print(f"{label}: exact {r['exact_correct']}/{r['total']}={r['exact_correct']/r['total']:.4f} "
              f"variant {_sim(None) or ''}{r['variant_correct']}/{r['total']}={r['variant_correct']/r['total']:.4f} "
              f"BlankFalse={r['blank_false']} (ok {len(blanks)-len(r['blank_false'])}/{len(blanks)})")
        print(f"  variant-errors ({len(r['errors_variant'])}): {r['errors_variant'][:25]}")
    print(f"BAGELN rerun: exact {bok_exact}/{len(gt_ids)} variant {bok_var}/{len(gt_ids)} "
          f"BlankFalse(step boxes)={blank_false(bboxes)} boxes={len(bboxes)}")

    # ---- annotated overlays (FINAL errors, variant-aware) ----
    err_map = {cid: (pred, gt) for cid, pred, gt in rows["final"]["errors_variant"]}
    ov = img.copy()
    dr = ImageDraw.Draw(ov)
    fnt = load_font(19)
    for cid, bb in ref_bbox.items():
        if cid in err_map:
            pred, gt = err_map[cid]
            dr.rectangle(bb, outline=(255, 30, 30), width=3)
            label = f"{pred}≠{gt}"
            tx = max(0, bb[0] - 4); ty = max(0, bb[1] - 20)
            dr.rectangle([tx - 1, ty - 1, tx + int(11 * len(label)) + 3, ty + 19], fill=(255, 30, 30))
            dr.text((tx + 1, ty), label, font=fnt, fill=(255, 255, 255))
    ov.save(OUT / f"{page_id}_hsr_final_errors.png")
    print(f"saved {OUT}/{page_id}_hsr_final_errors.png errors={len(err_map)}")

    # worst columns zooms (by variant error count), tight crop to the column only
    from collections import Counter

    col_err = Counter(cid[1:3] for cid in err_map)
    worst = [f"C{int(c)}" for c, _ in col_err.most_common(2)]
    for colname in worst:
        col_id = int(colname[1:])
        cs = [c for c in ref["cells"] if int(c["column"]) == col_id]
        x0 = max(0, min(c["bbox_px"][0] for c in cs) - 28)
        x1 = min(W, max(c["bbox_px"][2] for c in cs) + 28)
        y0, y1 = 30, H - 20
        crop_ov = ov.crop((x0, y0, x1, y1))
        crop_ov = crop_ov.resize((crop_ov.width * 3, crop_ov.height), Image.Resampling.LANCZOS)
        crop_ov.save(OUT / f"{page_id}_hsr_errors_{colname}.png")
        print(f"saved zoom {colname} errors={col_err[colname[1:]]}")

    return {"rows": {k: {"exact": v["exact_correct"], "variant": v["variant_correct"],
                          "total": v["total"], "blank_false": v["blank_false"],
                          "errors_variant": v["errors_variant"]} for k, v in rows.items()},
            "bageln": {"exact": bok_exact, "variant": bok_var, "blank_false": blank_false(bboxes),
                       "n_boxes": len(bboxes), "blanks_total": len(blanks)}}


def main():
    pages = {
        "FS159": ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", "/root/Test/results/demo_jobs/fed92f3822/ledger.json"),
        "FS138": ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", "/root/Test/results/demo_jobs/d9b8786cb2/ledger.json"),
    }
    summary = {}
    for page_id, (img_path, ref_path) in pages.items():
        base = Path(f"/root/bagel_exp/hsr_native/{page_id}")
        step1 = (base.parent / f"{page_id}_step1.txt").read_text(encoding="utf-8")
        step2 = (base.parent / f"{page_id}_step2.txt").read_text(encoding="utf-8")
        merge = (base.parent / f"{page_id}_merge.txt").read_text(encoding="utf-8")
        print(f"{page_id}: BAGELN draft txt exists={ (OUT / f'{page_id}_bageln_draft.txt').exists() }", flush=True)
        cached = OUT / f"{page_id}_bageln_draft.txt"
        if cached.exists():
            bageln_text = cached.read_text(encoding="utf-8")
        else:
            bageln_text = caption(Image.open(img_path).convert("RGB"), "请对图中破损位置进行定位，并输出破损定位图。", max_length=3072)
            cached.write_text(bageln_text, encoding="utf-8")
        summary[page_id] = analyze(page_id, img_path, ref_path, step1, step2, merge, bageln_text)
    (OUT / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE audit ->", OUT / "audit_summary.json", flush=True)


if __name__ == "__main__":
    main()
