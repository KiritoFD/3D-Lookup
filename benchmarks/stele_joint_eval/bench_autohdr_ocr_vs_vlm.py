"""Benchmark AutoHDR reg_model (and RapidOCR) vs Qwen3.8-27B VLM on FS_12_159_2.

Uses the exact 466 AutoHDR+DINO fused single-char boxes from `auto_dgl_vlm_qwen_fs159/ledger.json`,
runs AutoHDR `reg_model` (inverted grayscale, 96x96 padded, top-10 probabilities), runs
`JointRetriever` + `retrieve_and_align` with ZERO VLM calls, and compares timing, retrieval score,
top-1 / top-10 accuracy, and column-by-column readability against VLM Pass1 & Stage 3v2.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
AUTOHDR_ROOT = Path("/root/bagel_exp/AutoHDR")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(AUTOHDR_ROOT))

from benchmarks.stele_joint_eval.agent_v5_core import retrieve_and_align, update_visual_consensus
from benchmarks.stele_joint_eval.chinese_variants import prefer_traditional_glyph
from benchmarks.stele_joint_eval.edge_agent_v9 import bridge_anchored_gaps_v9, bridge_cross_col_tails_v9
from benchmarks.stele_joint_eval.edge_ooc_reasoner import infer_doc_juan_context
from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import _add_observation
from utils.recognition import batch_char_recog_exe
from utils.reg_wrapper import reg_model


def _trad_eq(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    ta = prefer_traditional_glyph([a]) or a
    tb = prefer_traditional_glyph([b]) or b
    if ta == tb:
        return True
    return prefer_traditional_glyph([a, b]) in (ta, tb) and (ta == b or tb == a)


def run_autohdr_reg(img_path: Path, boxes: list[list[int]], bs: int = 64):
    import torch
    t_start = time.perf_counter()
    char_dict = (AUTOHDR_ROOT / "ckpt/dic_31524.txt").read_text(encoding="utf-8").splitlines()
    # Official AutoHDR polarity: invert RGB -> grayscale (black ink on white background)
    rgb = np.asarray(Image.open(img_path).convert("RGB"))
    inv_gray = cv2.cvtColor(255 - rgb, cv2.COLOR_RGB2GRAY)
    char_ims = [inv_gray[y0:y1, x0:x1] for x0, y0, x1, y1 in boxes]

    model = reg_model(str(AUTOHDR_ROOT / "dist/reg_model"))
    model.start()
    t_inf0 = time.perf_counter()
    try:
        # Run first tiny call to include model warmup, then measure full pass
        device = "cuda" if torch.cuda.is_available() else "cpu"
        out_chars, out_probs = batch_char_recog_exe(model, device, char_dict, char_ims, bs=bs)
    finally:
        model.cleanup()
    t_inf = time.perf_counter() - t_inf0
    t_tot = time.perf_counter() - t_start
    return out_chars, out_probs, {"total_s": round(t_tot, 2), "infer_s": round(t_inf, 2)}


def main():
    img_path = Path("/root/Test/UniHIR/examples/FS_12_159_2.jpg")
    v1_led_p = Path("/root/bagel_exp/qwen21_lora/auto_dgl_vlm_qwen_fs159/ledger.json")
    v2_led_p = Path("/root/bagel_exp/qwen21_lora/auto_dgl_vlm_qwen_fs159_v2/ledger_v2.json")
    chunks_p = Path("/root/eval_work/results/qwen38_27b/_merged_chunks.jsonl")
    out_dir = Path("/root/bagel_exp/qwen21_lora/autohdr_ocr_bench")
    out_dir.mkdir(parents=True, exist_ok=True)

    v1_led = json.loads(v1_led_p.read_text(encoding="utf-8"))
    v2_led = json.loads(v2_led_p.read_text(encoding="utf-8")) if v2_led_p.exists() else v1_led
    cells_ref = v2_led["cells"]
    boxes = [c["bbox_px"] for c in cells_ref]

    print(f"[AutoHDR reg_model] Running on {len(boxes)} single-char boxes (inverted polarity)...", flush=True)
    out_chars, out_probs, reg_timing = run_autohdr_reg(img_path, boxes, bs=64)
    print(f"[AutoHDR reg_model] DONE: {reg_timing}", flush=True)

    # Also test RAW polarity on first 30 to double check polarity sanity? Skip extra spawn, verify C02 top-1!
    by_col_ref: dict[int, list[tuple[dict, list[str], list[float]]]] = {}
    ocr_cells = []
    for c_ref, top10_c, top10_p in zip(cells_ref, out_chars, out_probs):
        nc = {
            "cell_id": c_ref["cell_id"],
            "column": c_ref["column"],
            "row": c_ref["row"],
            "bbox_px": list(c_ref["bbox_px"]),
            "auto_score": c_ref.get("auto_score", 0.0),
            "dino_score": c_ref.get("dino_score", 0.0),
            "blue_frac": c_ref.get("blue_frac", 0.0),
            "is_candidate": c_ref.get("is_candidate", False),
            "box_source": c_ref.get("box_source"),
            "gate_source": c_ref.get("gate_source"),
            "geometry_version": 10,
            "occupancy": "expected_glyph",
            "observations": [],
            "text_hypotheses": [],
            "alignment": None,
            "disposition": "hold",
            "top10_chars": top10_c,
            "top10_probs": [round(float(p), 4) for p in top10_p],
        }
        ch1, p1 = top10_c[0], float(top10_p[0])
        # Keep char even on low prob? Record char if prob >= 0.05 so retriever sees weak cues too
        ch_rec = ch1 if p1 >= 0.05 else None
        st = "intact" if (ch_rec and not nc["is_candidate"]) else ("partial" if ch_rec else "erased")
        _add_observation(nc, f"autohdr_reg_{nc['cell_id']}", "column_read", {"char": ch_rec, "status": st, "conf": p1})
        ocr_cells.append(nc)
        by_col_ref.setdefault(nc["column"], []).append((c_ref, top10_c, top10_p))

    update_visual_consensus(ocr_cells)

    print("\n=== AutoHDR OCR raw column strings vs VLM Pass1 ===")
    v1_by_col: dict[int, list[dict]] = {}
    for c in v1_led["cells"]:
        v1_by_col.setdefault(c["column"], []).append(c)
    for cid in sorted(by_col_ref):
        o_s = "".join((t[0] if float(p[0]) >= 0.05 else "□") for _, t, p in by_col_ref[cid])
        v_s = "".join((c.get("visual_char") or "□") for c in v1_by_col[cid])
        if cid in (1, 2, 6, 12, 16, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29):
            print(f"  C{cid:02d} OCR: {o_s}")
            print(f"  C{cid:02d} VLM: {v_s}")

    # Evaluate Top-1 & Top-10 accuracy against reference aligned sutra chars (C02-C26)
    def eval_group(col_lo: int, col_hi: int, label: str):
        n = t1 = t10 = d_n = d_t1 = d_t10 = v_t1 = 0
        for nc, c_ref, c_v1 in zip(ocr_cells, cells_ref, v1_led["cells"]):
            if not (col_lo <= nc["column"] <= col_hi):
                continue
            gt = c_ref.get("aln_trad")
            if not gt:
                continue
            n += 1
            hit1 = _trad_eq(nc["top10_chars"][0], gt)
            hit10 = any(_trad_eq(x, gt) for x in nc["top10_chars"])
            vhit = _trad_eq(c_v1.get("visual_char"), gt)
            if hit1:
                t1 += 1
            if hit10:
                t10 += 1
            if vhit:
                v_t1 += 1
            if nc["is_candidate"]:
                d_n += 1
                if hit1:
                    d_t1 += 1
                if hit10:
                    d_t10 += 1
        print(
            f"  {label:<18} (n={n:3d}): AutoHDR top1={t1/max(1,n):.3f} top10={t10/max(1,n):.3f} | "
            f"VLM_p1 top1={v_t1/max(1,n):.3f} | dmg(n={d_n:2d}) AutoHDR top1={d_t1/max(1,d_n):.3f} top10={d_t10/max(1,d_n):.3f}"
        )

    print("\n=== Accuracy vs Aligned Sutra GT ===")
    eval_group(2, 20, "C02-C20 mild")
    eval_group(21, 26, "C21-C26 heavy")
    eval_group(2, 26, "C02-C26 overall")

    # Run blind JointRetriever + retrieve_and_align using AutoHDR OCR ONLY (ZERO VLM!)
    print(f"\n[Retrieval] Running blind JointRetriever on AutoHDR OCR output...", flush=True)
    t_r = time.perf_counter()
    ret = JointRetriever(chunks_p)
    t_load = time.perf_counter() - t_r
    t_a = time.perf_counter()
    align_res = retrieve_and_align(ocr_cells, ret, extrapolate_boundaries=True)
    t_aln = time.perf_counter() - t_a
    best = align_res.get("best")
    aln_info = {"doc_id": None, "title": None, "juan_full": None, "score": 0.0}
    if best:
        anc_off = best.text_offset + (best.pairs[0][1] if best.pairs else 0)
        jc = infer_doc_juan_context(chunks_p, best.doc_id, anc_off)
        aln_info = {"doc_id": best.doc_id, "title": jc.get("title"), "juan_full": jc.get("juan_full"), "score": round(best.score, 2)}
        # Bridge gaps on merged window just like Stage 3
        doc_cs = sorted([d for d in ret.docs if d.get("doc_id") == best.doc_id], key=lambda d: str(d.get("chunk_id") or ""))
        if doc_cs:
            best_cid = getattr(best, "chunk_id", None)
            c_idx = next((i for i, d in enumerate(doc_cs) if best_cid and d.get("chunk_id") == best_cid), None)
            if c_idx is None:
                pr = "".join(str((c.get("alignment") or {}).get("character") or "") for c in ocr_cells)
                c_idx = max(range(len(doc_cs)), key=lambda i: sum(1 for k in range(0, max(1, len(pr) - 3), 2) if pr[k:k+4] in (doc_cs[i].get("text") or "")))
            win = doc_cs[max(0, c_idx - 2):min(len(doc_cs), c_idx + 6)]
            merged = ""
            for wd in win:
                wt = str(wd.get("text") or "")
                if not merged:
                    merged = wt
                    continue
                ov = 0
                for ol in range(min(220, len(merged), len(wt)), 15, -1):
                    if merged.endswith(wt[:ol]):
                        ov = ol
                        break
                merged += wt[ov:]
            if merged:
                bridge_anchored_gaps_v9(ocr_cells, merged, doc_id=best.doc_id, max_gap=12)
                bridge_cross_col_tails_v9(ocr_cells, merged, doc_id=best.doc_id, max_gap=10)

    print(f"[Retrieval] load={t_load:.1f}s align={t_aln:.1f}s -> {aln_info}", flush=True)
    n_aln_by_col = {}
    for c in ocr_cells:
        if (c.get("alignment") or {}).get("character"):
            n_aln_by_col[c["column"]] = n_aln_by_col.get(c["column"], 0) + 1
    total_aln = sum(n_aln_by_col.values())
    print(f"Total aligned cells (AutoHDR OCR -> Retriever): {total_aln}/466")
    print("Per-col aligned C20-C29:", {k: n_aln_by_col.get(k, 0) for k in range(20, 30)})
    print("\n=== AutoHDR OCR + Retrieval final C21-C29 ===")
    by_col_o = {}
    for c in ocr_cells:
        by_col_o.setdefault(c["column"], []).append(c)
    for cid in range(21, 30):
        cl = by_col_o.get(cid, [])
        aln_s = "".join((prefer_traditional_glyph([(c.get("alignment") or {}).get("character")]) if (c.get("alignment") or {}).get("character") else ".") for c in cl)
        rec_s = "".join((prefer_traditional_glyph([(c.get("alignment") or {}).get("character")]) if (c.get("alignment") or {}).get("character") else (c["top10_chars"][0] if float(c["top10_probs"][0]) >= 0.05 else "□")) for c in cl)
        print(f"  C{cid:02d} ALN: {aln_s}")
        print(f"  C{cid:02d} REC: {rec_s}")

    # Build ready-to-use ZERO-VLM ledger!
    slots = []
    for c in ocr_cells:
        aln = (c.get("alignment") or {}).get("character")
        vis = c.get("visual_char")
        rec = (prefer_traditional_glyph([aln]) or aln) if aln else vis
        if c["is_candidate"] and rec and len(rec) == 1:
            # Filter obvious blank false positives under C29 if top1 prob < 0.08 and unaligned
            if not aln and float(c["top10_probs"][0]) < 0.08:
                c["disposition"] = "hold"
                continue
            c["recovered_character"] = rec
            c["disposition"] = "submit"
            slots.append({
                "cell_id": c["cell_id"],
                "bbox": c["bbox_px"],
                "cell_bbox": c["bbox_px"],
                "glyph_bbox": c["bbox_px"],
                "damage_type": "erased" if not vis else "partial",
                "observed_character": vis,
                "recovered_character": rec,
                "disposition": "submit",
                "evidence_type": "autohdr_ocr+align" if aln else "autohdr_ocr_only",
                "confidence": round(float(c["top10_probs"][0]), 3),
                "dino_score": c["dino_score"],
                "blue_frac": c["blue_frac"],
                "box_source": c["box_source"],
                "gate_source": c["gate_source"],
            })

    summary = {
        "autohdr_reg_timing": reg_timing,
        "retriever_load_s": round(t_load, 2),
        "retriever_align_s": round(t_aln, 2),
        "alignment": aln_info,
        "total_aligned_cells": total_aln,
        "submit_slots": len(slots),
    }
    (out_dir / "autohdr_ocr_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "autohdr_ocr_ledger.json").write_text(json.dumps({
        "image": str(img_path),
        "boxing": v1_led.get("boxing"),
        "alignment": aln_info,
        "cells": ocr_cells,
        "slots": slots,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("BENCH_DONE:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
