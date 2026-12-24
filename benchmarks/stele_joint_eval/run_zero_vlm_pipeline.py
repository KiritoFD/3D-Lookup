"""ZERO-VLM stele restoration pipeline:
  AutoHDR det + DINO -> DGL -> AutoHDR reg_model + JointRetriever -> Qwen-Image-2.1 (run4 LoRA)

No VLM calls whatsoever. Uses deterministic rules for unaligned edge candidates:
  - Keep aligned body cells (`C02-C28`) using traditional-normalized corpus char.
  - Keep unaligned candidates if DGL blue mask confirms damage (`blue_frac >= 0.15`) OR
    AutoHDR OCR is confident (`top1_prob >= 0.10`); drop pure blank-stone false positives
    (e.g. `C29 R07-R09` where `blue_frac == 0` and `top1_prob < 0.05`).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.stage3_final_fulltext_vlm import to_trad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="/root/Test/UniHIR/examples/FS_12_159_2.jpg")
    ap.add_argument("--ocr-ledger", type=Path, default=Path("/root/bagel_exp/qwen21_lora/autohdr_ocr_bench/autohdr_ocr_ledger.json"))
    ap.add_argument("--lora-path", default="/root/bagel_exp/qwen21_lora/run4_simkai_v3_512_r16/lora_step_00600.safetensors")
    ap.add_argument("--v3-dir", type=Path, default=Path("/root/bagel_exp/qwen21_lora/auto_dgl_vlm_qwen_fs159_v3"))
    ap.add_argument("--unihir-compare", default="/root/Test/results/demo_jobs/97bec79166/M4_stele.png")
    ap.add_argument("--out-dir", type=Path, default=Path("/root/bagel_exp/qwen21_lora/zero_vlm_ocr_qwen_fs159"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = Image.open(args.image).convert("RGB")
    W, H = raw.size

    led = json.loads(args.ocr_ledger.read_text(encoding="utf-8"))
    cells = led["cells"]
    by_col: dict[int, list[dict]] = {}
    slots = []
    dropped = []

    for c in cells:
        by_col.setdefault(c["column"], []).append(c)
        aln_ch = (c.get("alignment") or {}).get("character")
        top1 = c["top10_chars"][0] if c.get("top10_chars") else None
        p1 = float(c["top10_probs"][0]) if c.get("top10_probs") else 0.0
        bf = float(c.get("blue_frac", 0.0))

        if aln_ch:
            fc = to_trad(aln_ch)
            src = "autohdr+corpus"
        else:
            fc = to_trad(top1) if top1 else None
            src = "autohdr_ocr_edge"

        c["recovered_character"] = fc
        if c.get("is_candidate") and fc and len(fc) == 1:
            if not aln_ch and bf < 0.15 and p1 < 0.10:
                c["disposition"] = "hold"
                c["evidence_type"] = "drop_blank_fp"
                dropped.append({"cell_id": c["cell_id"], "top1": top1, "prob": round(p1, 3), "blue": round(bf, 3)})
                continue
            c["disposition"] = "submit"
            c["evidence_type"] = src
            slots.append({
                "cell_id": c["cell_id"],
                "bbox": list(c["bbox_px"]),
                "cell_bbox": list(c["bbox_px"]),
                "glyph_bbox": list(c["bbox_px"]),
                "damage_type": "erased" if p1 < 0.08 else "partial",
                "observed_character": top1 if p1 >= 0.05 else None,
                "recovered_character": fc,
                "disposition": "submit",
                "evidence_type": src,
                "confidence": round(p1, 3),
                "dino_score": c.get("dino_score", 0.0),
                "blue_frac": bf,
                "box_source": c.get("box_source"),
                "gate_source": c.get("gate_source"),
            })
        else:
            c["disposition"] = "hold"
            c["evidence_type"] = "hold_intact" if not c.get("is_candidate") else "hold_empty"

    # Save full text
    lines = []
    for cid in sorted(by_col):
        by_col[cid].sort(key=lambda x: x["row"])
        s = "".join(
            (c["recovered_character"] if c["disposition"] != "hold" or (c.get("alignment") or {}).get("character") or float((c.get("top10_probs") or [0])[0]) >= 0.08 else "□")
            for c in by_col[cid]
        )
        lines.append(f"C{cid:02d}: {s}")
    full_txt = "\n".join(lines)
    (out_dir / "zero_vlm_full_text.txt").write_text(full_txt, encoding="utf-8")

    led["slots"] = slots
    led["stage3_version"] = "zero_vlm_autohdr_ocr_plus_retrieval"
    led["dropped_blank_fp"] = dropped
    ledger_p = out_dir / "ledger_zero_vlm.json"
    ledger_p.write_text(json.dumps(led, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[ZeroVLM] submit={len(slots)}, dropped_blank_fp={dropped}", flush=True)
    print(f"  C01: {lines[0]}", flush=True)
    print(f"  C29: {lines[-1]}", flush=True)
    print(f"  C29 submit slots: {[(s['cell_id'], s['recovered_character'], s['confidence'], round(s['blue_frac'],2)) for s in slots if s['cell_id'].startswith('C29')]}", flush=True)

    # Run Stage 4: Qwen-Image-2.1 run4 LoRA
    q_dir = out_dir / "qwen_outputs"
    q_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u",
        str(REPO_ROOT / "benchmarks/stele_joint_eval/degradation_sim/qwen21_pipeline_restore.py"),
        "--image", args.image,
        "--ledger", str(ledger_p),
        "--gate-mode", "as_saved",
        "--lora-path", args.lora_path,
        "--unihir-local", args.unihir_compare,
        "--unihir-full", args.unihir_compare,
        "--out-dir", str(q_dir),
        "--size", "512", "--fov-scale", "3.2", "--alpha", "16.0", "--steps", "8", "--seed", "42",
    ]
    print(f"[Stage 4] Running Qwen-Image-2.1 on {len(slots)} ZERO-VLM submit slots...", flush=True)
    subprocess.run(cmd, check=True)

    zv_edit = Image.open(q_dir / "fs159_qwen21_boxes_only.png").convert("RGB")
    zv_nb = Image.open(q_dir / "fs159_qwen21_neighborhood_blend.png").convert("RGB")
    v3_nb = Image.open(args.v3_dir / "qwen_outputs/fs159_qwen21_neighborhood_blend.png").convert("RGB") if (args.v3_dir / "qwen_outputs/fs159_qwen21_neighborhood_blend.png").exists() else raw
    m4 = Image.open(args.unihir_compare).convert("RGB").resize((W, H), Image.Resampling.LANCZOS) if Path(args.unihir_compare).exists() else raw

    # Copy top-level convenience PNGs
    zv_edit.save(out_dir / "zero_vlm_edit_box.png")
    zv_nb.save(out_dir / "zero_vlm_nb_blend.png")

    # Zoom compare (left_bot C24-C29 + left_top C20-C28 + right edge C01)
    regions = [
        ("left_bot_C24_C29", (50, 360, 560, 990)),
        ("left_top_C20_C28", (100, 30, 680, 460)),
    ]
    cols = [("RAW", raw), ("ZeroVLM_edit", zv_edit), ("ZeroVLM_nb", zv_nb), ("V3_nb(w/VLM)", v3_nb), ("Online_M4", m4)]
    zw, zh = 360, 400
    z = Image.new("RGB", (zw * len(cols), (zh + 26) * len(regions)), (16, 16, 16))
    zd = ImageDraw.Draw(z)
    for ri, (rn, bx) in enumerate(regions):
        y0 = ri * (zh + 26)
        for ci, (cn, im) in enumerate(cols):
            x0 = ci * zw
            zd.text((x0 + 6, y0 + 5), f"{rn} | {cn}", fill=(255, 230, 120))
            z.paste(im.crop(bx).resize((zw, zh), Image.Resampling.LANCZOS), (x0, y0 + 26))
    z.save(out_dir / "zero_vlm_vs_v3_zoom.jpg", quality=92)

    tw, th = 1100, int(round(1100 * H / W))
    g = Image.new("RGB", (tw * 2, (th + 28) * 2), (16, 16, 16))
    gd = ImageDraw.Draw(g)
    for i, (lbl, im) in enumerate([
        ("RAW FS_12_159_2", raw),
        (f"ZERO-VLM: AutoHDR OCR + Retrieval ({len(slots)} slots) + Qwen21 edit_box", zv_edit),
        (f"ZERO-VLM: AutoHDR OCR + Retrieval ({len(slots)} slots) + Qwen21 nb_blend", zv_nb),
        ("V3 (with VLM, C29 skipped) vs Zero-VLM left edge", v3_nb),
    ]):
        px, py = (i % 2) * tw, (i // 2) * (th + 28)
        gd.text((px + 8, py + 6), lbl, fill=(255, 230, 120))
        g.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (px, py + 28))
    g.save(out_dir / "zero_vlm_vs_v3_full.jpg", quality=92)

    print(f"ZERO_VLM_ALL_DONE in {time.perf_counter()-t0:.1f}s (submit={len(slots)})", flush=True)


if __name__ == "__main__":
    main()
