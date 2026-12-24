"""Closed-loop Pass 2 experiment:
Feed `pass1_hybrid_nb.png` BACK through the entire system:
  1) Stage 1: AutoHDR `det_model` (if available) -> clean single-char detection count vs Pass 1 (437)
  2) Stage 2: Live UniHIR DGL (/api/dgl) -> blue damage boxes & pixel count vs Pass 1 (86 / 268,961)
  3) Stage 3: AutoHDR `reg_model` -> Top-1 / Top-10 OCR accuracy vs Pass 1 (74.3% / 84.9%)
     + JointRetriever blind score vs Pass 1 (639.4)
  4) Stage 4: Optional Pass 2 Qwen-Image-2.1 refinement on remaining DGL-flagged / OCR-mismatched slots
     + full visual side-by-side comparison (`RAW | Pass 1 DGL | Pass 2 DGL | Pass 1 nb | Pass 2 nb`).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, "/root/bagel_exp")

from benchmarks.stele_joint_eval.auto_dgl_vlm_qwen_pipeline import call_dgl
from benchmarks.stele_joint_eval.bench_autohdr_ocr_vs_vlm import _trad_eq, run_autohdr_reg
from benchmarks.stele_joint_eval.stage3_final_fulltext_vlm import to_trad


def _run_det_count(img_path: Path, port: int = 12348) -> dict:
    det_bin = Path("/root/bagel_exp/AutoHDR/dist/det_model/det_model")
    if not det_bin.exists():
        return {"error": "det_model missing"}
    import socket
    from run_autohdr_det import run_detector

    proc = None
    try:
        s = socket.socket()
        already_up = (s.connect_ex(("127.0.0.1", port)) == 0)
        s.close()
        if not already_up:
            proc = subprocess.Popen(
                [str(det_bin)],
                cwd=str(det_bin.parent.parent.parent),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            for _ in range(60):
                s = socket.socket()
                ok = (s.connect_ex(("127.0.0.1", port)) == 0)
                s.close()
                if ok:
                    break
                time.sleep(0.5)
        t0 = time.perf_counter()
        boxes, scores, _ = run_detector(str(img_path), port=port)
        return {
            "n_det": int(len(boxes)),
            "mean_score": round(float(scores.mean()), 4) if len(scores) else 0.0,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
    except Exception as exc:
        return {"error": str(exc)}
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except Exception:
                proc.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-image", default="/root/Test/UniHIR/examples/FS_12_159_2.jpg")
    ap.add_argument("--pass1-image", default="/root/bagel_exp/qwen21_lora/hybrid_v4_iter/pass1_hybrid_nb.png")
    ap.add_argument("--pass1-dgl-mask", default="/root/bagel_exp/qwen21_lora/auto_dgl_vlm_qwen_fs159/dgl_mask.png")
    ap.add_argument("--pass1-ledger", default="/root/bagel_exp/qwen21_lora/hybrid_v4_iter/hybrid_v4_pass1_ledger.json")
    ap.add_argument("--unihir-endpoint", default="http://127.0.0.1:6006")
    ap.add_argument("--lora-path", default="/root/bagel_exp/qwen21_lora/run4_simkai_v3_512_r16/lora_step_00600.safetensors")
    ap.add_argument("--out-dir", type=Path, default=Path("/root/bagel_exp/qwen21_lora/hybrid_v4_iter/pass2"))
    ap.add_argument("--run-stage4", action="store_true")
    ap.add_argument("--dgl-thr", type=float, default=0.25)
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = Image.open(args.raw_image).convert("RGB")
    p1_img = Image.open(args.pass1_image).convert("RGB")
    W, H = raw.size
    p1_led = json.loads(Path(args.pass1_ledger).read_text(encoding="utf-8"))
    cells = p1_led["cells"]
    boxes = [c["bbox_px"] for c in cells]

    # Build GT char map from Pass 1 final ledger (C02-C28 corpus-aligned + C29 clean VLM)
    p1_slot_map = {s["cell_id"]: s["recovered_character"] for s in p1_led["slots"]}
    gt_map = {}
    for c in cells:
        aln = (c.get("alignment") or {}).get("character")
        if aln:
            gt_map[c["cell_id"]] = to_trad(aln)
        elif c["cell_id"] in p1_slot_map:
            gt_map[c["cell_id"]] = p1_slot_map[c["cell_id"]]

    # 1) Pass 2 AutoHDR det_model check
    print("[Pass2-Stage1] Running AutoHDR det_model on pass1_hybrid_nb.png ...", flush=True)
    det2 = _run_det_count(Path(args.pass1_image))
    print(f"[Pass2-Stage1] det_model: {det2} (vs Pass1 RAW: 437)", flush=True)

    # 2) Pass 2 Live DGL check
    print("[Pass2-Stage2] Calling live DGL on pass1_hybrid_nb.png ...", flush=True)
    dgl1_m = np.asarray(Image.open(args.pass1_dgl_mask).convert("L").resize((W, H), Image.Resampling.NEAREST)) > 127
    dgl2_img, dgl2_draft, dgl2_info = call_dgl(args.unihir_endpoint, p1_img, steps=30, seed=42)
    dgl2_img = dgl2_img.resize((W, H), Image.Resampling.NEAREST)
    dgl2_img.save(out_dir / "pass2_dgl_mask.png")
    dgl2_draft.save(out_dir / "pass2_dgl_draft.png")
    dgl2_m = np.asarray(dgl2_img) > 127

    p1_px, p2_px = int(dgl1_m.sum()), int(dgl2_m.sum())
    c_p1_blue = c_p2_blue = 0
    for c in cells:
        x0, y0, x1, y1 = c["bbox_px"]
        b1 = float(dgl1_m[y0:y1, x0:x1].mean())
        b2 = float(dgl2_m[y0:y1, x0:x1].mean())
        c["blue_frac_p1"] = round(b1, 4)
        c["blue_frac_p2"] = round(b2, 4)
        if b1 >= args.dgl_thr:
            c_p1_blue += 1
        if b2 >= args.dgl_thr:
            c_p2_blue += 1
    print(f"[Pass2-Stage2] DGL pixels: {p1_px:,} -> {p2_px:,} ({(p2_px-p1_px)/max(1,p1_px)*100:+.1f}%) | "
          f"boxes={dgl2_info.get('boxes')} (vs 86) | cells>=0.25: {c_p1_blue} -> {c_p2_blue}", flush=True)

    # 3) Pass 2 AutoHDR reg_model OCR accuracy check!
    print("[Pass2-Stage3] Running AutoHDR reg_model on pass1_hybrid_nb.png (466 boxes) ...", flush=True)
    out_c2, out_p2, reg_t2 = run_autohdr_reg(Path(args.pass1_image), boxes, bs=64)
    print(f"[Pass2-Stage3] reg_model done: {reg_t2}", flush=True)

    def _score_range(c_lo, c_hi, only_cand=False, label=""):
        n = t1_p1 = t1_p2 = t10_p1 = t10_p2 = 0
        for c, oc2, op2 in zip(cells, out_c2, out_p2):
            if not (c_lo <= c["column"] <= c_hi):
                continue
            if only_cand and not c.get("is_candidate"):
                continue
            gt = gt_map.get(c["cell_id"])
            if not gt:
                continue
            n += 1
            if _trad_eq(c["top10_chars"][0], gt):
                t1_p1 += 1
            if any(_trad_eq(x, gt) for x in c["top10_chars"]):
                t10_p1 += 1
            if _trad_eq(oc2[0], gt):
                t1_p2 += 1
            if any(_trad_eq(x, gt) for x in oc2):
                t10_p2 += 1
        res = {
            "n": n,
            "p1_top1": round(t1_p1 / max(1, n), 4),
            "p2_top1": round(t1_p2 / max(1, n), 4),
            "delta_top1_pp": round((t1_p2 - t1_p1) / max(1, n) * 100, 2),
            "p1_top10": round(t10_p1 / max(1, n), 4),
            "p2_top10": round(t10_p2 / max(1, n), 4),
        }
        print(f"  OCR {label:<20} n={n:3d}: top1 {res['p1_top1']:.3f} -> {res['p2_top1']:.3f} ({res['delta_top1_pp']:+.1f}pp) | "
              f"top10 {res['p1_top10']:.3f} -> {res['p2_top10']:.3f}", flush=True)
        return res

    ocr_metrics = {
        "C02_C20_all": _score_range(2, 20, False, "C02-C20 all"),
        "C21_C28_heavy": _score_range(21, 28, False, "C21-C28 heavy"),
        "C02_C28_all": _score_range(2, 28, False, "C02-C28 overall"),
        "repaired_cands": _score_range(2, 28, True, "repaired cands"),
    }

    # Check specific key left columns read by AutoHDR reg_model on Pass 1 output!
    by_col = {}
    for c, oc2, op2 in zip(cells, out_c2, out_p2):
        c["p2_top1"] = oc2[0]
        c["p2_prob1"] = round(float(op2[0]), 4)
        by_col.setdefault(c["column"], []).append(c)
    print("\n=== AutoHDR OCR reading of Pass 1 restored image (C21-C29) ===")
    for cid in range(21, 30):
        cl = sorted(by_col.get(cid, []), key=lambda x: x["row"])
        s1 = "".join((x["top10_chars"][0] if float(x["top10_probs"][0]) >= 0.05 else "□") for x in cl)
        s2 = "".join((x["p2_top1"] if float(x["p2_prob1"]) >= 0.05 else "□") for x in cl)
        print(f"  C{cid:02d} RAW: {s1}")
        print(f"  C{cid:02d} P1 : {s2}")

    # Build DGL comparison image (Pass 1 vs Pass 2)
    def _blue_ov(im: Image.Image, m: np.ndarray, title: str):
        arr = np.asarray(im, dtype=np.float32).copy()
        arr[m, 0] *= 0.30; arr[m, 1] *= 0.30; arr[m, 2] = arr[m, 2] * 0.30 + 255 * 0.70
        ov = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        return ov

    tw, th = 1100, int(round(1100 * H / W))
    dgl_sheet = Image.new("RGB", (tw * 2, th + 30), (16, 16, 16))
    dd = ImageDraw.Draw(dgl_sheet)
    dd.text((8, 6), f"Pass 1 DGL on RAW (boxes=86, px={p1_px:,}, cells>=0.25={c_p1_blue})", fill=(255, 230, 120))
    dgl_sheet.paste(_blue_ov(raw, dgl1_m, "").resize((tw, th), Image.Resampling.LANCZOS), (0, 30))
    dd.text((tw + 8, 6), f"Pass 2 DGL on pass1_hybrid_nb (boxes={dgl2_info.get('boxes')}, px={p2_px:,}, cells>=0.25={c_p2_blue})", fill=(255, 230, 120))
    dgl_sheet.paste(_blue_ov(p1_img, dgl2_m, "").resize((tw, th), Image.Resampling.LANCZOS), (tw, 30))
    dgl_sheet.save(out_dir / "pass1_vs_pass2_dgl.jpg", quality=92)

    # 4) Decide which cells STILL look damaged on Pass 2 -> run Pass 2 Qwen-Image-2.1 refinement!
    p2_slots = []
    for c in cells:
        if c["cell_id"] not in p1_slot_map:
            continue
        gt = p1_slot_map[c["cell_id"]]
        need_p2 = (c["blue_frac_p2"] >= args.dgl_thr) or (not _trad_eq(c["p2_top1"], gt))
        if need_p2:
            p2_slots.append({
                "cell_id": c["cell_id"],
                "bbox": list(c["bbox_px"]),
                "cell_bbox": list(c["bbox_px"]),
                "glyph_bbox": list(c["bbox_px"]),
                "damage_type": "partial",
                "observed_character": c["p2_top1"],
                "recovered_character": gt,
                "disposition": "submit",
                "evidence_type": "pass2_refine",
                "confidence": c["p2_prob1"],
                "blue_frac": c["blue_frac_p2"],
            })
    print(f"\n[Pass2-Plan] Remaining slots needing Pass 2 refine (DGL>=0.25 OR OCR!=target): {len(p2_slots)} / {len(p1_slot_map)}", flush=True)
    p2_led_p = out_dir / "pass2_refine_ledger.json"
    p2_led_p.write_text(json.dumps({"image": str(args.pass1_image), "cells": cells, "slots": p2_slots}, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics = {
        "det_model_pass1": 437,
        "det_model_pass2": det2,
        "dgl_pass1": {"boxes": 86, "pixels": p1_px, "cells_ge_025": c_p1_blue},
        "dgl_pass2": {"boxes": dgl2_info.get("boxes"), "pixels": p2_px, "cells_ge_025": c_p2_blue, "wall_s": dgl2_info.get("wall_s")},
        "dgl_pixel_reduction_pct": round((p1_px - p2_px) / max(1, p1_px) * 100, 1),
        "ocr_metrics": ocr_metrics,
        "ocr_pass2_timing": reg_t2,
        "pass2_refine_slots": len(p2_slots),
    }

    if args.run_stage4 and p2_slots:
        q_dir = out_dir / "qwen_pass2"
        q_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-u",
            str(REPO_ROOT / "benchmarks/stele_joint_eval/degradation_sim/qwen21_pipeline_restore.py"),
            "--image", args.pass1_image,
            "--ledger", str(p2_led_p),
            "--gate-mode", "as_saved",
            "--lora-path", args.lora_path,
            "--unihir-local", args.pass1_image,
            "--unihir-full", args.pass1_image,
            "--out-dir", str(q_dir),
            "--size", "512", "--fov-scale", "3.2", "--alpha", "16.0", "--steps", "8", "--seed", "123",
        ]
        print(f"[Pass2-Stage4] Running Qwen-Image-2.1 Pass 2 refinement on {len(p2_slots)} slots...", flush=True)
        subprocess.run(cmd, check=True)
        p2_nb = Image.open(q_dir / "fs159_qwen21_neighborhood_blend.png").convert("RGB")
        p2_nb.save(out_dir / "pass2_final_nb.png")

        # Full & Zoom comparisons
        m4 = Image.open("/root/Test/results/demo_jobs/97bec79166/M4_stele.png").convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
        regions = [
            ("left_bot_C24_C29", (50, 360, 560, 990)),
            ("left_top_C20_C28", (100, 30, 680, 460)),
        ]
        cols = [("RAW", raw), ("Pass1_DGL", _blue_ov(raw, dgl1_m, "")), ("Pass2_DGL", _blue_ov(p1_img, dgl2_m, "")), ("Pass1_nb", p1_img), ("Pass2_nb", p2_nb)]
        zw, zh = 340, 380
        z = Image.new("RGB", (zw * len(cols), (zh + 26) * len(regions)), (16, 16, 16))
        zd = ImageDraw.Draw(z)
        for ri, (rn, bx) in enumerate(regions):
            y0 = ri * (zh + 26)
            for ci, (cn, im) in enumerate(cols):
                x0 = ci * zw
                zd.text((x0 + 6, y0 + 5), f"{rn} | {cn}", fill=(255, 230, 120))
                z.paste(im.crop(bx).resize((zw, zh), Image.Resampling.LANCZOS), (x0, y0 + 26))
        z.save(out_dir / "pass1_vs_pass2_zoom.jpg", quality=92)

        g = Image.new("RGB", (tw * 2, (th + 28) * 2), (16, 16, 16))
        gd = ImageDraw.Draw(g)
        for i, (lbl, im) in enumerate([
            ("RAW FS_12_159_2", raw),
            (f"Pass 1 hybrid nb (DGL px {p1_px:,} -> {p2_px:,})", p1_img),
            (f"Pass 2 refined nb ({len(p2_slots)} slots re-run)", p2_nb),
            ("Online 97bec79166 M4_stele", m4),
        ]):
            px, py = (i % 2) * tw, (i // 2) * (th + 28)
            gd.text((px + 8, py + 6), lbl, fill=(255, 230, 120))
            g.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (px, py + 28))
        g.save(out_dir / "pass1_vs_pass2_full.jpg", quality=92)

    (out_dir / "pass1_vs_pass2_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nPASS2_ALL_DONE:", json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
