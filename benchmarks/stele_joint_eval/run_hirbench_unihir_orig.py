"""Run native/original UniHIR end-to-end on the exact same HIRBench-DGL/real 100 pages via GPU2 (:6006).

Uses the already-resident `unihir_service.py` on GPU 2 (zero reload, keeps online Demo :5000 live):
  1) POST /api/analysis  -> official DGL + HSR iterative self-refinement (text_step1, text_step2, text_merge)
  2) Parse `<|box_start|>x1,y1,x2,y2,char<|box_end|>` -> evaluate F1/P/R/PredAcc vs HIRBench gt_boxes.json
  3) POST /api/pipeline_ar -> official full-page Appearance Restoration from UniHIR's OWN predicted text_merge
     (saves `condition.png`, `M0_full_ar.png`, `M4_stele.png`, `eval_unihir.json`, `timings.json`)

Strictly resumable via `<page>/unihir_orig_done.json`.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.stage3_final_fulltext_vlm import to_trad

BOX_RE = re.compile(r"<\|box_start\|>\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([^<]+?)\s*<\|box_end\|>")


def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _b64_to_img(b64: str, mode: str = "RGB") -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64.split(",", 1)[-1]))).convert(mode)


def _post_json(url: str, payload: dict, timeout: int = 900) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_boxes_px(text: str, W: int, H: int) -> list[dict]:
    out = []
    for i, m in enumerate(BOX_RE.finditer(text or ""), 1):
        nx1, ny1, nx2, ny2 = (int(m.group(k)) for k in range(1, 5))
        ch = m.group(5).strip()
        if not ch:
            continue
        x1 = max(0, min(W - 1, int(round(nx1 * W / 1000.0))))
        y1 = max(0, min(H - 1, int(round(ny1 * H / 1000.0))))
        x2 = max(x1 + 1, min(W, int(round(nx2 * W / 1000.0))))
        y2 = max(y1 + 1, min(H, int(round(ny2 * H / 1000.0))))
        out.append({
            "cell_id": f"U{i:03d}",
            "norm": [nx1, ny1, nx2, ny2],
            "bbox_px": [x1, y1, x2, y2],
            "char": ch,
        })
    return out


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(0.0, br - tl).prod(axis=-1)
    aa = np.maximum(1.0, a[:, 2:] - a[:, :2]).prod(axis=-1)
    ab = np.maximum(1.0, b[:, 2:] - b[:, :2]).prod(axis=-1)
    return inter / np.maximum(1.0, aa[:, None] + ab[None, :] - inter)


def eval_preds(preds: list[dict], gt_boxes: list[dict]) -> dict:
    if not gt_boxes:
        return {"n_gt": 0, "n_pred": len(preds), "precision": None, "recall": None, "f1": None, "pred_acc_matched": None, "pred_acc_exact": None}
    if not preds:
        return {"n_gt": len(gt_boxes), "n_pred": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "pred_acc_matched": None, "pred_acc_exact": None}
    pb = np.asarray([p["bbox_px"] for p in preds], dtype=float)
    gb = np.asarray([g["bbox_px"] for g in gt_boxes], dtype=float)
    iou = _iou_matrix(pb, gb)
    cost = np.where(iou >= 0.5, 1.0 - iou, 10.0)
    ii, jj = linear_sum_assignment(cost)
    matched = [(int(i), int(j)) for i, j in zip(ii, jj) if iou[i, j] >= 0.5]
    tp = len(matched)
    p = tp / len(preds)
    r = tp / len(gt_boxes)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    exact = sum(1 for i, j in matched if preds[i]["char"] == gt_boxes[j]["char"])
    trad = sum(1 for i, j in matched if (to_trad(preds[i]["char"]) or preds[i]["char"]) == (to_trad(gt_boxes[j]["char"]) or gt_boxes[j]["char"]))
    return {
        "n_gt": len(gt_boxes),
        "n_pred": len(preds),
        "tp_iou05": tp,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "correct_trad": trad,
        "correct_exact": exact,
        "pred_acc_matched": round(trad / tp, 4) if tp > 0 else None,
        "pred_acc_exact": round(exact / tp, 4) if tp > 0 else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("/root/bagel_exp/hirbench_pass1_runs/dgl_real_100"))
    ap.add_argument("--endpoint", default="http://127.0.0.1:6006")
    ap.add_argument("--dgl-steps", type=int, default=30)
    ap.add_argument("--ar-steps", type=int, default=30)
    ap.add_argument("--reflections", type=int, default=6)
    ap.add_argument("--max-size", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-page", default="")
    args = ap.parse_args()

    out_root = args.out_root
    pages_root = out_root / "pages"
    manifest = json.loads((out_root / "manifest_100.json").read_text(encoding="utf-8"))
    pages = manifest["pages"]
    if args.only_page:
        pages = [r for r in pages if r["page_id"] == args.only_page]
    todo = [r for r in pages if not (pages_root / r["page_id"] / "unihir_orig_done.json").exists()]
    if args.limit > 0:
        todo = todo[:args.limit]
    done_prev = len(pages) - len(todo)
    print(f"[UniHIR-orig] total={len(pages)} done_prev={done_prev} todo={len(todo)} refl={args.reflections} dgl_steps={args.dgl_steps} ar_steps={args.ar_steps}", flush=True)
    if not todo:
        return

    summary_p = out_root / "unihir_orig_summary.jsonl"
    progress_p = out_root / "unihir_orig_progress.json"
    err_p = out_root / "unihir_orig_errors.jsonl"
    t_all = time.perf_counter()
    f1s, paccs, pexacts, walls = [], [], [], []
    n_run = 0
    errors = 0

    for idx, rec in enumerate(todo):
        pid = rec["page_id"]
        pdir = pages_root / pid
        udir = pdir / "unihir_orig"
        udir.mkdir(parents=True, exist_ok=True)
        norm_p = pdir / "stage1_boxes/input_norm.jpg"
        gt_p = pdir / "stage1_boxes/gt_boxes.json"
        if not norm_p.exists() or not gt_p.exists():
            print(f"[SKIP] {pid}: missing stage1_boxes", flush=True)
            continue
        t0 = time.perf_counter()
        try:
            raw_rgb = Image.open(norm_p).convert("RGB")
            W, H = raw_rgb.size
            b64 = _img_to_b64(raw_rgb)
            gt_obj = json.loads(gt_p.read_text(encoding="utf-8"))
            gt_boxes = gt_obj.get("gt_boxes") or []

            # 1) Official DGL + HSR analysis
            ares = _post_json(
                f"{args.endpoint.rstrip('/')}/api/analysis",
                {"image_b64": b64, "num_timesteps": args.dgl_steps, "reflection_count": args.reflections},
                timeout=900,
            )
            t_step1 = ares.get("text_step1") or ""
            t_step2 = ares.get("text_step2") or ""
            t_merge = ares.get("text_merge") or ""
            (udir / "text_step1.txt").write_text(t_step1, encoding="utf-8")
            (udir / "text_step2.txt").write_text(t_step2, encoding="utf-8")
            (udir / "text_merge.txt").write_text(t_merge, encoding="utf-8")
            ana_s = float(ares.get("wall_s") or 0.0)

            preds = parse_boxes_px(t_merge, W, H)
            (udir / "pred_boxes.json").write_text(json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8")
            ev = eval_preds(preds, gt_boxes)
            (udir / "eval_unihir.json").write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")

            # 2) Official full-page AR conditioned on UniHIR's OWN text_merge
            slots = [
                {
                    "cell_id": p["cell_id"],
                    "bbox": p["bbox_px"],
                    "glyph_bbox": p["bbox_px"],
                    "recovered_character": p["char"],
                    "damage_type": "partial",
                    "disposition": "submit",
                    "evidence_type": "unihir_orig",
                }
                for p in preds
                if len(p["char"]) == 1
            ]
            dgl_mask_p = pdir / "stage2_dgl/dgl_mask.png"
            mask_b64 = _img_to_b64(Image.open(dgl_mask_p).convert("L")) if dgl_mask_p.exists() else None
            ar_res = _post_json(
                f"{args.endpoint.rstrip('/')}/api/pipeline_ar",
                {
                    "image_b64": b64,
                    "slots": slots,
                    "dgl_mask_b64": mask_b64,
                    "steps": args.ar_steps,
                    "seed": args.seed,
                    "max_size": args.max_size,
                },
                timeout=600,
            )
            _b64_to_img(ar_res["condition_b64"], "RGB").save(udir / "condition.png")
            _b64_to_img(ar_res["M0_b64"], "RGB").save(udir / "M0_full_ar.png")
            _b64_to_img(ar_res["M4_stele_b64"], "RGB").save(udir / "M4_stele.png")
            ar_s = float(ar_res.get("wall_s") or 0.0)

            tot_s = round(time.perf_counter() - t0, 2)
            row = {
                "page_id": pid,
                "damage_bin": rec.get("damage_bin"),
                "n_gt": ev["n_gt"],
                "n_pred": ev["n_pred"],
                "f1": ev["f1"],
                "precision": ev["precision"],
                "recall": ev["recall"],
                "pred_acc_trad": ev["pred_acc_matched"],
                "pred_acc_exact": ev["pred_acc_exact"],
                "analysis_s": ana_s,
                "ar_s": ar_s,
                "total_s": tot_s,
            }
            (udir / "timings.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
            (pdir / "unihir_orig_done.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
            with summary_p.open("a", encoding="utf-8") as sf:
                sf.write(json.dumps(row, ensure_ascii=False) + "\n")

            n_run += 1
            if ev["f1"] is not None:
                f1s.append(ev["f1"])
            if ev["pred_acc_matched"] is not None:
                paccs.append(ev["pred_acc_matched"])
            if ev["pred_acc_exact"] is not None:
                pexacts.append(ev["pred_acc_exact"])
            walls.append(tot_s)
            elapsed = time.perf_counter() - t_all
            rate = elapsed / n_run
            eta_min = (len(todo) - (idx + 1)) * rate / 60.0
            prog = {
                "done_total": done_prev + n_run,
                "target_total": len(pages),
                "done_this_run": n_run,
                "errors": errors,
                "mean_wall_s": round(float(np.mean(walls)), 2),
                "eta_min": round(eta_min, 1),
                "mean_f1": round(float(np.mean(f1s)), 4) if f1s else None,
                "mean_pred_acc_trad": round(float(np.mean(paccs)), 4) if paccs else None,
                "mean_pred_acc_exact": round(float(np.mean(pexacts)), 4) if pexacts else None,
                "last_page": pid,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            progress_p.write_text(json.dumps(prog, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"[U {done_prev + n_run}/{len(pages)}] {pid} pred={ev['n_pred']}/{ev['n_gt']} "
                f"F1={ev['f1']} PredAcc(trad/exact)={ev['pred_acc_matched']}/{ev['pred_acc_exact']} "
                f"ana={ana_s}s ar={ar_s}s tot={tot_s}s ETA={eta_min:.1f}m",
                flush=True,
            )
        except Exception as e:
            errors += 1
            print(f"[U ERR] {pid}: {e!r}", flush=True)
            with err_p.open("a", encoding="utf-8") as ef:
                ef.write(json.dumps({"page_id": pid, "error": repr(e), "ts": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")

    print(f"ALL_UNIHIR_ORIG_DONE: run={n_run} errors={errors} elapsed={(time.perf_counter()-t_all)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
