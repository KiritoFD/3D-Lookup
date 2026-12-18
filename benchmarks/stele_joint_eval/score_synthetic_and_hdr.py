"""Post-hoc quantitative scorer for P3 holdout (synthetic S0-S5 + HDR28K).

NEVER called by the Agent. Strictly reads private_gt / HDR28K ground truth
after rollouts and UniHIR generations have already completed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.chinese_variants import is_same_char_cs  # noqa: E402
from benchmarks.stele_joint_eval.full_mask_protect import compute_image_metrics  # noqa: E402


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union


def score_ledger_vs_gt(ledger_path: Path, gt_path: Path) -> dict:
    led = json.loads(ledger_path.read_text(encoding="utf-8"))
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_slots = gt.get("slots") or []
    pred_slots = [s for s in (led.get("slots") or []) if s.get("disposition") == "submit"]

    gt_damaged = [s for s in gt_slots if s.get("damage_type") not in (None, "intact", "none", "clean")]
    gt_intact = [s for s in gt_slots if s.get("damage_type") in (None, "intact", "none", "clean")]

    tp = fp = ch_ok = ch_tot = 0
    matched_gt = set()
    for ps in pred_slots:
        pb = ps.get("cell_bbox") or ps.get("bbox")
        best_i, best_v = -1, 0.0
        for i, gs in enumerate(gt_slots):
            v = _iou(pb, gs["bbox"])
            if v > best_v:
                best_i, best_v = i, v
        if best_i >= 0 and best_v >= 0.3:
            gs = gt_slots[best_i]
            is_dmg = gs.get("damage_type") not in (None, "intact", "none", "clean")
            if is_dmg:
                tp += 1
                matched_gt.add(best_i)
            else:
                fp += 1
            ch_tot += 1
            if is_same_char_cs(ps.get("recovered_character"), gs.get("gt_char")):
                ch_ok += 1
        else:
            fp += 1

    fn = len([i for i, gs in enumerate(gt_slots) if gs.get("damage_type") not in (None, "intact", "none", "clean") and i not in matched_gt])
    prec = tp / max(1, tp + fp) if (tp + fp) else (1.0 if len(gt_damaged) == 0 else 0.0)
    rec = tp / len(gt_damaged) if gt_damaged else (1.0 if fp == 0 else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "gt_total": len(gt_slots),
        "gt_damaged": len(gt_damaged),
        "gt_intact": len(gt_intact),
        "submitted": len(pred_slots),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "damage_precision": round(prec, 4),
        "damage_recall": round(rec, 4),
        "damage_f1": round(f1, 4),
        "char_correct": ch_ok,
        "char_total": ch_tot,
        "char_accuracy": round(ch_ok / max(1, ch_tot), 4) if ch_tot else None,
        "correct_submit_coverage": round(
            sum(
                1 for ps in pred_slots
                for i, gs in enumerate(gt_slots)
                if _iou(ps.get("cell_bbox") or ps.get("bbox"), gs["bbox"]) >= 0.3
                and gs.get("damage_type") not in (None, "intact", "none", "clean")
                and is_same_char_cs(ps.get("recovered_character"), gs.get("gt_char"))
            ) / max(1, len(gt_damaged)),
            4,
        ) if gt_damaged else None,
    }


def score_mask_iou(pred_mask_path: Path, gt_mask_path: Path) -> dict:
    pm = Image.open(pred_mask_path).convert("L")
    gm = Image.open(gt_mask_path).convert("L")
    if pm.size != gm.size:
        pm = pm.resize(gm.size, Image.Resampling.NEAREST)
    p = np.asarray(pm, dtype=np.uint8) > 127
    g = np.asarray(gm, dtype=np.uint8) > 127
    inter = int((p & g).sum())
    union = int((p | g).sum())
    ps = int(p.sum())
    gs = int(g.sum())
    prec = inter / max(1, ps) if ps else (1.0 if gs == 0 else 0.0)
    rec = inter / max(1, gs) if gs else (1.0 if ps == 0 else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "pred_pixels": ps,
        "gt_pixels": gs,
        "inter_pixels": inter,
        "iou": round(inter / max(1, union), 4) if union else 1.0,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def build_u5_gt_ledger(gt_path: Path) -> dict:
    """Build GT upper-bound slots (U5) strictly for AR generation ceiling evaluation."""
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    slots = []
    for s in gt.get("slots") or []:
        if s.get("damage_type") in (None, "intact", "none", "clean"):
            continue
        slots.append({
            "cell_id": f"S{s['slot_id']:02d}",
            "bbox": s["bbox"],
            "cell_bbox": s["bbox"],
            "glyph_bbox": s["bbox"],
            "damage_type": s.get("damage_type", "partial"),
            "observed_character": s.get("gt_char"),
            "recovered_character": s.get("gt_char"),
            "disposition": "submit",
            "evidence_type": "u5_gt_upper_bound",
        })
    return {"slots": slots, "submit_count": len(slots)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="/root/Test/results/full_pipeline_16h")
    ap.add_argument("--steles-root", default="/root/eval_work/data/stele_joint_eval/steles_test_60")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = Path(args.root)
    st_root = Path(args.steles_root)
    out = {"synthetic_ledgers": [], "synthetic_u5_ledgers": {}, "hdr28k_dgl": [], "hdr28k_ar": []}

    # 1. Score Wave 2 synthetic rollouts against private_gt
    w2 = root / "agent_rollouts/wave2_holdout"
    for sid in ["S0_00", "S1_00", "S2_00", "S3_00", "S4_00", "S5_00"]:
        gt_p = st_root / "private_gt" / sid / "gt.json"
        if not gt_p.exists():
            continue
        u5 = build_u5_gt_ledger(gt_p)
        u5_dir = root / "holdout/u5_gt_ledgers"
        u5_dir.mkdir(parents=True, exist_ok=True)
        (u5_dir / f"{sid}_u5.json").write_text(json.dumps(u5, ensure_ascii=False, indent=2), encoding="utf-8")
        out["synthetic_u5_ledgers"][sid] = str(u5_dir / f"{sid}_u5.json")
        for strat in ["U2_dgl_full", "U4_nodgl_col"]:
            lp = w2 / f"{sid}_{strat}" / "ledger.json"
            if lp.exists():
                sc = score_ledger_vs_gt(lp, gt_p)
                sc.update({"stele_id": sid, "strategy": strat})
                out["synthetic_ledgers"].append(sc)
        dgl_m = root / f"holdout/dgl_{sid}/dgl_mask.png"
        gt_dm = st_root / "private_gt" / sid / "damage_mask.png"
        if dgl_m.exists() and gt_dm.exists():
            sc_m = score_mask_iou(dgl_m, gt_dm)
            sc_m["stele_id"] = sid
            out.setdefault("synthetic_dgl_iou", []).append(sc_m)

    # 2. Score HDR28K DGL masks if generated
    hdr_dir = root / "holdout/hdr28k_30"
    hdr_dgl_dir = root / "holdout/hdr28k_dgl"
    if hdr_dgl_dir.exists() and (hdr_dir / "manifest.json").exists():
        manifest = json.loads((hdr_dir / "manifest.json").read_text(encoding="utf-8"))
        for item in manifest:
            sid = item["id"]
            pm = hdr_dgl_dir / sid / "dgl_mask.png"
            gm = Path(item["dir"]) / "mask.png"
            if pm.exists() and gm.exists():
                sc = score_mask_iou(pm, gm)
                sc.update({"id": sid, "kind": item["kind"]})
                out["hdr28k_dgl"].append(sc)

    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[score] wrote {args.out}: synth_ledgers={len(out['synthetic_ledgers'])} hdr_dgl={len(out['hdr28k_dgl'])}")


if __name__ == "__main__":
    main()
