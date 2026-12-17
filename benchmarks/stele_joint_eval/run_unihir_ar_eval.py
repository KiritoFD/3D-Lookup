"""Track C (C0-C4): Evaluate UniHIR AR restoration driven by external 3D-Lookup ledgers vs native DGL+HSR and GT."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "UniHIR") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "UniHIR"))


def _compute_image_metrics(pred_img: Image.Image, clean_img: Image.Image, dmg_mask: np.ndarray, stroke_mask: np.ndarray) -> dict:
    p = np.asarray(pred_img.convert("RGB"), dtype=np.float32)
    c = np.asarray(clean_img.resize(pred_img.size, Image.Resampling.BICUBIC).convert("RGB"), dtype=np.float32)
    dm = dmg_mask > 127
    sm = stroke_mask > 127

    if dm.shape != p.shape[:2]:
        dm = np.asarray(Image.fromarray((dm * 255).astype(np.uint8)).resize(pred_img.size, Image.Resampling.NEAREST)) > 127
        sm = np.asarray(Image.fromarray((sm * 255).astype(np.uint8)).resize(pred_img.size, Image.Resampling.NEAREST)) > 127

    mse_dmg = float(np.mean((p[dm] - c[dm]) ** 2)) if dm.any() else 0.0
    psnr_dmg = 20.0 * np.log10(255.0 / max(1e-4, np.sqrt(mse_dmg))) if mse_dmg > 0 else 60.0
    outside_mae = float(np.mean(np.abs(p[~dm] - c[~dm]))) if (~dm).any() else 0.0
    intact_stroke_mae = float(np.mean(np.abs(p[sm & (~dm)] - c[sm & (~dm)]))) if (sm & (~dm)).any() else 0.0
    return {
        "dmg_psnr": round(psnr_dmg, 2),
        "outside_mae": round(outside_mae, 3),
        "stroke_pres_mae": round(intact_stroke_mae, 3),
    }


def _complete_slots_with_retrieval(slots: list[dict], retriever) -> list[dict]:
    """Fill erased slots from unique retrieval answers; hold ambiguous slots."""
    from benchmarks.stele_joint_eval.run_visual_eval import _build_query_from_ledger

    ordered = sorted(slots, key=lambda s: s.get("slot_id", 0))
    for position, slot in enumerate(ordered):
        observed = slot.get("observed_character")
        if slot.get("damage_type") == "intact" and isinstance(observed, str) and len(observed.strip()) == 1:
            continue
        recovered = slot.get("recovered_character")
        if isinstance(recovered, str) and len(recovered.strip()) == 1:
            continue
        observed = slot.get("observed_character")
        if slot.get("damage_type") != "erased" and isinstance(observed, str) and len(observed.strip()) == 1:
            continue
        query = _build_query_from_ledger(ordered, position)
        if not (1 <= query.count("□") <= 4):
            continue
        lo = max(0, position - 8)
        gap_index = ordered[lo:position]
        target_gap = sum(1 for s in gap_index if not s.get("observed_character"))
        ret = retriever.search_with_status(query, top_k=5, target_gap_index=target_gap)
        if ret.get("status") == "unique" and ret.get("unique_answer"):
            slot["recovered_character"] = ret["unique_answer"][:1]
            slot["evidence_type"] = "retrieval_unique"
            slot["source_ids"] = ret.get("source_ids", [])
    return ordered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--ledger-dir", required=True, help="Directory with <stele_id>_<arm>.json ledgers from Track A")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", default=str(REPO_ROOT / "UniHIR" / "UniHIR"))
    parser.add_argument("--arms", nargs="+", default=["C1", "C2", "C3", "C4"])
    parser.add_argument("--ar-mode", default="full", choices=["full", "local_phase_b"])
    parser.add_argument("--steles", nargs="*", default=["S0_00", "S1_00", "S2_00", "S3_00", "S4_00", "S5_00"])
    parser.add_argument("--residency", default="expert", choices=["expert", "legacy"])
    parser.add_argument("--num-timesteps", type=int, default=20)
    parser.add_argument("--chunks", default="")
    parser.add_argument("--complete-with-retrieval", action="store_true")
    args = parser.parse_args()

    from external_understanding import run_external_ar  # noqa: E402
    from utils import UniHIRInferencer, invert_image, load_model  # noqa: E402

    retriever = None
    if args.complete_with_retrieval:
        if not args.chunks:
            raise ValueError("--chunks is required with --complete-with-retrieval")
        from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever

        retriever = JointRetriever(Path(args.chunks))

    model, tok, vae, vt, vtg, vitt, ntid = load_model(args.model_path, residency=args.residency)
    inf = UniHIRInferencer(model, vae, tok, vt, vtg, vitt, ntid)

    data_dir = Path(args.data_dir)
    ledger_dir = Path(args.ledger_dir)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    arm_to_ledger = {"C1": "A2", "C2": "A4", "C3": "A5"}
    summaries = []

    for arm in args.arms:
        t0 = time.perf_counter()
        rows = []
        arm_img_dir = out_dir / arm
        arm_img_dir.mkdir(parents=True, exist_ok=True)

        for sid in args.steles:
            pub_dir = data_dir / "public" / sid
            gt_dir = data_dir / "private_gt" / sid
            gt = json.loads((gt_dir / "gt.json").read_text(encoding="utf-8"))
            src_img = Image.open(pub_dir / "ortho_2d.png").convert("RGB")
            internal_img = invert_image(src_img)
            clean_img = Image.open(gt_dir / "clean_2d.png").convert("RGB")
            dmg_mask = np.asarray(Image.open(gt_dir / "damage_mask.png").convert("L"))
            stroke_mask = np.asarray(Image.open(gt_dir / "stroke_mask.png").convert("L"))

            if arm == "C0":
                try:
                    prompt = "请对图中破损位置进行定位，并输出破损定位图。"
                    res = inf(
                        image=internal_img, text=prompt,
                        reflection_count=6, debug_hsr_images=False, think=False,
                        max_think_token_n=10000, do_sample=False,
                        cfg_text_scale=1.0, cfg_img_scale=1.0,
                        cfg_interval=[0.0, 1.0], timestep_shift=3.0,
                        num_timesteps=args.num_timesteps,
                        cfg_renorm_min=0.0, cfg_renorm_type="global",
                    )
                    repaired = invert_image(res["final_image"]).resize(src_img.size, Image.Resampling.LANCZOS)
                    accepted = int(bool(res.get("text_merge")))
                except Exception as exc:
                    print(f"[track-c] C0 {sid} native failure ({type(exc).__name__}: {exc})", flush=True)
                    repaired = src_img.copy()
                    accepted = 0
                    m = _compute_image_metrics(repaired, clean_img, dmg_mask, stroke_mask)
                    m.update({"stele_id": sid, "accepted_slots": accepted, "failed": 1})
                    rows.append(m)
                    repaired.save(arm_img_dir / f"{sid}_repaired.png")
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
            else:
                if arm == "C4":
                    slots = [
                        {
                            "bbox": s["bbox"],
                            "observed_character": s["gt_char"],
                            "recovered_character": s["gt_char"],
                            "damage_type": s["damage_type"],
                        }
                        for s in gt["slots"]
                    ]
                else:
                    l_arm = arm_to_ledger[arm]
                    l_path = ledger_dir / f"{sid}_{l_arm}.json"
                    slots = json.loads(l_path.read_text(encoding="utf-8"))["slots"]
                    if retriever is not None:
                        slots = _complete_slots_with_retrieval(slots, retriever)

                res = run_external_ar(
                    inf, internal_img, slots, mode=args.ar_mode,
                    num_timesteps=args.num_timesteps, seed=42,
                    output_dir=str(arm_img_dir / sid),
                )
                repaired = invert_image(res["repaired_image"]).resize(src_img.size, Image.Resampling.LANCZOS)
                accepted = res["accepted_count"]

            repaired.save(arm_img_dir / f"{sid}_repaired.png")
            m = _compute_image_metrics(repaired, clean_img, dmg_mask, stroke_mask)
            m.update({"stele_id": sid, "accepted_slots": accepted})
            rows.append(m)
            print(f"[track-c] {arm} {sid}: accepted={accepted} dmg_psnr={m['dmg_psnr']} out_mae={m['outside_mae']}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        wall = round(time.perf_counter() - t0, 2)
        ok_rows = [r for r in rows if not r.get("failed")]
        summary = {
            "arm": arm,
            "ar_mode": args.ar_mode,
            "steles": len(rows),
            "failed_steles": sum(int(r.get("failed", 0)) for r in rows),
            "wall_seconds": wall,
            "mean_dmg_psnr": round(sum(r["dmg_psnr"] for r in ok_rows) / len(ok_rows), 2) if ok_rows else None,
            "mean_outside_mae": round(sum(r["outside_mae"] for r in ok_rows) / len(ok_rows), 3) if ok_rows else None,
            "mean_stroke_pres_mae": round(sum(r["stroke_pres_mae"] for r in ok_rows) / len(ok_rows), 3) if ok_rows else None,
            "total_accepted_slots": sum(r["accepted_slots"] for r in ok_rows),
        }
        summaries.append(summary)
        print(f"[track-c] SUMMARY {arm}: {json.dumps(summary, ensure_ascii=False)}", flush=True)

    (out_dir / "track_c_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
