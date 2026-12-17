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
    args = parser.parse_args()

    from external_understanding import run_external_ar  # noqa: E402
    from utils import UniHIRInferencer, invert_image, load_model  # noqa: E402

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
                    res = inf(internal_img, num_timesteps=args.num_timesteps, reflection_count=2)
                    repaired = invert_image(res["final_image"]).resize(src_img.size, Image.Resampling.LANCZOS)
                    accepted = len(res.get("text_merge", ""))
                except Exception as exc:
                    print(f"[track-c] C0 {sid} native failure ({type(exc).__name__}: {exc}), falling back to src_img", flush=True)
                    repaired = src_img.copy()
                    accepted = -1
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
        summary = {
            "arm": arm,
            "ar_mode": args.ar_mode,
            "steles": len(rows),
            "wall_seconds": wall,
            "mean_dmg_psnr": round(sum(r["dmg_psnr"] for r in rows) / max(1, len(rows)), 2),
            "mean_outside_mae": round(sum(r["outside_mae"] for r in rows) / max(1, len(rows)), 3),
            "mean_stroke_pres_mae": round(sum(r["stroke_pres_mae"] for r in rows) / max(1, len(rows)), 3),
            "total_accepted_slots": sum(r["accepted_slots"] for r in rows),
        }
        summaries.append(summary)
        print(f"[track-c] SUMMARY {arm}: {json.dumps(summary, ensure_ascii=False)}", flush=True)

    (out_dir / "track_c_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
