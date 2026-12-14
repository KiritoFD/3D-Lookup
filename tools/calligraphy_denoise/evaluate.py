"""Evaluate a RestoreNet checkpoint on real references and clean7 identity."""
import argparse
import csv
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from defects import binary_metrics, percentile_summary, read_gray, safe_cc
from train import build_fields, load_restore_model, restore_image


def load_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(records):
    groups = defaultdict(list)
    for record in records:
        groups[record["method"]].append(record)
    result = {}
    for method, rows in sorted(groups.items()):
        metrics = [{name: value for name, value in row.items()
                    if name not in ("method", "img_id", "kind") and isinstance(value, (int, float, np.number))}
                   for row in rows]
        result[method] = percentile_summary(metrics)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/root/Workspace/DiT"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real-pairs", type=int, default=384)
    parser.add_argument("--clean-images", type=int, default=512)
    parser.add_argument("--features", type=Path, help="Optional raw_binary_features.csv.gz for gate diagnostics")
    args = parser.parse_args()
    model, _ = load_restore_model(args.checkpoint, "cuda")
    raw_rows = load_rows(args.data_root / "runs/pred_bias_1212/raw_binary_v2/train_corrected.csv")
    restored_root = args.data_root / "data_audit/deep_clean_v2/restored_v2_candidates"
    paired = [row for row in raw_rows if (restored_root / f"{row['img_id']}.png").exists()]
    rng = random.Random(90)
    paired = rng.sample(paired, min(args.real_pairs, len(paired)))
    real_records = []
    for row in paired:
        raw = read_gray(row["image_path"])
        reference = read_gray(restored_root / f"{row['img_id']}.png")
        predictions = {"none": raw, "safe_cc": safe_cc(raw)}
        for threshold in (0.5, 0.7, 0.9):
            predictions[f"model_{threshold}"] = restore_image(model, raw, "cuda", threshold)
        for method, prediction in predictions.items():
            record = {"kind": "real_reference", "img_id": row["img_id"], "method": method}
            record.update(binary_metrics(prediction, reference))
            record["changed_pixel_ratio"] = float((np.abs(prediction.astype(np.int16) - raw.astype(np.int16)) > 2).mean())
            real_records.append(record)
    clean_rows = load_rows(args.data_root / "assets/clean7/train.csv")
    clean_rows = rng.sample(clean_rows, min(args.clean_images, len(clean_rows)))
    clean_records = []
    for row in clean_rows:
        image = read_gray(row["image_path"])
        predictions = {"none": image, "safe_cc": safe_cc(image)}
        for threshold in (0.5, 0.7, 0.9):
            predictions[f"model_{threshold}"] = restore_image(model, image, "cuda", threshold)
        for method, prediction in predictions.items():
            record = {"kind": "clean7_identity", "img_id": row["img_id"], "method": method}
            record.update(binary_metrics(prediction, image))
            record["changed_pixel_ratio"] = float((np.abs(prediction.astype(np.int16) - image.astype(np.int16)) > 2).mean())
            clean_records.append(record)
    gate_diagnostics = None
    if args.features:
        with gzip.open(args.features, "rt", encoding="utf-8", newline="") as stream:
            feature_rows = list(csv.DictReader(stream))
        feature_rows = sorted(feature_rows, key=lambda row: -float(row["dirt_score"]))[:72]
        gate_rows = []
        for row in feature_rows:
            image = read_gray(row["image_path"])
            fields = torch.from_numpy(build_fields(image))[None].cuda().to(memory_format=torch.channels_last)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                defect, _ = model(fields)
            probability = defect.float().sigmoid()[0, 0].cpu().numpy()
            gate_rows.append({
                "max_probability": float(probability.max()), "q99_probability": float(np.quantile(probability, 0.99)),
                "active_fraction_0.7": float((probability >= 0.7).mean()),
            })
        values = np.asarray([[row[name] for name in ("max_probability", "q99_probability", "active_fraction_0.7")] for row in gate_rows])
        gate_diagnostics = {
            "n": len(gate_rows), "max_probability_p50": float(np.median(values[:, 0])),
            "max_probability_p90": float(np.percentile(values[:, 0], 90)),
            "q99_probability_p50": float(np.median(values[:, 1])),
            "active_fraction_mean": float(values[:, 2].mean()), "active_fraction_max": float(values[:, 2].max()),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    result = {
        "real_reference": summarize(real_records), "clean7_identity": summarize(clean_records),
        "gate_diagnostics": gate_diagnostics,
        "protocol": {"real_pairs": len(paired), "clean_images": len(clean_rows), "seed": 90,
                     "reference": "restoration_v2 candidate; diagnostic only, not ground truth"},
    }
    (args.output / "checkpoint_evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ok", "real_pairs": len(paired), "clean_images": len(clean_rows), "output": str(args.output)}))


if __name__ == "__main__":
    main()
