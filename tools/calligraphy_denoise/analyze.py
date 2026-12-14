"""Measure real calligraphy dirt distribution and benchmark classical cleaning.

Run on the 3090 host, reading the existing DiT assets in place. No dataset is
modified. Quantitative accuracy uses controlled corruptions of audited clean
images; raw-scan/restoration pairs are diagnostic references, not ground truth.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import multiprocessing as mp
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from defects import (
    binary_metrics,
    classical_methods,
    corrupt,
    detect_features,
    percentile_summary,
    read_gray,
    summarize_features,
)
from PIL import Image, ImageDraw

KINDS = ("speck", "fiber", "blot", "border", "fade", "mixed")
METHODS = ("none", "median3", "nlm", "otsu", "cc24", "open3", "bg_otsu", "safe_cc", "safe_hybrid")


def load_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def feature_task(task):
    index, row, path = task
    features, _, _ = detect_features(read_gray(path))
    features.update({
        "row_index": index, "img_id": row["img_id"], "writer": row.get("calligrapher", row.get("writer", "")),
        "script": row["script"], "source": row["source"], "slot_name": row["slot_name"],
        "image_path": path,
    })
    return features


def analyze_dataset(rows, path_field, workers):
    tasks = [(index, row, row[path_field]) for index, row in enumerate(rows)]
    started = time.time()
    with mp.Pool(workers) as pool:
        features = list(pool.imap(feature_task, tasks, chunksize=64))
    print(f"features {path_field}: {len(features)} in {time.time() - started:.1f}s", flush=True)
    return features


def grouped_summary(features, key):
    groups = defaultdict(list)
    for row in features:
        groups[row[key]].append(row)
    return {name: summarize_features(rows) for name, rows in sorted(groups.items())}


def raw_sample_task(task):
    index, row = task
    path = row["raw_scan_path"]
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"Cannot read {path}")
    native_height, native_width = image.shape[:2]
    color = image.ndim == 3
    red_fraction = 0.0
    if color and image.shape[2] >= 3:
        blue, green, red = (image[:, :, channel].astype(np.int16) for channel in range(3))
        red_fraction = float(((red - green > 55) & (red - blue > 55) & (red > 130) & (green < 150)).mean())
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY) if color else image
    resized = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    raw_border_median = float(np.median(np.concatenate((gray[:8].ravel(), gray[-8:].ravel(), gray[:, :8].ravel(), gray[:, -8:].ravel()))))
    try:
        features, _, _ = detect_features(resized)
        features["valid"] = 1
    except ValueError as error:
        features = {"valid": 0, "failure": str(error)}
    features.update({
        "row_index": index, "img_id": row["img_id"], "writer": row.get("calligrapher", row.get("original_author", "")),
        "script": row["script"], "source": row.get("source", row.get("source_dataset", "")), "slot_name": row["slot_name"],
        "native_width": native_width, "native_height": native_height, "color": int(color),
        "red_seal_fraction": red_fraction, "red_seal_present": int(red_fraction >= 0.0005),
        "raw_border_median": raw_border_median, "paper_median": float(np.median(gray)),
        "raw_contrast_p90_p10": float(np.percentile(gray, 90) - np.percentile(gray, 10)),
        "raw_dark_fraction": float((gray < 180).mean()),
        "image_path": path,
    })
    return features


def synthetic_task(task):
    index, path, kind = task
    clean = read_gray(path)
    if clean.shape != (256, 256):
        clean = cv2.resize(clean, (256, 256), interpolation=cv2.INTER_AREA)
    rng = np.random.default_rng(90_000 + index * 17 + KINDS.index(kind))
    dirty, foreign, ink_loss = corrupt(clean, rng, kind)
    records = []
    for method, prediction in classical_methods(dirty).items():
        record = {"row_index": index, "img_id": Path(path).stem, "kind": kind, "method": method}
        record.update(binary_metrics(prediction, clean, foreign, ink_loss))
        records.append(record)
    return records


def real_pair_task(task):
    index, raw_path, reference_path, denoised_path = task
    raw = read_gray(raw_path)
    reference = read_gray(reference_path)
    predictions = classical_methods(raw)
    denoised = Path(denoised_path)
    if denoised.exists():
        predictions["dit_denoised_v1"] = read_gray(denoised)
    records = []
    for method, prediction in predictions.items():
        record = {"row_index": index, "img_id": Path(raw_path).stem, "method": method}
        record.update(binary_metrics(prediction, reference))
        records.append(record)
    return records


def clean_safety_task(task):
    index, path = task
    image = read_gray(path)
    records = []
    for method, prediction in classical_methods(image).items():
        record = {"row_index": index, "img_id": Path(path).stem, "kind": "clean7_identity", "method": method}
        record.update(binary_metrics(prediction, image))
        records.append(record)
    return records


def write_metrics(path, records):
    fields = ["kind", "method", "n", "metric", "mean", "p10", "p50", "p90"]
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            for metric, values in record["metrics"].items():
                writer.writerow({
                    "kind": record["kind"], "method": record["method"], "n": record["n"],
                    "metric": metric, **values,
                })


def aggregate_metrics(records, include_kind=True):
    groups = defaultdict(list)
    for record in records:
        key = (record["kind"], record["method"]) if include_kind else ("real_reference", record["method"])
        groups[key].append(record)
    result = []
    for (kind, method), rows in sorted(groups.items()):
        names = ["iou", "precision", "recall", "ink_damage", "false_ink_ratio", "mae", "clutter_removed", "ink_loss_repair",
                 "skeleton_recall", "skeleton_precision", "skeleton_f1"]
        selected = [{name: row[name] for name in names if name in row} for row in rows]
        result.append({"kind": kind, "method": method, **percentile_summary(selected)})
    return result


def save_contact_sheet(path, rows, columns, tile=144):
    labels, images = rows
    width = columns * tile
    height = len(images) * (tile + 22)
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    for column, label in enumerate(labels):
        draw.text((column * tile + 4, 4), label, fill="black")
    for row_index, row in enumerate(images):
        for column, image in enumerate(row):
            resized = Image.fromarray(image).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
            sheet.paste(resized, (column * tile, 22 + row_index * (tile + 22)))
    sheet.save(path, quality=88)


def make_boards(out, raw_features, raw_rows, synthetic_records, clean_paths, denoised_by_id):
    dirty_ids = {row["img_id"] for row in sorted(raw_features, key=lambda row: -row["dirt_score"])[:12]}
    real_images = []
    for row in raw_rows:
        if row["img_id"] not in dirty_ids:
            continue
        image = read_gray(row["image_path"])
        methods = classical_methods(image)
        reference_path = Path("/root/Workspace/DiT/data_audit/deep_clean_v2/restored_v2_candidates") / f"{row['img_id']}.png"
        reference = read_gray(reference_path) if reference_path.exists() else np.full_like(image, 255)
        denoised_path = Path(denoised_by_id[row["img_id"]])
        denoised = read_gray(denoised_path)
        real_images.append([image, methods["safe_cc"], methods["safe_hybrid"], methods["cc24"], methods["bg_otsu"], denoised, reference])
    save_contact_sheet(out / "real_dirty_methods.jpg", (["raw", "safe_cc", "safe_hybrid", "cc24", "bg_otsu", "dit_v1", "restore_v2"], real_images), 7)

    mixed = [record for record in synthetic_records if record["kind"] == "mixed"]
    by_image = defaultdict(dict)
    for record in mixed:
        by_image[record["row_index"]][record["method"]] = record
    chosen = sorted(by_image, key=lambda index: by_image[index]["safe_cc"]["iou"])[:4]
    chosen += sorted(by_image, key=lambda index: -by_image[index]["safe_cc"]["iou"])[:4]
    synthetic_images = []
    for index in chosen:
        clean = read_gray(clean_paths[index])
        dirty, _, _ = corrupt(clean, np.random.default_rng(90_000 + index * 17 + KINDS.index("mixed")), "mixed")
        methods = classical_methods(dirty)
        synthetic_images.append([clean, dirty, methods["safe_cc"], methods["safe_hybrid"], methods["median3"], methods["bg_otsu"], methods["otsu"]])
    save_contact_sheet(out / "synthetic_methods.jpg", (["GT", "dirty", "safe_cc", "safe_hybrid", "median3", "bg_otsu", "otsu"], synthetic_images), 7)


def write_distribution_svg(path, raw_summary, raw_by_script):
    categories = [("speck", "isolated specks"), ("fiber", "fibers/lines"), ("blot", "compact blots"), ("border", "border clutter")]
    width, height = 980, 430
    left, top, plot_width = 170, 70, 740
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="20" y="30" font-family="sans-serif" font-size="20">Residual foreign-object rate in current binary training data</text>',
             '<text x="20" y="52" font-family="sans-serif" font-size="12">Percent of images with at least one conservative candidate; candidates are not manual dirt labels.</text>']
    max_value = max(100, max(raw_summary[f"pct_with_{name}"] for name, _ in categories))
    for index, (name, label) in enumerate(categories):
        value = raw_summary[f"pct_with_{name}"]
        bar_width = plot_width * value / max_value
        y = top + index * 52
        parts.append(f'<text x="20" y="{y + 20}" font-family="sans-serif" font-size="14">{label}: {value:.2f}%</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{bar_width:.1f}" height="28" fill="#8a5a2b"/>')
    parts.append(f'<text x="20" y="{top + 4 * 52 + 12}" font-family="sans-serif" font-size="14">By script (speck / fiber / blot / border, %)</text>')
    for index, (script, summary) in enumerate(raw_by_script.items()):
        values = " / ".join(f"{summary[f'pct_with_{name}']:.1f}" for name, _ in categories)
        parts.append(f'<text x="{left}" y="{top + 4 * 52 + 36 + index * 24}" font-family="sans-serif" font-size="13">{script}: {values}</text>')
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/root/Workspace/DiT"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--raw-sample", type=int, default=4096)
    parser.add_argument("--synthetic-images", type=int, default=288)
    parser.add_argument("--real-pairs", type=int, default=384)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    master = load_rows(args.data_root / "data_audit/manifests/master.csv")
    raw_csv = args.data_root / "runs/pred_bias_1212/raw_binary_v2/train_corrected.csv"
    clean_csv = args.data_root / "assets/clean7/train.csv"
    raw_rows = load_rows(raw_csv)
    clean_rows = load_rows(clean_csv)
    denoised_rows = load_rows(args.data_root / "runs/pred_bias_1212/denoised_v1/train.csv") + load_rows(args.data_root / "runs/pred_bias_1212/denoised_v1/excluded.csv")
    denoised_by_id = {row["img_id"]: row["image_path"] for row in denoised_rows}
    clean_v2 = load_rows(args.data_root / "data_audit/manifests_v2/clean.csv")
    print(f"rows: raw={len(raw_rows)} clean7={len(clean_rows)} clean_v2={len(clean_v2)}", flush=True)

    raw_features = analyze_dataset(raw_rows, "image_path", args.workers)
    clean_features = analyze_dataset(clean_rows, "image_path", args.workers)
    for name, features in (("raw_binary_features", raw_features), ("clean7_features", clean_features)):
        with gzip.open(args.out / f"{name}.csv.gz", "wt", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(features[0]))
            writer.writeheader()
            writer.writerows(features)

    rng = random.Random(90)
    raw_indices = sorted(rng.sample(range(len(master)), min(args.raw_sample, len(master))))
    with mp.Pool(args.workers) as pool:
        original_features = list(pool.imap(raw_sample_task, [(index, master[index]) for index in raw_indices], chunksize=8))
    numeric_keys = {key for row in original_features for key, value in row.items() if isinstance(value, (int, float, np.number))}
    for row in original_features:
        for key in numeric_keys:
            row.setdefault(key, 0)
    print(f"original raw sample: {len(original_features)}, valid={sum(row['valid'] for row in original_features)}", flush=True)

    clean_paths = [row["image_path"] for row in clean_v2]
    synthetic_tasks = [(index, path, kind) for index, path in enumerate(clean_paths[:args.synthetic_images]) for kind in KINDS]
    with mp.Pool(args.workers) as pool:
        synthetic_records = [record for group in pool.imap(synthetic_task, synthetic_tasks, chunksize=4) for record in group]
    print(f"synthetic method evaluations: {len(synthetic_records)}", flush=True)

    restored_root = args.data_root / "data_audit/deep_clean_v2/restored_v2_candidates"
    paired_rows = [(index, row) for index, row in enumerate(raw_rows) if (restored_root / f"{row['img_id']}.png").exists()]
    paired_rows = rng.sample(paired_rows, min(args.real_pairs, len(paired_rows)))
    real_tasks = [(index, row["image_path"], str(restored_root / f"{row['img_id']}.png"), denoised_by_id[row["img_id"]])
                  for index, row in paired_rows]
    with mp.Pool(args.workers) as pool:
        real_records = [record for group in pool.imap(real_pair_task, real_tasks, chunksize=4) for record in group]
    print(f"real reference evaluations: {len(real_records)}", flush=True)

    safety_rows = rng.sample(clean_rows, min(512, len(clean_rows)))
    safety_tasks = [(index, row["image_path"]) for index, row in enumerate(safety_rows)]
    with mp.Pool(args.workers) as pool:
        safety_records = [record for group in pool.imap(clean_safety_task, safety_tasks, chunksize=4) for record in group]
    safety_summary = aggregate_metrics(safety_records)
    write_metrics(args.out / "clean7_safety_metrics.csv", safety_summary)
    print(f"clean7 identity evaluations: {len(safety_records)}", flush=True)

    raw_summary = summarize_features(raw_features)
    clean_summary = summarize_features(clean_features)
    original_summary = summarize_features(original_features)
    synthetic_summary = aggregate_metrics(synthetic_records)
    real_summary = aggregate_metrics(real_records, include_kind=False)
    write_metrics(args.out / "synthetic_metrics.csv", synthetic_summary)
    write_metrics(args.out / "real_reference_metrics.csv", real_summary)
    make_boards(args.out, raw_features, raw_rows, synthetic_records, clean_paths, denoised_by_id)
    write_distribution_svg(args.out / "distribution.svg", raw_summary, grouped_summary(raw_features, "script"))

    selected = {}
    for feature in raw_features:
        selected[feature["img_id"]] = feature
    audit_ids = set()
    for key in ("dirt_score", "speck_pixels", "fiber_pixels", "blot_pixels", "border_pixels"):
        audit_ids.update(row["img_id"] for row in sorted(raw_features, key=lambda row: -row[key])[:24])
    for slot in sorted({row["slot_name"] for row in raw_features}):
        candidates = [row for row in raw_features if row["slot_name"] == slot]
        audit_ids.update(row["img_id"] for row in rng.sample(candidates, min(4, len(candidates))))
    audit_rows = [selected[img_id] for img_id in sorted(audit_ids)]
    with (args.out / "real_audit_sample.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audit_rows[0]))
        writer.writeheader()
        writer.writerows(audit_rows)

    summary = {
        "dataset": {
            "raw_binary": raw_summary, "clean7": clean_summary, "original_raw_sample": original_summary,
            "raw_by_script": grouped_summary(raw_features, "script"),
            "raw_by_source": grouped_summary(raw_features, "source"),
            "clean7_by_script": grouped_summary(clean_features, "script"),
        },
        "synthetic_benchmark": synthetic_summary,
        "real_reference_benchmark": real_summary,
        "clean7_identity_safety": safety_summary,
        "protocol": {
            "seed": 90, "raw_sample": len(original_features), "synthetic_images": args.synthetic_images,
            "synthetic_kinds": KINDS, "methods": METHODS, "real_pairs": len(paired_rows),
            "real_reference_methods": METHODS + ("dit_denoised_v1",),
            "real_reference": "restoration_v2 candidate; diagnostic only, not ground truth",
            "clean7_identity_images": len(safety_rows), "audit_rows": len(audit_rows),
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ok", "out": str(args.out), "raw_foreign_pct": raw_summary["pct_with_foreign"],
                      "raw_inverted_pct": raw_summary["pct_inverted"], "synthetic_evaluations": len(synthetic_records),
                      "real_evaluations": len(real_records)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
