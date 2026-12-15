"""Build UniGlyph pilot JSONL from exact-aligned Round-3 cached arrays.

Exports aligned 256x256 PNGs (binary/raw/std/target/defect mask) and keeps
synthetic target/defect fields for evaluation. Never recrops raw independently.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from corrupt import mine_background_shapes
from degradation import degrade3, graft_fragments

KINDS = ("identity", "poll_detached", "poll_contact", "bin_fade", "bin_gap", "phys_gap")


def write_gray(path, array):
    cv2.imwrite(str(path), np.clip(array, 0, 255).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-kind", type=int, default=4)
    parser.add_argument("--seed-base", type=int, default=880_000)
    parser.add_argument("--real", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(args.manifest.read_text())
    for row in rows:
        row["cache_path"] = str(args.cache_root / Path(row["cache_path"]).name)
    test_rows = [r for r in rows if r["split"] == "test"]
    train_rows = [r for r in rows if r["split"] == "train"]
    shapes = []
    for row in test_rows[:128]:
        shapes.extend(mine_background_shapes(np.load(row["cache_path"])))
    fragments = graft_fragments([np.load(r["cache_path"]) for r in train_rows[::37]], np.random.default_rng(7))
    if not shapes:
        shapes = [np.ones((8, 8), np.uint8)]
    if not fragments:
        fragments = [np.ones((8, 8), np.uint8)]
    samples = []
    for kind_index, kind in enumerate(KINDS):
        for index in range(min(args.per_kind, len(test_rows))):
            row = test_rows[index]
            arrays = np.load(row["cache_path"])
            target = arrays["target"].astype(bool)
            source, raw, _, _, tier = degrade3(
                target, arrays["raw"], np.random.default_rng(args.seed_base + kind_index * 100003 + index),
                kind, shapes, fragments)
            sample_id = f"{kind}_{index:03d}"
            binary = args.out / f"{sample_id}_binary.png"
            raw_path = args.out / f"{sample_id}_raw.png"
            std_path = args.out / f"{sample_id}_std.png"
            target_path = args.out / f"{sample_id}_target.png"
            defect_path = args.out / f"{sample_id}_defect.png"
            write_gray(binary, np.where(source, 0, 255))
            write_gray(raw_path, 255.0 * (1.0 - np.clip(raw, 0, 1)))
            write_gray(std_path, 255.0 * (1.0 - np.clip(arrays["std"], 0, 1)))
            write_gray(target_path, np.where(target, 0, 255))
            write_gray(defect_path, np.where(source != target, 255, 0))
            samples.append({"id": sample_id, "literal": row["literal"], "kind": kind, "tier": tier,
                            "img_id": row["img_id"], "slot_name": row["slot_name"],
                            "binary": str(binary), "raw": str(raw_path), "std": str(std_path),
                            "target": str(target_path), "defect_mask": str(defect_path)})
    real_samples = []
    for index in range(min(args.real, len(test_rows))):
        row = test_rows[index]
        arrays = np.load(row["cache_path"])
        sample_id = f"real_{index:03d}"
        binary = args.out / f"{sample_id}_binary.png"
        raw_path = args.out / f"{sample_id}_raw.png"
        std_path = args.out / f"{sample_id}_std.png"
        write_gray(binary, np.where(arrays["binary"].astype(bool), 0, 255))
        write_gray(raw_path, arrays["raw_gray"])
        write_gray(std_path, 255.0 * (1.0 - np.clip(arrays["std"], 0, 1)))
        real_samples.append({"id": sample_id, "literal": row["literal"], "kind": "real",
                             "img_id": row["img_id"], "slot_name": row["slot_name"],
                             "binary": str(binary), "raw": str(raw_path), "std": str(std_path)})
    manifest = args.out / "pilot.jsonl"
    manifest.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n", encoding="utf-8")
    if real_samples:
        (args.out / "real.jsonl").write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in real_samples) + "\n", encoding="utf-8")
    (args.out / "pilot_meta.json").write_text(json.dumps({"samples": len(samples), "real": len(real_samples),
                                                            "kinds": list(KINDS)}, ensure_ascii=False, indent=2))
    print(json.dumps({"manifest": str(manifest), "samples": len(samples), "real": len(real_samples)}))


if __name__ == "__main__":
    main()
