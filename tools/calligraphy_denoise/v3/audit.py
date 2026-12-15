"""P0 causal audit: reproduce A3, oracle-ROI localisation, threshold sweep,
raw-evidence dependence, and geometric candidate oracle coverage."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from contracts import dump, fields
from corrupt import degrade as degrade2, mine_background_shapes
from degradation import degrade3, graft_fragments
from model import RestoreNetV2
from proposals import apply_candidate, iou, oracle_best, proposals

NEW_KINDS = ("identity", "poll_detached", "poll_contact", "poll_stone", "cf_background",
             "cf_midstroke", "bin_fade", "bin_gap", "phys_gap")
OLD_KINDS = ("identity", "fade", "skeleton_gap", "stone", "erosion", "junction",
             "segment", "transplant", "contact")


def load_rows(manifest, cache_root):
    rows = json.loads(Path(manifest).read_text())
    for row in rows:
        row["cache_path"] = str(Path(cache_root) / Path(row["cache_path"]).name)
    return rows


def predict(model, binary, raw, std, red, arm, device, raw_override=None, std_override=None):
    value = fields(binary.astype(np.float32),
                   (raw if raw_override is None else raw_override).astype(np.float32),
                   std if std_override is None else std_override, red, arm)
    tensor = torch.from_numpy(value)[None].to(device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(tensor).float()[0]
    return logits[0].sigmoid().cpu().numpy(), logits[1].sigmoid().cpu().numpy()


def edit(binary, prob_remove, prob_add, threshold):
    output = binary.copy()
    output[(prob_remove >= threshold) & binary] = False
    output[(prob_add >= threshold) & ~binary] = True
    return output


def event_metrics(source, target, output):
    diff = source != target
    repaired = diff & (output == target)
    wrong = (output != target) & ~diff
    remove_t, add_t = source & ~target, ~source & target
    remove_p = source & ~output
    add_p = ~source & output
    return {
        "iou": iou(output, target),
        "input_iou": iou(source, target),
        "remove_precision": float((remove_p & remove_t).sum() / max(1, remove_p.sum())),
        "add_precision": float((add_p & add_t).sum() / max(1, add_p.sum())),
        "remove_recall": float((remove_p & remove_t).sum() / max(1, remove_t.sum())),
        "add_recall": float((add_p & add_t).sum() / max(1, add_t.sum())),
        "repair_fraction": float(repaired.sum() / max(1, diff.sum())),
        "wrong_pixels": int(wrong.sum()),
        "success": int(diff.sum() > 0 and repaired.sum() >= 0.8 * diff.sum()
                       and wrong.sum() <= max(5, 0.05 * diff.sum())),
        "identity_ok": int(diff.sum() == 0 and np.array_equal(output, source)),
    }


def make_event(row, kind, seed, shapes, fragments, family):
    arrays = np.load(row["cache_path"])
    target = arrays["target"].astype(bool)
    rng = np.random.default_rng(seed)
    if family == "old":
        source, raw, _, _ = degrade2(target, rng, kind, shapes, arrays["raw"])
        tier = ""
    else:
        source, raw, _, _, tier = degrade3(target, arrays["raw"], rng, kind, shapes, fragments)
    return arrays, target, source, raw, tier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-kind", type=int, default=48)
    parser.add_argument("--threshold", type=float, default=0.9)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    arm = checkpoint["arm"]
    model = RestoreNetV2(arm).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    rows = load_rows(args.manifest, args.cache_root)
    test_rows = [r for r in rows if r["split"] == "test"]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    train_rows = [r for r in rows if r["split"] == "train"]
    shapes = []
    for row in (test_rows + dev_rows)[:256]:
        shapes.extend(mine_background_shapes(np.load(row["cache_path"])))
    fragments = graft_fragments([np.load(r["cache_path"]) for r in train_rows[::37]], np.random.default_rng(7))
    if not shapes:
        shapes = [np.ones((8, 8), np.uint8)]
    if not fragments:
        fragments = [np.ones((8, 8), np.uint8)]
    started = time.time()
    result = {"checkpoint": str(args.checkpoint), "arm": arm, "step": checkpoint["step"],
              "threshold": args.threshold, "panels": {}}
    # 1) Old-family reproduction on the frozen test images.
    for family, kinds, source_rows, seed_base in (
            ("old_on_test512", OLD_KINDS, test_rows, 910_000),
            ("new_on_test512", NEW_KINDS, test_rows, 920_000)):
        panel = {}
        for kind_index, kind in enumerate(kinds):
            records = []
            for index, row in enumerate(source_rows[:args.per_kind]):
                arrays, target, source, raw, tier = make_event(
                    row, kind, seed_base + kind_index * 100003 + index, shapes, fragments,
                    "old" if family.startswith("old") else "new")
                prob_r, prob_a = predict(model, source, raw, arrays["std"], arrays["red"], arm, device)
                output = edit(source, prob_r, prob_a, args.threshold)
                records.append({**event_metrics(source, target, output),
                                "slot_name": row["slot_name"], "tier": tier})
            panel[kind] = {"n": len(records),
                           "mean": {k: float(np.mean([r[k] for r in records]))
                                    for k in ("iou", "input_iou", "remove_precision", "add_precision",
                                              "remove_recall", "add_recall", "repair_fraction", "wrong_pixels", "success")}}
        result["panels"][family] = panel
    # 2) Oracle ROI restriction (new family, test images).
    oracle_records = []
    for kind_index, kind in enumerate(NEW_KINDS):
        for index, row in enumerate(test_rows[:args.per_kind]):
            arrays, target, source, raw, tier = make_event(row, kind, 930_000 + kind_index * 100003 + index,
                                                            shapes, fragments, "new")
            prob_r, prob_a = predict(model, source, raw, arrays["std"], arrays["red"], arm, device)
            free = edit(source, prob_r, prob_a, args.threshold)
            diff = source != target
            roi = cv2.dilate(diff.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            restricted = np.where(roi, free, source)
            oracle_records.append({**event_metrics(source, target, free),
                                   "oracle_iou": iou(restricted, target), "kind": kind})
    result["oracle_roi"] = {
        "free_iou": float(np.mean([r["iou"] for r in oracle_records])),
        "oracle_roi_iou": float(np.mean([r["oracle_iou"] for r in oracle_records])),
        "free_success": float(np.mean([r["success"] for r in oracle_records])),
        "n": len(oracle_records)}
    # 3) Threshold sweep on dev (new family).
    sweep = {}
    for threshold in (0.5, 0.65, 0.8, 0.9, 0.95):
        precisions = []
        for kind_index, kind in enumerate(NEW_KINDS):
            for index, row in enumerate(dev_rows[:24]):
                arrays, target, source, raw, tier = make_event(row, kind, 940_000 + kind_index * 100003 + index,
                                                                shapes, fragments, "new")
                prob_r, prob_a = predict(model, source, raw, arrays["std"], arrays["red"], arm, device)
                output = edit(source, prob_r, prob_a, threshold)
                precisions.append(event_metrics(source, target, output))
        sweep[str(threshold)] = {
            "mean_iou": float(np.mean([r["iou"] for r in precisions])),
            "mean_success": float(np.mean([r["success"] for r in precisions])),
            "mean_wrong": float(np.mean([r["wrong_pixels"] for r in precisions]))}
    result["threshold_sweep_dev"] = sweep
    # 4) Raw-evidence dependence: raw zeroed / STD shuffled (sensitivity only).
    leak = {}
    shuffled_std = [r for r in rows if r["split"] == "train"][::101]
    for kind in ("phys_gap", "poll_contact", "bin_gap", "bin_fade"):
        base, no_raw, bad_std = [], [], []
        for index, row in enumerate(test_rows[:32]):
            arrays, target, source, raw, tier = make_event(row, kind, 950_000 + index * 733, shapes, fragments, "new")
            donor = np.load(shuffled_std[index % len(shuffled_std)]["cache_path"])
            for bucket, raw_override, std_override in (
                    (base, None, None),
                    (no_raw, np.zeros_like(raw), None),
                    (bad_std, None, donor["std"])):
                prob_r, prob_a = predict(model, source, raw, arrays["std"], arrays["red"], arm, device,
                                         raw_override, std_override)
                bucket.append(event_metrics(source, target, edit(source, prob_r, prob_a, args.threshold)))
        leak[kind] = {name: {"iou": float(np.mean([r["iou"] for r in values])),
                             "success": float(np.mean([r["success"] for r in values]))}
                      for name, values in (("normal", base), ("raw_zeroed", no_raw), ("std_shuffled", bad_std))}
    result["raw_leak_sensitivity"] = leak
    # 5) Geometric candidate oracle coverage (new family).
    coverage = []
    for kind_index, kind in enumerate(NEW_KINDS):
        for index, row in enumerate(test_rows[:32]):
            arrays, target, source, raw, tier = make_event(row, kind, 960_000 + kind_index * 100003 + index,
                                                            shapes, fragments, "new")
            candidates = proposals(source, raw)
            _, best_iou, _ = oracle_best(source, target, candidates)
            coverage.append({"kind": kind, "identity_iou": iou(source, target), "oracle_iou": best_iou,
                             "oracle_gain": best_iou - iou(source, target)})
    result["candidate_oracle"] = {
        "mean_identity_iou": float(np.mean([r["identity_iou"] for r in coverage])),
        "mean_oracle_iou": float(np.mean([r["oracle_iou"] for r in coverage])),
        "coverage_gain_gt_0.01": float(np.mean([r["oracle_gain"] > 0.01 for r in coverage])),
        "by_kind": {kind: float(np.mean([r["oracle_gain"] for r in coverage if r["kind"] == kind])) for kind in NEW_KINDS},
        "n": len(coverage)}
    result["elapsed_seconds"] = time.time() - started
    dump(args.output, result)
    print(json.dumps({"oracle_roi": result["oracle_roi"], "candidate_oracle": result["candidate_oracle"]}, indent=2))


if __name__ == "__main__":
    main()
