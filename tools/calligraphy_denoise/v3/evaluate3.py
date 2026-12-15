"""Frozen-test event evaluation for Round-3 checkpoints (new degradations)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit import NEW_KINDS, event_metrics, load_rows, make_event, predict, edit
from contracts import dump
from corrupt import mine_background_shapes
from degradation import graft_fragments
from model import RestoreNetV2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-kind", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    arm = checkpoint["arm"]
    model = RestoreNetV2(arm).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    rows = load_rows(args.manifest, args.cache_root)
    test_rows = [r for r in rows if r["split"] == "test"]
    train_rows = [r for r in rows if r["split"] == "train"]
    shapes = []
    for row in test_rows[:256]:
        shapes.extend(mine_background_shapes(np.load(row["cache_path"])))
    fragments = graft_fragments([np.load(r["cache_path"]) for r in train_rows[::37]], np.random.default_rng(7))
    if not shapes:
        shapes = [np.ones((8, 8), np.uint8)]
    if not fragments:
        fragments = [np.ones((8, 8), np.uint8)]
    records = []
    for kind_index, kind in enumerate(NEW_KINDS):
        for index, row in enumerate(test_rows[:args.per_kind]):
            arrays, target, source, raw, tier = make_event(row, kind, 920_000 + kind_index * 100003 + index,
                                                           shapes, fragments, "new")
            prob_r, prob_a = predict(model, source, raw, arrays["std"], arrays["red"], arm, device)
            output = edit(source, prob_r, prob_a, args.threshold)
            records.append({"img_id": row["img_id"], "slot_name": row["slot_name"], "kind": kind, "tier": tier,
                            **event_metrics(source, target, output)})
    by_kind = {}
    for kind in NEW_KINDS:
        group = [r for r in records if r["kind"] == kind]
        by_kind[kind] = {"n": len(group), "mean": {name: float(np.mean([r[name] for r in group]))
                                                   for name in ("iou", "input_iou", "remove_precision", "add_precision",
                                                                "remove_recall", "add_recall", "repair_fraction",
                                                                "wrong_pixels", "success", "identity_ok")}}
    by_tier = {}
    for tier in ("s", "m", "l"):
        group = [r for r in records if r["tier"] == tier and r["kind"] in ("bin_gap", "phys_gap")]
        if group:
            by_tier[tier] = {"n": len(group),
                             "success": float(np.mean([r["success"] for r in group])),
                             "add_precision": float(np.mean([r["add_precision"] for r in group]))}
    by_slot = {}
    for slot in sorted({r["slot_name"] for r in records}):
        group = [r for r in records if r["slot_name"] == slot]
        by_slot[slot] = {"n": len(group), "success": float(np.mean([r["success"] for r in group])),
                         "iou": float(np.mean([r["iou"] for r in group]))}
    dump(args.output, {"label": args.label or str(args.checkpoint), "checkpoint": str(args.checkpoint),
                       "arm": checkpoint.get("origin_arm", arm), "step": checkpoint["step"],
                       "threshold": args.threshold, "by_kind": by_kind, "by_gap_tier": by_tier,
                       "by_slot": by_slot, "records": records})
    print(json.dumps({"arm": checkpoint.get("origin_arm", arm), "contact_remove_precision": by_kind["poll_contact"]["mean"]["remove_precision"],
                      "identity_iou": by_kind["identity"]["mean"]["iou"]}, indent=2))


if __name__ == "__main__":
    main()
