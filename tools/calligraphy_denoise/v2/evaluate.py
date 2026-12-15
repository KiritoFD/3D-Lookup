"""Evaluate frozen checkpoints on held-out synthetic events and exact identity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from corrupt import degrade, mine_background_shapes
from contracts import dump, fields
from model import RestoreNetV2


def metrics(source, target, output):
    changed = source != target
    predicted = source != output
    correct = output == target
    remove = source & ~output
    add = ~source & output
    remove_target = source & ~target
    add_target = ~source & target
    return {"exact": int(np.array_equal(output, target)), "iou": float((correct & (target | output)).sum() / max(1, (target | output).sum())),
            "changed_pixels": int(predicted.sum()), "target_changed": int(changed.sum()),
            "remove_precision": float((remove & remove_target).sum() / max(1, remove.sum())),
            "add_precision": float((add & add_target).sum() / max(1, add.sum())),
            "remove_recall": float((remove & remove_target).sum() / max(1, remove_target.sum())),
            "add_recall": float((add & add_target).sum() / max(1, add_target.sum())),
            "identity_damage": float((predicted & (target == source)).sum() / max(1, source.size))}


def evaluate(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    arm = checkpoint["arm"]
    model = RestoreNetV2(arm).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    rows = [r for r in json.loads(Path(args.manifest).read_text()) if r["split"] == "test"]
    shapes = []
    for row in rows[:256]:
        shapes.extend(mine_background_shapes(np.load(row["cache_path"])))
    if not shapes:
        shapes = [np.ones((8, 8), np.uint8)]
    kinds = ("identity", "fade", "skeleton_gap", "stone", "erosion", "junction", "segment", "transplant", "contact")
    records = []
    for kind_index, kind in enumerate(kinds):
        for index, row in enumerate(rows[:args.limit]):
            arrays = np.load(row["cache_path"])
            target = arrays["target"].astype(bool)
            rng = np.random.default_rng(910_000 + kind_index * 100_003 + index)
            source, raw, _, _ = degrade(target, rng, kind, shapes, arrays["raw"])
            value = torch.from_numpy(fields(source.astype(np.float32), raw, arrays["std"], arrays["red"], arm))[None].to(device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(value).float()[0]
            remove = logits[0].sigmoid().cpu().numpy() >= args.threshold
            add = logits[1].sigmoid().cpu().numpy() >= args.threshold
            output = source.copy()
            output[remove & source] = False
            output[add & ~source] = True
            records.append({"img_id": row["img_id"], "slot_name": row["slot_name"], "kind": kind,
                            **metrics(source, target, output)})
    by_kind = {}
    for kind in kinds:
        group = [x for x in records if x["kind"] == kind]
        names = ["exact", "iou", "changed_pixels", "target_changed", "remove_precision", "add_precision",
                 "remove_recall", "add_recall", "identity_damage"]
        by_kind[kind] = {"n": len(group), "mean": {name: float(np.mean([x[name] for x in group])) for name in names},
                         "p10_iou": float(np.percentile([x["iou"] for x in group], 10))}
    dump(args.output, {"checkpoint": str(args.checkpoint), "arm": arm, "step": checkpoint["step"],
                       "threshold": args.threshold, "test_rows": len(rows), "by_kind": by_kind, "records": records})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--limit", type=int, default=128)
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
