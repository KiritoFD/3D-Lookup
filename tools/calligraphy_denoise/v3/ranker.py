"""B2 candidate selector: a small scorer on a frozen backbone's outputs.

Labels come only from synthetic events with known references (oracle-best
candidate by IoU). Inference falls back to identity below the confidence gate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from audit import NEW_KINDS, event_metrics, load_rows, make_event, predict, edit
from contracts import dump
from corrupt import mine_background_shapes
from degradation import graft_fragments
from model import RestoreNetV2
from proposals import apply_candidate, candidate_features, iou, oracle_best, proposals

NAMES = ("identity", "trim_small", "trim_thin", "trim_both", "add_weak", "add_gap", "add_both", "full")


def vector(binary, raw, name, candidate, prob_r, prob_a):
    feats = candidate_features(binary, raw, name, candidate, prob_r, prob_a)
    values = [feats["remove_frac"], feats["add_frac"], feats["raw_in_add"], feats["raw_in_remove"],
              feats.get("prob_remove_in_remove", 0.0), feats.get("prob_add_in_add", 0.0),
              float(binary.mean())]
    values += [1.0 if name == other else 0.0 for other in NAMES]
    return np.asarray(values, dtype=np.float32)


class Scorer(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, value):
        return self.net(value).squeeze(-1)


def collect(model, rows, shapes, fragments, device, per_kind, seed_base, label):
    examples = []
    for kind_index, kind in enumerate(NEW_KINDS):
        for index, row in enumerate(rows[:per_kind]):
            arrays, target, source, raw, tier = make_event(row, kind, seed_base + kind_index * 100003 + index,
                                                           shapes, fragments, "new")
            prob_r, prob_a = predict(model, source, raw, arrays["std"], arrays["red"], "A3", device)
            candidates = proposals(source, raw)
            _, _, _ = oracle_best(source, target, candidates)
            best_name, best_iou, _ = oracle_best(source, target, candidates)
            features = np.stack([vector(source, raw, name, candidates[name], prob_r, prob_a) for name in NAMES])
            examples.append({"features": features, "label": NAMES.index(best_name), "kind": kind, "tier": tier,
                             "slot_name": row["slot_name"], "img_id": row["img_id"],
                             "source": source, "raw": raw, "target": target,
                             "prob_r": prob_r, "prob_a": prob_a, "candidates": candidates,
                             "oracle_iou": best_iou})
    return examples


def evaluate_selector(scorer, examples, device, gate=0.5, threshold=0.9):
    scorer.eval()
    rows = []
    with torch.inference_mode():
        for example in examples:
            features = torch.from_numpy(example["features"]).to(device)
            scores = scorer(features)
            probs = scores.softmax(dim=0).cpu().numpy()
            pick = int(np.argmax(probs))
            if probs[pick] < gate:
                pick = 0
            chosen = apply_candidate(example["source"], example["candidates"][NAMES[pick]])
            free = edit(example["source"], example["prob_r"], example["prob_a"], threshold)
            rows.append({"kind": example["kind"], "picked": NAMES[pick],
                         "selected_iou": iou(chosen, example["target"]),
                         "free_iou": iou(free, example["target"]),
                         "identity_iou": iou(example["source"], example["target"]),
                         "oracle_iou": example["oracle_iou"],
                         **{f"sel_{k}": v for k, v in event_metrics(example["source"], example["target"], chosen).items()}})
    return {"n": len(rows),
            "selected_iou": float(np.mean([r["selected_iou"] for r in rows])),
            "free_iou": float(np.mean([r["free_iou"] for r in rows])),
            "identity_iou": float(np.mean([r["identity_iou"] for r in rows])),
            "oracle_iou": float(np.mean([r["oracle_iou"] for r in rows])),
            "selected_success": float(np.mean([r["sel_success"] for r in rows])),
            "pick_counts": {name: int(sum(r["picked"] == name for r in rows)) for name in NAMES},
            "records": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True, help="Frozen B1 checkpoint")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-per-kind", type=int, default=96)
    parser.add_argument("--test-per-kind", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = RestoreNetV2("A3").to(device).eval()
    model.load_state_dict(checkpoint["model"])
    rows = load_rows(args.manifest, args.cache_root)
    train_rows = [r for r in rows if r["split"] == "train"]
    test_rows = [r for r in rows if r["split"] == "test"]
    shapes = []
    for row in (train_rows + test_rows)[:256]:
        shapes.extend(mine_background_shapes(np.load(row["cache_path"])))
    fragments = graft_fragments([np.load(r["cache_path"]) for r in train_rows[::37]], np.random.default_rng(7))
    if not shapes:
        shapes = [np.ones((8, 8), np.uint8)]
    if not fragments:
        fragments = [np.ones((8, 8), np.uint8)]
    train_examples = collect(model, train_rows, shapes, fragments, device, args.train_per_kind, 970_000, "train")
    test_examples = collect(model, test_rows, shapes, fragments, device, args.test_per_kind, 920_000, "test")
    in_dim = train_examples[0]["features"].shape[1]
    scorer = Scorer(in_dim).to(device)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=1e-3, weight_decay=0.01)
    features = torch.from_numpy(np.stack([e["features"] for e in train_examples])).to(device)
    labels = torch.tensor([e["label"] for e in train_examples], device=device)
    for _ in range(args.epochs):
        optimizer.zero_grad()
        scores = scorer(features)
        loss = nn.functional.cross_entropy(scores, labels)
        loss.backward()
        optimizer.step()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": scorer.state_dict(), "in_dim": in_dim, "names": NAMES}, output)
    result = evaluate_selector(scorer, test_examples, device)
    dump(output.with_suffix(".metrics.json"), {"checkpoint": str(args.checkpoint), "result": result})
    print(json.dumps({k: result[k] for k in ("selected_iou", "free_iou", "identity_iou", "oracle_iou", "selected_success")}, indent=2))


if __name__ == "__main__":
    main()
