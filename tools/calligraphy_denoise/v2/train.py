"""Train one equal-budget restoration arm on the 3090."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from contracts import dump, fields
from corrupt import degrade, mine_background_shapes
from model import RestoreNetV2, loss_function


class PairedDataset(Dataset):
    def __init__(self, rows, arm, steps, batch, seed, pseudo_manifest=None):
        self.rows, self.arm, self.steps, self.batch, self.seed = rows, arm, steps, batch, seed
        self.pseudo = pseudo_manifest or {}
        self.shapes = []
        for row in rows[: min(len(rows), 256)]:
            arrays = np.load(row["cache_path"])
            self.shapes.extend(mine_background_shapes(arrays))
        if not self.shapes:
            self.shapes = [np.ones((8, 8), np.uint8)]

    def __len__(self):
        return self.steps * self.batch

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + index * 7919)
        row = self.rows[int(rng.integers(len(self.rows)))]
        arrays = np.load(row["cache_path"])
        raw = arrays["raw"]
        if self.arm != "A0" and row["img_id"] in self.pseudo and rng.random() < 0.4:
            pseudo = np.load(self.pseudo[row["img_id"]]["path"])
            source = arrays["binary"].astype(np.float32)
            remove, add, protect, unknown = (pseudo[name].astype(np.float32) for name in ("remove", "add", "protect", "unknown"))
            target = source.copy()
            target[remove > 0] = 0
            target[add > 0] = 1
            valid = np.maximum.reduce((remove, add, protect))
            weight = 0.6
        else:
            kinds = ("identity", "fade", "skeleton_gap", "stone", "erosion", "junction", "segment", "transplant", "contact")
            probabilities = (0.12, 0.12, 0.14, 0.08, 0.08, 0.08, 0.08, 0.15, 0.15)
            target = arrays["target"].astype(bool)
            source, raw, unknown, _ = degrade(target, rng, rng.choice(kinds, p=probabilities), self.shapes, arrays["raw"])
            source, target = source.astype(np.float32), target.astype(np.float32)
            valid, weight = np.ones_like(source, np.float32), 1.0
        value = fields(source, raw.astype(np.float32), arrays["std"], arrays["red"], self.arm)
        return (torch.from_numpy(value), torch.from_numpy(source[None]), torch.from_numpy(target[None]),
                torch.from_numpy(valid[None]), torch.from_numpy(unknown[None]), torch.tensor(weight, dtype=torch.float32))


def evaluate(model, rows, arm, device, shapes, threshold=0.9, limit=128):
    model.eval()
    result = {"threshold": threshold, "n": 0, "exact": 0, "remove_tp": 0, "remove_fp": 0,
              "add_tp": 0, "add_fp": 0, "changed": 0, "target_changed": 0}
    with torch.inference_mode():
        for index, row in enumerate(rows[:limit]):
            arrays = np.load(row["cache_path"])
            target = arrays["target"].astype(bool)
            rng = np.random.default_rng(90_000 + index * 31)
            source, raw, unknown, _ = degrade(target, rng, "mixed", shapes, arrays["raw"])
            value = torch.from_numpy(fields(source.astype(np.float32), raw, arrays["std"], arrays["red"], arm))[None].to(device)
            logits = model(value).float()[0]
            remove = logits[0].sigmoid().cpu().numpy() >= threshold
            add = logits[1].sigmoid().cpu().numpy() >= threshold
            output = source.copy()
            remove &= source
            add &= ~source
            output[remove] = False
            output[add] = True
            result["exact"] += int(np.array_equal(output, target))
            result["remove_tp"] += int((remove & ~target).sum())
            result["remove_fp"] += int((remove & target).sum())
            result["add_tp"] += int((add & target).sum())
            result["add_fp"] += int((add & ~target).sum())
            result["changed"] += int((output != source).sum())
            result["target_changed"] += int((source != target).sum())
            result["n"] += 1
    result["remove_precision"] = result["remove_tp"] / max(1, result["remove_tp"] + result["remove_fp"])
    result["add_precision"] = result["add_tp"] / max(1, result["add_tp"] + result["add_fp"])
    result["change_recall"] = (result["remove_tp"] + result["add_tp"]) / max(1, result["target_changed"])
    model.train()
    return result


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("3090 CUDA is required")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    rows = json.loads(Path(args.manifest).read_text())
    train_rows = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    pseudo = {}
    pseudo_path = Path(args.pseudo_manifest)
    if pseudo_path.exists():
        pseudo = json.loads(pseudo_path.read_text())["images"]
    dataset = PairedDataset(train_rows, args.arm, args.steps, args.batch, args.seed, pseudo)
    loader = DataLoader(dataset, batch_size=args.batch, num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    model = RestoreNetV2(args.arm).to(device).to(memory_format=torch.channels_last)
    parameter_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    output = Path(args.output)
    (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    log = output / "train.jsonl"
    started = time.time()
    best_score = -float("inf")
    best_step = 0
    for step, batch in enumerate(loader, 1):
        value, source, target, valid, uncertainty, weight = batch
        value = value.to(device, non_blocking=True).float().to(memory_format=torch.channels_last)
        source, target = source.to(device, non_blocking=True).float(), target.to(device, non_blocking=True).float()
        valid, uncertainty, weight = (x.to(device, non_blocking=True).float() for x in (valid, uncertainty, weight))
        optimizer.zero_grad(set_to_none=True)
        for begin in range(0, args.batch, args.microbatch):
            part = slice(begin, min(begin + args.microbatch, args.batch))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(value[part])
                loss, _ = loss_function(logits, source[part], target[part], valid[part], uncertainty[part], weight[part])
            (loss * (part.stop - part.start) / args.batch).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.log_every == 0:
            record = {"step": step, "loss": float(loss.detach()), "seconds": time.time() - started,
                      "steps_per_s": step / max(1e-6, time.time() - started), "arm": args.arm,
                      "params": parameter_count}
            log.open("a", encoding="utf-8").write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
        if step % args.validate_every == 0 or step == args.steps:
            checkpoint = {"model": model.state_dict(), "arm": args.arm, "step": step, "params": parameter_count,
                          "config": vars(args)}
            torch.save(checkpoint, output / "checkpoints" / "last.pt")
            metrics = evaluate(model, dev_rows, args.arm, device, dataset.shapes, args.threshold, args.validation_limit)
            metrics["selection_score"] = metrics["remove_precision"] + metrics["add_precision"] + metrics["change_recall"]
            dump(output / f"validation_{step:05d}.json", metrics)
            if metrics["selection_score"] > best_score:
                best_score, best_step = metrics["selection_score"], step
                torch.save(checkpoint, output / "checkpoints" / "best.pt")
            print(json.dumps({"step": step, "validation": metrics}), flush=True)
        if step == args.steps:
            break
    dump(output / "completion.json", {"status": "ok", "arm": args.arm, "steps": args.steps,
                                      "best_step": best_step, "params": parameter_count,
                                      "elapsed_seconds": time.time() - started,
                                      "pseudo_images": len(pseudo), "train_rows": len(train_rows),
                                      "dev_rows": len(dev_rows)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("A0", "A1", "A2", "A3", "A4"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pseudo-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--validation-limit", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=90)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
