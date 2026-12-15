"""Equal-budget fine-tuning from the Round-2 A3 checkpoint.

B0 keeps the Round-2 degradation recipe; B1 uses the Round-3 paired recipe.
Both start from the identical A3 last checkpoint with identical exposure.
"""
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
from corrupt import degrade as degrade2, mine_background_shapes
from degradation import WEIGHTS, degrade3, graft_fragments, sample_kind
from model import RestoreNetV2, loss_function


class TrainData(Dataset):
    def __init__(self, rows, recipe, steps, batch, seed):
        self.rows, self.recipe, self.steps, self.batch, self.seed = rows, recipe, steps, batch, seed
        self.shapes = []
        donors = []
        stride = max(1, len(rows) // 256)
        for row in rows[::stride][:256]:
            arrays = np.load(row["cache_path"])
            self.shapes.extend(mine_background_shapes(arrays))
            donors.append(arrays)
        if not self.shapes:
            self.shapes = [np.ones((8, 8), np.uint8)]
        self.fragments = graft_fragments(donors, np.random.default_rng(seed), max_count=256) or [np.ones((8, 8), np.uint8)]

    def __len__(self):
        return self.steps * self.batch

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + index * 7919)
        row = self.rows[int(rng.integers(len(self.rows)))]
        arrays = np.load(row["cache_path"])
        target = arrays["target"].astype(bool)
        if self.recipe == "B0":
            kinds = ("identity", "fade", "skeleton_gap", "stone", "erosion", "junction", "segment", "transplant", "contact")
            probs = (0.12, 0.12, 0.14, 0.08, 0.08, 0.08, 0.08, 0.15, 0.15)
            source, raw, unknown, _ = degrade2(target, rng, str(rng.choice(kinds, p=probs)), self.shapes, arrays["raw"])
        else:
            source, raw, unknown, _, _ = degrade3(target, arrays["raw"], rng, sample_kind(rng), self.shapes, self.fragments)
        source, target = source.astype(np.float32), target.astype(np.float32)
        value = fields(source, raw.astype(np.float32), arrays["std"], arrays["red"], "A3")
        return (torch.from_numpy(value), torch.from_numpy(source[None]), torch.from_numpy(target[None]),
                torch.ones(1, *source.shape), torch.from_numpy(unknown.astype(np.float32)[None]),
                torch.ones(1))


def validate(model, rows, dataset, device, threshold=0.9, limit=64):
    model.eval()
    records = {"remove_tp": 0, "remove_fp": 0, "add_tp": 0, "add_fp": 0, "exact": 0, "n": 0}
    kinds = list(WEIGHTS)
    with torch.inference_mode():
        for index, row in enumerate(rows[:limit]):
            arrays = np.load(row["cache_path"])
            target = arrays["target"].astype(bool)
            rng = np.random.default_rng(123_000 + index * 31)
            kind = kinds[index % len(kinds)]
            if kind == "identity":
                source, raw = target.copy(), arrays["raw"]
            else:
                source, raw, _, _, _ = degrade3(target, arrays["raw"], rng, kind, dataset.shapes, dataset.fragments)
            value = torch.from_numpy(fields(source.astype(np.float32), raw, arrays["std"], arrays["red"], "A3"))[None].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(value).float()[0]
            output = source.copy()
            output[(logits[0].sigmoid().cpu().numpy() >= threshold) & source] = False
            output[(logits[1].sigmoid().cpu().numpy() >= threshold) & ~source] = True
            records["remove_tp"] += int(((source & ~output) & ~target).sum())
            records["remove_fp"] += int(((source & ~output) & target).sum())
            records["add_tp"] += int(((~source & output) & target).sum())
            records["add_fp"] += int(((~source & output) & ~target).sum())
            records["exact"] += int(np.array_equal(output, target))
            records["n"] += 1
    records["remove_precision"] = records["remove_tp"] / max(1, records["remove_tp"] + records["remove_fp"])
    records["add_precision"] = records["add_tp"] / max(1, records["add_tp"] + records["add_fp"])
    records["score"] = records["remove_precision"] + records["add_precision"] + records["exact"] / max(1, records["n"])
    model.train()
    return records


def rebase(rows, cache_root):
    for row in rows:
        row["cache_path"] = str(Path(cache_root) / Path(row["cache_path"]).name)
    return rows


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    rows = rebase(json.loads(Path(args.manifest).read_text()), args.cache_root)
    train_rows = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    dataset = TrainData(train_rows, args.arm, args.steps, args.batch, args.seed)
    loader = DataLoader(dataset, batch_size=args.batch, num_workers=args.workers, pin_memory=True,
                        persistent_workers=args.workers > 0)
    parent = torch.load(args.parent, map_location=device, weights_only=False)
    model = RestoreNetV2("A3").to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(parent["model"])
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    warmup = max(1, args.warmup)

    def lr_at(step):
        if step <= warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_at)
    output = Path(args.output)
    (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    started = time.time()
    best_score, best_step = -1.0, 0
    dump(output / "config.json", {"arm": args.arm, "parent": str(args.parent), "parent_step": parent["step"],
                                  "params": params, "steps": args.steps, "batch": args.batch, "lr": args.lr,
                                  "weights": WEIGHTS if args.arm == "B1" else "round2_recipe"})
    for step, batch in enumerate(loader, 1):
        value, source, target, valid, uncertainty, weight = batch
        value = value.to(device, non_blocking=True).float().to(memory_format=torch.channels_last)
        source, target, valid, uncertainty, weight = (x.to(device, non_blocking=True).float()
                                                      for x in (source, target, valid, uncertainty, weight))
        optimizer.zero_grad(set_to_none=True)
        loss = None
        for begin in range(0, args.batch, args.microbatch):
            part = slice(begin, min(begin + args.microbatch, args.batch))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(value[part])
                part_loss, _ = loss_function(logits, source[part], target[part], valid[part], uncertainty[part], weight[part])
            (part_loss * (part.stop - part.start) / args.batch).backward()
            loss = part_loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 20 == 0:
            record = {"step": step, "loss": float(loss), "seconds": time.time() - started,
                      "steps_per_s": step / max(1e-6, time.time() - started), "arm": args.arm}
            with (output / "train.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
        if step % args.validate_every == 0 or step == args.steps:
            checkpoint = {"model": model.state_dict(), "arm": "A3", "origin_arm": args.arm,
                          "step": step, "params": params, "config": vars(args)}
            torch.save(checkpoint, output / "checkpoints" / "last.pt")
            metrics = validate(model, dev_rows, dataset, device)
            dump(output / f"validation_{step:05d}.json", metrics)
            if metrics["score"] > best_score:
                best_score, best_step = metrics["score"], step
                torch.save(checkpoint, output / "checkpoints" / "best.pt")
            print(json.dumps({"step": step, "validation": metrics}), flush=True)
        if step == args.steps:
            break
    dump(output / "completion.json", {"status": "ok", "arm": args.arm, "steps": args.steps, "best_step": best_step,
                                      "best_score": best_score, "params": params,
                                      "elapsed_seconds": time.time() - started,
                                      "parent": str(args.parent), "parent_step": parent["step"]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("B0", "B1"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--validate-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=90)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
