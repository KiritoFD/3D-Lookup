"""Train a conservative single-character dirt/ink-loss restoration U-Net.

Supervision is synthetic but distribution-aware: clean7 characters are damaged
with measured dust/fiber/blot/border/fade processes. The network predicts a
defect gate and a bounded residual; inference leaves low-confidence pixels
untouched. This is deliberately not an unconstrained text-to-image model.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from defects import binary_metrics, corrupt, read_gray, safe_cc
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset


class DoubleConv(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            torch.nn.GroupNorm(8, out_channels), torch.nn.SiLU(),
            torch.nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            torch.nn.GroupNorm(8, out_channels), torch.nn.SiLU(),
        )

    def forward(self, value):
        return self.net(value)


class RestoreNet(torch.nn.Module):
    def __init__(self, channels=(24, 48, 96, 192)):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.down1 = DoubleConv(3, c1)
        self.down2 = DoubleConv(c1, c2)
        self.down3 = DoubleConv(c2, c3)
        self.down4 = DoubleConv(c3, c4)
        self.up3 = DoubleConv(c3 + c4, c3)
        self.up2 = DoubleConv(c2 + c3, c2)
        self.up1 = DoubleConv(c1 + c2, c1)
        self.out = torch.nn.Conv2d(c1, 2, 1)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)

    def forward(self, value):
        a = self.down1(value)
        b = self.down2(F.max_pool2d(a, 2))
        c = self.down3(F.max_pool2d(b, 2))
        d = self.down4(F.max_pool2d(c, 2))
        u = self.up3(torch.cat((F.interpolate(d, size=c.shape[-2:], mode="bilinear", align_corners=False), c), 1))
        u = self.up2(torch.cat((F.interpolate(u, size=b.shape[-2:], mode="bilinear", align_corners=False), b), 1))
        u = self.up1(torch.cat((F.interpolate(u, size=a.shape[-2:], mode="bilinear", align_corners=False), a), 1))
        output = self.out(u)
        return output[:, :1], torch.tanh(output[:, 1:2]) * 0.35


def build_fields(gray):
    ink = 1.0 - gray.astype(np.float32) / 255.0
    local_mean = cv2.blur(ink, (7, 7))
    gradient_x = cv2.Sobel(ink, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(ink, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.clip(np.hypot(gradient_x, gradient_y), 0, 1)
    return np.stack((ink, local_mean, gradient)).astype(np.float32)


def group_train_split(rows, master_by_id, seed):
    rng = random.Random(seed)
    groups = sorted({master_by_id[row["img_id"]]["source_group_id"] or f"missing:{row['img_id']}" for row in rows})
    rng.shuffle(groups)
    validation_groups = set(groups[:max(1, len(groups) // 10)])
    train_rows, validation_rows = [], []
    for row in rows:
        metadata = master_by_id[row["img_id"]]
        if metadata.get("eval200_id_overlap") == "1":
            continue
        group = metadata["source_group_id"] or f"missing:{row['img_id']}"
        (validation_rows if group in validation_groups else train_rows).append(row)
    if not train_rows or not validation_rows:
        raise ValueError("Empty train/validation split")
    return train_rows, validation_rows


class RestorationData(Dataset):
    def __init__(self, rows, steps, batch, seed, kind=None, offset=0):
        self.rows = rows
        self.steps, self.batch, self.seed, self.kind = steps, batch, seed, kind
        self.offset = offset

    def __len__(self):
        return self.steps * self.batch if self.kind is None else len(self.rows)

    def __getitem__(self, index):
        if self.kind is None:
            rng = np.random.default_rng(self.seed + (index + self.offset) * 7919)
            row = self.rows[int(rng.integers(len(self.rows)))]
            kind = str(rng.choice(("speck", "fiber", "blot", "border", "fade", "mixed", "clean"), p=(0.16, 0.14, 0.10, 0.08, 0.10, 0.32, 0.10)))
        else:
            rng = np.random.default_rng(self.seed + index * 7919)
            row = self.rows[index]
            kind = self.kind
        gray = read_gray(row["image_path"])
        if gray.shape != (256, 256):
            gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
        if kind == "clean":
            dirty, foreign, ink_loss = gray, np.zeros_like(gray, dtype=bool), np.zeros_like(gray, dtype=bool)
        else:
            dirty, foreign, ink_loss = corrupt(gray, rng, kind)
        target_mask = cv2.dilate((foreign | ink_loss).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        source = 1.0 - dirty.astype(np.float32) / 255.0
        target = 1.0 - gray.astype(np.float32) / 255.0
        return (
            torch.from_numpy(build_fields(dirty)), torch.from_numpy(source[None]),
            torch.from_numpy(target[None]), torch.from_numpy(target_mask.astype(np.float32)[None]),
        )


def loss_function(defect_logit, delta, source, target, mask):
    positive = mask.sum()
    negative = mask.numel() - positive
    pos_weight = (negative / positive.clamp_min(1)).clamp(1, 30)
    detection = F.binary_cross_entropy_with_logits(defect_logit, mask, pos_weight=pos_weight)
    repaired = (source + delta).clamp(0, 1)
    local = (((repaired - target).abs() * mask).sum() / mask.sum().clamp_min(1))
    outside = (delta.abs() * (1 - mask)).mean()
    sobel = delta.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])[None, None] / 8
    dx = F.conv2d(F.pad(repaired - target, (1, 1, 1, 1), mode="replicate"), sobel)
    dy = F.conv2d(F.pad(repaired - target, (1, 1, 1, 1), mode="replicate"), sobel.transpose(-1, -2))
    edge = ((dx.abs() + dy.abs()) * mask).sum() / mask.sum().clamp_min(1)
    total = 0.5 * detection + local + 0.15 * outside + 0.1 * edge
    return total, {"detection": detection.detach(), "local": local.detach(), "outside": outside.detach(), "edge": edge.detach()}


def load_restore_model(path, device="cuda"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = RestoreNet(tuple(checkpoint["config"]["channels"])).to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def restore_image(model, gray, device="cuda", threshold=0.7):
    source = 1.0 - gray.astype(np.float32) / 255.0
    fields = torch.from_numpy(build_fields(gray))[None].to(device).float().to(memory_format=torch.channels_last)
    device_type = str(device).split(":")[0]
    with torch.inference_mode(), torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
        defect, delta = model(fields)
        active = (defect.float().sigmoid() >= threshold)[0, 0]
        repaired = (torch.from_numpy(source)[None, None].to(device) + delta.float()).clamp(0, 1)[0, 0]
        ink = torch.where(active, repaired, torch.from_numpy(source).to(device))
    return np.clip((1 - ink.cpu().numpy()) * 255, 0, 255).round().astype(np.uint8)


def evaluate(model, rows, device, threshold, kinds, per_kind=64):
    model.eval()
    result = {}
    for kind in kinds:
        records = []
        for index, row in enumerate(rows[:per_kind]):
            gray = read_gray(row["image_path"])
            rng = np.random.default_rng(120_000 + index * 31 + list(kinds).index(kind))
            dirty, foreign, ink_loss = corrupt(gray, rng, kind)
            prediction = restore_image(model, dirty, device, threshold)
            record = binary_metrics(prediction, gray, foreign, ink_loss)
            record["input_iou"] = binary_metrics(dirty, gray, foreign, ink_loss)["iou"]
            records.append(record)
        names = sorted({name for row in records for name in row})
        result[kind] = {
            "n": len(records),
            "mean": {name: float(np.mean([row[name] for row in records if name in row])) for name in names},
            "p10_iou": float(np.percentile([row["iou"] for row in records], 10)),
        }
    model.train()
    return result


def save_real_outputs(model, rows, out, device, threshold):
    directory = out / "real"
    directory.mkdir(parents=True, exist_ok=True)
    images = []
    for index, row in enumerate(rows):
        gray = read_gray(row["image_path"])
        restored = restore_image(model, gray, device, threshold)
        safe = safe_cc(gray)
        cv2.imwrite(str(directory / f"{row['img_id']}.png"), restored)
        images.append([gray, restored, safe])
    tile = 128
    sheet = Image.new("RGB", (tile * 3, len(images) * (tile + 20)), "white")
    draw = ImageDraw.Draw(sheet)
    for column, label in enumerate(("raw", "RestoreNet", "safe_cc")):
        draw.text((column * tile + 3, 3), label, fill="black")
    for row_index, (row, group) in enumerate(zip(rows, images)):
        y = 20 + row_index * (tile + 20)
        draw.text((3, y + 2), row["img_id"], fill="black")
        for column, image in enumerate(group):
            sheet.paste(Image.fromarray(image).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (column * tile, y))
    sheet.save(out / "real_model_methods.jpg", quality=88)


def train(config):
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    with Path(config["clean_csv"]).open(encoding="utf-8-sig", newline="") as stream:
        clean_rows = list(csv.DictReader(stream))
    with Path(config["master_csv"]).open(encoding="utf-8-sig", newline="") as stream:
        master_by_id = {row["img_id"]: row for row in csv.DictReader(stream)}
    train_rows, validation_rows = group_train_split(clean_rows, master_by_id, config["seed"])
    out = Path(config["output"])
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    start_step = 0
    if config.get("resume"):
        resumed = torch.load(config["resume"], map_location=device, weights_only=False)
        start_step = int(resumed["step"])
        if start_step >= config["steps"]:
            raise ValueError("Resume checkpoint is already at or beyond the configured final step")
    dataset = RestorationData(train_rows, config["steps"], config["batch"], config["seed"], offset=start_step * config["batch"])
    loader = DataLoader(dataset, batch_size=config["batch"], shuffle=False, num_workers=config["workers"], pin_memory=True)
    model = RestoreNet(tuple(config["channels"])).to(device).to(memory_format=torch.channels_last)
    if config.get("resume"):
        model.load_state_dict(resumed["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"], fused=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + start_step + 1) / 100)
        * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * (step + start_step) / config["steps"]))),
    )
    started = time.time()
    best_score = -1.0
    if config.get("resume"):
        for path in out.glob("validation_*.json"):
            best_score = max(best_score, float(json.loads(path.read_text(encoding="utf-8"))["selection_score"]))
    validation_kinds = ("speck", "fiber", "blot", "border", "fade", "mixed", "clean")
    log_path = out / ("train_resume.jsonl" if config.get("resume") else "train.jsonl")
    with log_path.open("a", buffering=1) as log:
        for step, (fields, source, target, mask) in enumerate(loader, start_step + 1):
            fields = fields.to(device, non_blocking=True).float().to(memory_format=torch.channels_last)
            source = source.to(device, non_blocking=True).float()
            target = target.to(device, non_blocking=True).float()
            mask = mask.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for begin in range(0, len(fields), config["microbatch"]):
                part = slice(begin, begin + config["microbatch"])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    defect, delta = model(fields[part])
                    loss, _ = loss_function(defect, delta, source[part], target[part], mask[part])
                (loss * len(fields[part]) / len(fields)).backward()
                losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if step == 1 or step % 10 == 0:
                record = {"step": step, "loss": float(torch.stack(losses).mean()), "steps_per_s": (step - start_step) / (time.time() - started),
                          "lr": scheduler.get_last_lr()[0], "defect_fraction": float(mask.mean())}
                log.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
            if step % config["validate_every"] == 0 or step == config["steps"]:
                checkpoint = {"model": model.state_dict(), "config": config, "step": step}
                torch.save(checkpoint, out / "checkpoints" / "last.pt")
                metrics = evaluate(model, validation_rows, device, config["threshold"], validation_kinds, config["validation_images"])
                mixed = metrics["mixed"]["mean"]
                score = mixed["iou"] - 0.5 * mixed["ink_damage"]
                record = {"step": step, "validation": metrics, "selection_score": score}
                (out / f"validation_{step:05d}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
                log.write(json.dumps({"step": step, "validation_mixed": mixed, "selection_score": score}) + "\n")
                if score > best_score:
                    best_score = score
                    torch.save(checkpoint, out / "checkpoints" / "best.pt")
                print(json.dumps({"step": step, "validation_mixed": mixed, "best_score": best_score}), flush=True)
            if step == config["steps"]:
                break
    checkpoint = torch.load(out / "checkpoints" / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    sweep = {str(threshold): evaluate(model, validation_rows[:128], device, threshold, ("mixed", "fade"), 128)
             for threshold in (0.5, 0.7, 0.9)}
    (out / "threshold_sweep.json").write_text(json.dumps(sweep, indent=2), encoding="utf-8")
    final_metrics = evaluate(model, validation_rows, device, config["threshold"], validation_kinds, config["validation_images"])
    (out / "final_validation.json").write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")
    with gzip.open(config["real_features"], "rt", encoding="utf-8", newline="") as stream:
        real_rows = list(csv.DictReader(stream))
    real_rows = sorted(real_rows, key=lambda row: -float(row["dirt_score"]))[:config["real_outputs"]]
    save_real_outputs(model, real_rows, out, device, config["threshold"])
    (out / "completion.json").write_text(json.dumps({
        "status": "ok", "step": config["steps"], "best_step": checkpoint["step"], "best_score": best_score,
        "train_rows": len(train_rows), "validation_rows": len(validation_rows), "elapsed_seconds": time.time() - started,
        "resumed_from": config.get("resume"),
        "checkpoint_sha256": hashlib.sha256((out / "checkpoints" / "best.pt").read_bytes()).hexdigest(),
    }, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ok", "out": str(out), "best_step": checkpoint["step"]}), flush=True)


def smoke():
    model = RestoreNet((8, 16, 32, 64))
    fields = torch.rand(2, 3, 64, 64)
    source, target, mask = torch.rand(2, 1, 64, 64), torch.rand(2, 1, 64, 64), torch.zeros(2, 1, 64, 64)
    mask[:, :, 20:30, 20:30] = 1
    defect, delta = model(fields)
    loss, _ = loss_function(defect, delta, source, target, mask)
    loss.backward()
    if not torch.isfinite(loss) or model.out.weight.grad is None:
        raise RuntimeError("RestoreNet smoke failed")
    print(json.dumps({"status": "ok", "loss": float(loss.detach())}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke()
        return
    if args.config is None:
        parser.error("--config is required unless --smoke is used")
    train(json.loads(args.config.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
