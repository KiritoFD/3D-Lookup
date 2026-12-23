"""Pretrain on synthetic counterfactuals, then calibrate on reviewed real crops."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .calibrate import Severity, scan
from .common import ROOT, SEED, dump
from .geometry import scene
from .glyph_bank import Bank
from .rubbing_cpu import render

LABELS = ("intact", "partial", "severe", "illegible", "unknown")


def reviewed(bank, path):
    rows, images = bank.real()
    samples = {}
    with Path(path).open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            label = row["manual_severity"]
            if (
                row["accept"] != "1"
                or not label
                or label == "unknown"
                or row["proxy"] == "background"
            ):
                continue
            i = int(row["index"])
            if (
                i in samples
                or not 0 <= i < len(rows)
                or rows[i]["split"] != "train"
                or rows[i]["page"] != row["page"]
                or label not in LABELS
            ):
                raise ValueError(f"bad review {i}")
            samples[i] = LABELS.index(label)
    if len(samples) < 300 or set(samples.values()) != set(range(4)):
        raise ValueError("not enough reviewed train crops across all four classes")
    return torch.tensor(np.stack([scan(images[i, 0]) for i in samples]))[
        :, None
    ].float() / 255, torch.tensor(list(samples.values()))


def proxy(bank, i):
    data = scene(
        bank,
        f"severity/{i}",
        128,
        mode=("clean", "ink_only", "shallow", "spall", "composite")[i % 5],
        background=False,
    )
    meta = data["meta"]
    a, b, size, _ = meta["crop_transform"]
    glyph = data["glyph"][b : b + size, a : a + size]
    # Same nuisance stream except extra loss of ink. This labels visibility only.
    baseline = render(data["H0"], meta, override={"fade": 0.0})["I"]
    damaged = render(data["Hd"], meta)["I"]
    edge = cv2_gradient(glyph)
    change = np.abs(cv2_gradient(baseline) - cv2_gradient(damaged))
    fraction = float(
        (edge * np.clip(change / 0.35, 0, 1)).sum() / max(float(edge.sum()), 1.0)
    )
    return scan(damaged), int(np.digitize(fraction, [0.065, 0.29, 0.65]))


def cv2_gradient(x):
    import cv2

    return cv2.morphologyEx(x, cv2.MORPH_GRADIENT, np.ones((3, 3), "u1"))


def train(steps=500, review=None, examples=1024):
    bank = Bank()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    out = ROOT / "p2"
    out.mkdir(parents=True, exist_ok=True)
    net = Severity()

    def optimize(x, y, n):
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
        for _ in range(n):
            ix = torch.randint(len(x), (16,))
            loss = F.cross_entropy(net(x[ix]), y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return np.bincount(y.numpy(), minlength=4).tolist()

    inputs, labels = zip(*(proxy(bank, i) for i in range(examples)))
    counts = optimize(
        torch.from_numpy(np.stack(inputs))[:, None], torch.tensor(labels), steps
    )
    info = {"synthetic": counts, "manual": None, "steps": steps, "labels": LABELS}
    torch.save(net.state_dict(), out / "severity_proxy.pt")
    if review:
        info["manual"] = optimize(*reviewed(bank, review), steps)
        torch.save(net.eval().state_dict(), out / "severity_frozen.pt")
    dump(out / "severity.json", info)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--review", type=Path)
    p.add_argument("--steps", type=int, default=500)
    args = p.parse_args()
    print(train(args.steps, args.review))
