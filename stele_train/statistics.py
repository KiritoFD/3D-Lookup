"""Training-only S1 paper/ink grid. Validate once with both frozen and fresh critics."""

import time
from itertools import product

import numpy as np
import torch

from .calibrate import Critic, anchors, fit_critic, real_set, synth
from .common import ROOT, SEED, dump, read
from .evaluate import gallery
from .glyph_bank import Bank
from .sampler import sample
from .shortcuts import probe, summarize


def objective(a, b):
    return sum(
        weight * abs(a[k] - b[k])
        for k, weight in (
            ("mean", 1),
            ("std", 1),
            ("dark_fraction", 0.7),
            ("white_fraction", 1),
            ("mean_abs_dx", 3),
        )
    )


def main():
    torch.set_num_threads(2)
    start = time.monotonic()
    out = ROOT / "p2"
    sampler = read(out / "sampler_versions.json")["states"][-1]
    bank = Bank()
    a = real_set(bank, "train", False, 1024)
    ref = summarize(a)
    common = anchors(bank, "stat_search", 64)
    params = sample(sampler, np.random.default_rng(SEED + 300), len(common))[0]
    grid = []
    for ink, black, gamma in product(
        [2.8, 3.4, 4.0], [0.015, 0.04, 0.08], [0.95, 1.18, 1.5]
    ):
        choice = {"ink": ink, "black": black, "gamma": gamma}
        stats = summarize(synth(common, [{**p, **choice} for p in params]))
        grid.append({"recipe": choice, "score": objective(stats, ref), "train": stats})
    chosen = min(grid, key=lambda row: row["score"])["recipe"]
    print("recipe", chosen, flush=True)

    def generate(name, count, seed):
        common = anchors(bank, name, count)
        params = sample(sampler, np.random.default_rng(seed), count)[0]
        return synth(common, params), synth(common, [{**p, **chosen} for p in params])

    _, train = generate("stat_critic", 256, SEED + 303)
    fresh = fit_critic(a, train, "full", 500, SEED + 304)
    judge = Critic()
    judge.load_state_dict(
        torch.load(out / "D_val.pt", map_location="cpu", weights_only=True)
    )
    judge.eval().requires_grad_(False)
    real = real_set(bank, "val", False, 128)
    old, candidate = generate("stat_val", 128, SEED + 301)
    result = {
        "train_target": ref,
        "grid": grid,
        "best": chosen,
        "real": summarize(real),
        "before": summarize(old),
        "after": summarize(candidate),
        "frozen_before": probe(judge, real, old),
        "frozen_after": probe(judge, real, candidate),
        "fresh_after": probe(fresh, real, candidate),
        "accepted": False,
        "seconds": time.monotonic() - start,
    }
    dump(out / "S1.json", result)
    gallery(
        out / "S1.png",
        ["held-out real", "Cr", "S1 fixed tone"],
        [
            (str(i), [v[i, 0].numpy() for v in (real, old, candidate)])
            for i in range(12)
        ],
        176,
    )
    print({k: v for k, v in result.items() if k != "grid"}, flush=True)


if __name__ == "__main__":
    main()
