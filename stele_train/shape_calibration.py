"""P2b CPU candidate generator, gated by clean-domain and severity audits."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .calibrate import Severity, fit_critic, predict, scan
from .common import ROOT, SEED, dump, key, read
from .geometry import scene
from .glyph_bank import Bank
from .rubbing_cpu import render
from .sampler import fit, prior, sample


def allow_shape(audit, cr, severity):
    return bool(
        not audit["alarm"]
        and audit["after_auc"] <= 0.85
        and cr["approved"]
        and cr["updates"]
        and all(x["fraction"] >= 0.4 and not x["rollback"] for x in cr["updates"])
        and severity.get("manual")
        and sum(severity["manual"]) >= 300
    )


def balanced(x, y, net, seed):
    rng = np.random.default_rng(seed)

    def classify(a):
        return torch.cat([net.classify(b) for b in a.split(32)]).numpy()

    a, b = classify(x), classify(y)
    pos = []
    neg = []
    for k in (1, 2, 3):
        i, j = np.flatnonzero(a == k), np.flatnonzero(b == k)
        n = min(len(i), len(j))
        if n:
            pos.extend(rng.choice(i, n, replace=False))
            neg.extend(rng.choice(j, n, replace=False))
    if len(pos) < 32:
        raise RuntimeError("insufficient severity overlap for a balanced critic")
    return x[pos], y[neg]


def calibrate(rounds=2, particles=384, steps=500):
    out = ROOT / "p2"
    audit = read(out / "critic_audit.json")
    cr = read(out / "sampler_versions.json")
    if not allow_shape(
        audit,
        cr,
        read(out / "severity.json") if (out / "severity.json").exists() else {},
    ):
        raise RuntimeError(
            "Cg locked: clean audit, reviewed calibration or severity unavailable"
        )
    torch.set_num_threads(2)
    bank = Bank()
    rows, images = bank.real()
    train = [
        i
        for i, r in enumerate(rows)
        if r["split"] == "train" and r["kind"] in ("partial", "severe")
    ]
    rng = np.random.default_rng(SEED)
    ids = rng.choice(train, size=min(2048, len(train)), replace=False)
    real = (
        torch.from_numpy(np.stack([scan(images[i, 0]) for i in ids]))[:, None].float()
        / 255
    )
    severity = Severity()
    severity.load_state_dict(
        torch.load(out / "severity_frozen.pt", map_location="cpu", weights_only=True)
    )
    severity.eval().requires_grad_(False)
    fixed = cr["states"][-1]
    state = prior("Cg")
    history = []

    def view(job):
        scene_id, shape, depth = job
        x = scene(
            bank,
            scene_id,
            128,
            mode="spall",
            background=False,
            overrides={**shape, "depth": depth},
        )
        rub = sample(fixed, np.random.default_rng(key("Cr", scene_id)), 1)[0][0]
        image = render(x["Hd"], x["meta"], override=rub)["I"]
        return scan(image)

    def tensor(ex, jobs):
        return (
            torch.from_numpy(np.stack(list(ex.map(view, jobs))))[:, None]
            .mul(255)
            .round()
            / 255
        )

    with ThreadPoolExecutor(4) as ex:
        for it in range(rounds):
            shapes = sample(state, rng, 512)[0]
            depths = (0.15, 0.5, 1.15, 2.0)
            fake = tensor(
                ex,
                [
                    (f"cg-train/{it}/{i}", a, depths[i % 4])
                    for i, a in enumerate(shapes)
                ],
            )
            pos, neg = balanced(real, fake, severity, SEED + it)
            d = fit_critic(pos, neg, "full", steps, SEED + it)
            theta, z = sample(state, rng, particles)
            # Every particle receives identical glyphs, base, depth quota and observation seeds.
            jobs = [
                (f"cg-score/{it}/{j // 4}", a, depths[j % 4])
                for a in theta
                for j in range(8)
            ]
            block = tensor(ex, jobs)
            logits = predict(d, block).reshape(particles, 8)
            updated, record = fit(state, z, logits)
            labels = torch.cat([severity.classify(b) for b in block.split(32)]).numpy()
            depth_vector = np.tile(depths, particles * 2)
            hist = {
                str(k): np.histogram(
                    depth_vector[labels == k], [0, 0.3, 0.75, 1.5, 2.5]
                )[0].tolist()
                for k in range(5)
            }
            history.append(
                {
                    "round": it,
                    "ess": record,
                    "state": updated,
                    "depths": depths,
                    "quota_per_depth": particles * 2,
                    "severity_depth_counts": hist,
                    "matched": len(pos),
                }
            )
            np.savez(out / f"cg_{it}.npz", z=z, logits=logits)
            dump(out / "locked_prior_audit.json", history)
            if record["rollback"]:
                break
            state = updated
    dump(out / "Cg_candidate.json", {"state": state, "approved": False})
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--particles", type=int, default=384)
    args = parser.parse_args()
    print(calibrate(particles=args.particles, steps=args.steps))
