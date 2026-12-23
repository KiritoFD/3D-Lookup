"""CPU clean-domain shortcut audit and Cr calibration with independent validation."""

import argparse
import time

import cv2
import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

from .common import ROOT, SEED, dump, key
from .evaluate import gallery
from .geometry import scene
from .glyph_bank import Bank
from .rubbing_cpu import nuisance, render, view_recipe
from .sampler import fit, prior, sample


def conv(a, b):
    return nn.Sequential(
        nn.utils.parametrizations.spectral_norm(nn.Conv2d(a, b, 3, 2, 1)),
        nn.GroupNorm(4, b),
        nn.SiLU(),
    )


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            conv(1, 16), conv(16, 32), conv(32, 48), nn.Conv2d(48, 1, 1)
        )
        self.global_net = nn.Sequential(
            conv(1, 16),
            conv(16, 32),
            conv(32, 64),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, x):
        low = F.avg_pool2d(x, 2)
        return (
            self.local(x).mean((1, 2, 3))
            + self.local(low).mean((1, 2, 3))
            + self.global_net(low).flatten()
        ) / 3


class Severity(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            conv(1, 32),
            conv(32, 64),
            conv(64, 128),
            conv(128, 256),
            conv(256, 256),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 4),
        )

    def forward(self, x):
        return self.net(x)

    @torch.no_grad()
    def classify(self, x, threshold=0.65):
        score, label = self(x).softmax(1).max(1)
        return label.masked_fill(score < threshold, 4)


def auc(real, fake):
    n, m = len(real), len(fake)
    ranks = rankdata(np.concatenate((real, fake)))
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * m))


def features(x, kind):
    if kind == "patch":
        return x[..., 16:48, 16:48]
    if kind == "edge":
        return F.max_pool2d(x, 3, 1, 1) + F.max_pool2d(-x, 3, 1, 1)
    return x


def fit_critic(real, fake, kind, steps, seed):
    torch.manual_seed(seed)
    d = Critic()
    opt = torch.optim.AdamW(d.parameters(), lr=1e-4, betas=(0.5, 0.99))
    real, fake = features(real, kind), features(fake, kind)
    for _ in range(steps):
        x = torch.cat([pool[torch.randint(len(pool), (8,))] for pool in (real, fake)])
        x = (x + torch.randn_like(x) * 0.012).clamp(0, 1)
        if torch.rand(()) < 0.5:
            x = x.flip(3)
        pos, neg = d(x).chunk(2)
        loss = F.softplus(-pos).mean() + F.softplus(neg).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    d.eval().requires_grad_(False)
    return d


@torch.no_grad()
def predict(d, x, kind="full"):
    return torch.cat([d(features(b, kind)) for b in x.split(64)]).cpu().numpy()


def anchors(bank, namespace, n, background=False):
    out = []
    for i in range(n):
        # Only train-volume proxy masks are allowed in synthetic calibration.
        s = scene(
            bank,
            f"{namespace}/{i}",
            128,
            mode="clean",
            background=background,
            kind="proxy" if i % 4 else "ttf",
        )
        meta = s["meta"]
        result = render(s["Hd"], meta)
        out.append((meta, result["contact"]))
    return out


def scan(a):
    return cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA)


def synth(sets, parameters):
    outputs = []
    for (meta, contact), theta in zip(sets, parameters, strict=True):
        recipe = view_recipe(meta, override=theta)
        par, m, sheet, _fade, _ = nuisance(recipe, 128)
        mass = cv2.GaussianBlur(m * contact, (3, 3), 0.7)
        raw = par["black"] + (sheet - par["black"]) * np.exp(-mass) + par["stain"]
        raw = cv2.GaussianBlur(raw, (13, 13), max(0.01, par["psf"]))
        outputs.append(scan(raw.clip(0, 1) ** par["gamma"]))
    return (
        torch.from_numpy(np.stack(outputs)).float()[:, None].mul(255).round().div(255)
    )


def real_set(bank, split, background, n):
    records, x = bank.real()
    kind = "background" if background else "intact"
    indices = sorted(
        [i for i, v in enumerate(records) if v["split"] == split and v["kind"] == kind],
        key=lambda i: key("critic", i),
    )[:n]
    return (
        torch.from_numpy(np.stack([scan(x[i, 0]) for i in indices]))[:, None].float()
        / 255
    )


def audit(steps=500, particles=384, rounds=2):
    start = time.monotonic()
    torch.set_num_threads(2)
    out = ROOT / "p2"
    out.mkdir(exist_ok=True, parents=True)
    bank = Bank()
    rng = np.random.default_rng(SEED)
    state = prior("Cr")
    snapshots = [state]
    logs = []
    audit_rows = {}
    train = anchors(bank, "d_train", 256)
    hold = anchors(bank, "d_val", 128)
    real = real_set(bank, "train", False, 1024)
    held = real_set(bank, "val", False, 256)
    init = synth(train, sample(state, rng, len(train))[0])
    fixed = synth(hold, sample(state, np.random.default_rng(41), len(hold))[0])
    for i, kind in enumerate(("full", "patch", "edge", "background")):
        rt, rv, ft, fv = real, held, init, fixed
        if kind == "background":
            rt, rv = (
                real_set(bank, "train", True, 512),
                real_set(bank, "val", True, 128),
            )
            ft = synth(anchors(bank, "bg_train", 120, True), sample(state, rng, 120)[0])
            fv = synth(anchors(bank, "bg_val", 48, True), sample(state, rng, 48)[0])
        d = fit_critic(rt, ft, kind, steps, SEED + i)
        a = predict(d, rv, kind)
        b = predict(d, fv, kind)
        audit_rows[kind] = {
            "real": len(rv),
            "fake": len(fv),
            "auc": auc(a, b),
            "steps": steps,
            "mean_real": float(a.mean()),
            "mean_fake": float(b.mean()),
        }
        print(kind, audit_rows[kind], flush=True)
        if kind == "full":
            judge = d
            torch.save(judge.state_dict(), out / "D_val.pt")
        dump(out / "critic_audit.json", audit_rows)
    for iteration in range(rounds):
        fake = synth(train, sample(state, rng, len(train))[0])
        d = fit_critic(real, fake, "full", steps, SEED + 100 + iteration)
        common = anchors(bank, f"score/{iteration}", 8)
        params, z = sample(state, rng, particles)
        scores = []
        for i in range(0, particles, 16):
            batch = params[i : i + 16]
            x = synth(common * len(batch), [theta for theta in batch for _ in common])
            scores.append(predict(d, x).reshape(len(batch), -1))
        logits = np.concatenate(scores, axis=0)
        updated, stat = fit(state, z, logits)
        np.savez(out / f"round_{iteration}.npz", z=z, logits=logits)
        logs.append(stat)
        snapshots.append(updated)
        state = updated
        dump(
            out / "sampler_versions.json",
            {"states": snapshots, "updates": logs, "approved": False},
        )
        print(iteration, stat, flush=True)
        if stat["rollback"]:
            break
    after = synth(hold, sample(state, np.random.default_rng(41), len(hold))[0])
    ref = predict(judge, held)
    after_auc = auc(ref, predict(judge, after))
    clean_pass = (
        all(row["auc"] <= 0.85 for row in audit_rows.values()) and after_auc <= 0.85
    )
    report = {
        "initial": audit_rows,
        "after_auc": after_auc,
        "alarm": not clean_pass,
        "calibrated_block": "Cr",
        "cg_approved": False,
        "reason": "human blind review and severity labels pending",
        "seconds": time.monotonic() - start,
        "prior_locked": "G clean, tau and temperature fixed per common scene",
        "steps_per_critic": steps,
        "particles": particles,
        "rounds": len(logs),
    }
    dump(out / "critic_audit.json", report)
    fields = []
    answers = []
    for i in range(16):
        order = rng.permutation(3)
        panels = (held[i, 0].numpy(), fixed[i, 0].numpy(), after[i, 0].numpy())
        fields.append((str(i + 1), [panels[j] for j in order]))
        answers.append(order.tolist())
    gallery(out / "blind_gallery.png", ["A", "B", "C"], fields, 144)
    dump(
        out / "blind_key.json",
        {"methods": ["real", "wide", "candidate"], "order": answers},
    )
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--particles", type=int, default=384)
    p.add_argument("--rounds", type=int, default=2)
    args = p.parse_args()
    audit(args.steps, args.particles, args.rounds)
