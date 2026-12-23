"""Isolated GPU2 calibration using actual SimKai plates, FPHDR train crops and R1s."""

import gc
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from stele_train.common import dump, read
from stele_train.geometry import scene
from stele_train.kai_bank import KaiBank
from stele_train.real_full_bank import RealFullBank
from stele_train.rubbing_torch import Renderer
from stele_train.run_v71_64h import ImageCritic
from stele_train.train_pair import synthetic, unique_count
from stele_train.yd_net import YDNet, pair_loss, real_obs_loss


def check_operator(raw):
    refs = []
    for fast in (False, True):
        model = Renderer(fast=fast, chunk=128).cuda()
        x = raw.clone().requires_grad_()
        gap = model.gap(x, 256, (7, 21))
        g = torch.autograd.grad(gap, x, torch.sin(x) + 0.5)[0]
        refs.append((gap.detach(), g))
    stats = {}
    for i, key in enumerate(("gap", "gradient")):
        d = (refs[0][i] - refs[1][i]).abs()
        stats[key] = [
            d.max().item(),
            d.mean().item(),
            float(d.norm() / refs[0][i].norm()),
        ]
    print("R1s", stats, flush=True)
    assert stats["gap"][0] < 5e-5 and stats["gradient"][2] < 0.005
    return stats


def bench(mode, b, fast, template, metas, rb, cr, iterations):
    gpu = torch.device("cuda")
    torch.manual_seed(19)
    r = Renderer(fast=fast, chunk=128).cuda()
    critic = mode == "critic"
    model = ImageCritic() if critic else YDNet()
    model = model.to(
        gpu,
        memory_format=torch.channels_last
        if fast and critic
        else torch.contiguous_format,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, fused=True)
    raw = template.repeat((b + len(template) - 1) // len(template), 1, 1, 1)[:b]
    info = (metas * ((b + len(metas) - 1) // len(metas)))[:b]
    if critic:
        examples = rb.sample_parent_batch(
            "train", 28, 64, device=gpu, kinds=("partial", "severe")
        )[2].contiguous()
        # Same sizes as real and synthetic critic training caches.
        train_pool = examples.repeat(128, 1, 1, 1)

    def step(i):
        opt.zero_grad(set_to_none=True)
        if critic:
            x = train_pool[torch.randint(8192, (b,), device=gpu)].contiguous(
                memory_format=torch.channels_last
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).float()
            a, c = logits.chunk(2)
            loss = (
                torch.nn.functional.softplus(-a).mean()
                + torch.nn.functional.softplus(c).mean()
            )
            loss.backward()
        if mode in ("pair", "joint"):
            n = unique_count(b)
            data = synthetic(
                raw[:n],
                info[:n],
                r,
                gpu,
                gpu_nuisance=True,
                fixed_cr=cr,
                scales=(7, 21),
                output_views=b,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(data["image"], data["valid"])
            loss, _ = pair_loss(
                pred,
                -data["target"],
                data["valid"],
                data["spacing"],
                m_eff_gt=data["ink"],
            )
            loss.backward()
        if mode in ("real", "joint"):
            n = b if mode == "real" else b // 2
            x, v, y, w, _, _ = rb.sample_parent_batch(
                "train", 105 + i, n, device=gpu, balanced_kinds=True
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x, v)
            loss, _, _ = real_obs_loss(pred, y, w, r)
            (0.2 * loss).backward()
        gn = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1, error_if_nonfinite=True
        )
        opt.step()
        torch.cuda.synchronize()
        return float(gn)

    times = []
    for i in range(iterations + 1):
        t = time.perf_counter()
        gn = step(i)
        if i:
            times.append(time.perf_counter() - t)
    rate = statistics.mean(times)
    return {
        "mode": mode,
        "batch": b,
        "fast": fast,
        "seconds": round(rate, 4),
        "views_s": round(b * (1.5 if mode == "joint" else 1.0) / rate, 1),
        "p95": round(float(np.percentile(times, 95)), 4),
        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "grad": round(gn, 5),
    }


def main():
    assert (
        os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-bc37db7b-8795-2333-5422-daa393defc29"
    )
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.91)
    target = Path("runs/profile.json")
    report = {"measurements": []}
    cr = read("runs/yd_ds_v71_64h/rubbing/accepted.json")
    kai = KaiBank()
    rb = RealFullBank(preload=False)
    samples = [scene(kai, i) for i in range(12)]
    template = torch.from_numpy(np.stack([s["Hd"][64:-64, 64:-64] for s in samples]))[
        :, None
    ].cuda()
    metas = [s["meta"] for s in samples]
    report["numeric"] = check_operator(template[:3])
    report["extremes"] = check_operator(torch.rand_like(template[:2]) * 7 - 3.9)
    for i in range(5):
        rb.sample_parent_batch("train", 105 + i, 36, balanced_kinds=True)
    for mode, batches in [
        ("pair", [16, 64, 72, 80, 88, 96]),
        ("real", [8, 32, 34, 36]),
        ("joint", [16, 64, 68, 72]),
        ("critic", [64, 256, 512, 544]),
    ]:
        for j, b in enumerate(batches):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                rec = bench(mode, b, j != 0, template, metas, rb, cr, 4)
            except torch.cuda.OutOfMemoryError:
                rec = {"mode": mode, "batch": b, "oom": True}
            print(rec, flush=True)
            report["measurements"].append(rec)
            dump(target, report)
            if rec.get("oom") or rec["reserved_gib"] >= 19.6:
                break
    print("profile complete", flush=True)


if __name__ == "__main__":
    main()
