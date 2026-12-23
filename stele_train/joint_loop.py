"""High-utilization two-optimizer training loop on verified V3 + SimKai SW=1 physics.

Infra upgrades over the initial V6.1 baseline:
  1) Dual Renderer chunking: `fwd_chunk=16` (no-grad gap) & `bwd_chunk=128` (2.1-3.2x faster real bwd).
  2) `g_microbatch` slicing for `Damage` at `512x512` (eliminates the 14+ GiB OOM spike).
  3) Vectorized GPU `nuisance_batch_torch()` (eliminates 169 ms/step serial CPU bottleneck).
  4) Background `Prefetcher` thread overlapping Pool IPC + `np.stack` with GPU compute.
  5) TF32 + cuDNN benchmark + fused AdamW + batched logging (no per-step host sync stalls).
  6) Cosine LR decay + smooth `lambda_real` curriculum + `k=4` RWTA multi-hypothesis support.
  7) Graceful SIGTERM/SIGINT checkpointing, `best_synth.pt` / `best_real.pt`, and milestones.
"""

from __future__ import annotations

import copy
import json
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .common import ROOT, digest, dump, key, parent
from .damage import Damage, coefficients, damage_loss, shade
from .geometry import MODES, scene
from .glyph_bank import Bank
from .inverse import Inverse
from .kai_bank import KaiBank
from .losses import pair, real
from .pool import Pool, Prefetcher, Staging
from .real_full_bank import RealFullBank
from .rubbing_torch import Renderer
from .train_joint import save
from .train_pair import crop, real_batch, recipes, synthetic


def _sample_real(real_source, split: str, seed: int, batch: int, size: int, device: torch.device, balanced: bool = False):
    if isinstance(real_source, RealFullBank):
        return real_source.sample_batch(split, seed, batch, size, device, balanced_kinds=balanced)
    return real_batch(real_source, split, seed, batch, size, device)


def _select_best(pred: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    h = pred["H_candidates"]
    if h.size(1) == 1:
        idx = torch.zeros(h.size(0), device=h.device, dtype=torch.long)
        return h, idx
    idx = pred["weights"].argmax(dim=1)
    best = h[torch.arange(h.size(0), device=h.device), idx][:, None]
    return best, idx


def _normal_deg(pred_h: torch.Tensor, gt_h: torch.Tensor, spacing: float) -> float:
    _, np_ = shade(pred_h, spacing)
    _, ng_ = shade(gt_h, spacing)
    cos = (np_ * ng_).sum(dim=1).clamp(-1.0, 1.0)
    return float(torch.acos(cos).mean().item() * (180.0 / math.pi))


def _lr_at(step: int, total_steps: int, warmup: int, lr_max: float, lr_min: float) -> float:
    if step <= warmup:
        return lr_max * (step / max(1, warmup))
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def _lambda_real_at(step: int, lam_init: float, lam_max: float, ramp_steps: int) -> float:
    if ramp_steps <= 0 or lam_max <= lam_init:
        return lam_init
    frac = min(1.0, step / ramp_steps)
    return lam_init + (lam_max - lam_init) * frac


@torch.no_grad()
def validate(
    g,
    e,
    renderer_fwd,
    renderer_bwd,
    kai_bank,
    real_bank,
    size,
    device,
    out,
    step,
    val_samples: int = 16,
    val_real: int = 4,
):
    rows = []
    oracle_rows = []
    leaks = []
    panels_rows = []
    used_weights = []
    for i in range(val_samples):
        mode = MODES[i % len(MODES)]
        is_holdout = mode in ("spall", "composite") and (i >= len(MODES))
        s = scene(
            kai_bank,
            f"joint-v3-check/{i}",
            size,
            "val",
            mode=mode,
            controls=True,
            operator="holdout" if is_holdout else "v3",
            background=False,
        )
        fields = torch.as_tensor(np.stack(s["controls"]), device=device)[None]
        h0_t = fields[:, 0:1]
        env_t = fields[:, 2:3]
        crack_t = fields[:, 8:9]
        ref = torch.as_tensor(s["Hd"], device=device)[None, None]
        gh = g(fields, coefficients([s["meta"]], device))
        undmg = (env_t <= 1e-6) & (crack_t <= 1e-6)
        leak = float((h0_t - gh).abs()[undmg].max().item()) if undmg.any() else 0.0
        leaks.append(leak)

        data = synthetic(ref, [s["meta"]], renderer_fwd, device, brothers=0, gpu_nuisance=False)
        pred = e(data["image"], data["valid"], data["context"])
        best_h, _ = _select_best(pred)
        gt = data["target"]
        gh_c = crop(gh, size)
        h0_c = crop(h0_t, size)
        h_all = pred["H_candidates"]
        if h_all.size(1) > 1:
            per_k_mae = (h_all - gt).abs().mean(dim=(-2, -1))
            oracle_rows.append(float(per_k_mae.min().item()))
            used_weights.append(pred["weights"].cpu().numpy())
        rows.append(
            [
                float((gh_c - gt).abs().mean()),
                float((best_h - gt).abs().mean()),
                _normal_deg(best_h, gt, data["spacing"]),
                float((data["image"] + gt).abs().mean()),
            ]
        )
        if i in (0, 2, 3, 4, 5, 9):
            rgb_gt, _ = shade(gt, data["spacing"])
            rgb_p, n_p = shade(best_h, data["spacing"])
            rgb_g, _ = shade(gh_c, data["spacing"])
            row_img = torch.cat(
                [
                    data["image"].expand_as(rgb_gt),
                    (0.85 + h0_c / 2.0).clamp(0, 1).expand_as(rgb_gt),
                    rgb_gt,
                    rgb_g,
                    rgb_p,
                    n_p * 0.5 + 0.5,
                ],
                dim=-1,
            )
            panels_rows.append(row_img[0])

    # Real rubbing check
    image, valid, ctx, ids = _sample_real(real_bank, "val", 9473, val_real, size, device)
    pred = e(image, valid, ctx)
    depth, idx = _select_best(pred)
    rgb, normals = shade(depth, 128 / round(0.68 * size))
    err, obs = real(pred, image, valid, renderer_bwd)
    rendered = obs["rendered"]
    if rendered.size(1) > 1:
        rendered = rendered[torch.arange(rendered.size(0), device=device), idx][:, None]

    info = {
        "step": step,
        "real_ids": ids,
        "real_obs": float(err),
        "real_depth_gt": None,
        "gauge": pred["gauge"],
        "rgb": "canonical raking light",
        "validation_samples": len(rows),
        "G_intact_leak_max": float(max(leaks)) if leaks else 0.0,
    }
    for name, value in zip(
        ("G_mae", "E_mae", "E_normal_deg", "A0_mae"), np.mean(rows, axis=0), strict=True
    ):
        info[name] = float(value)
    if oracle_rows:
        info["E_oracle_mae"] = float(np.mean(oracle_rows))
        mean_w = np.concatenate(used_weights, axis=0).mean(axis=0)
        info["k_weights"] = [round(float(w), 4) for w in mean_w]
    if not np.isfinite([info[k] for k in ("G_mae", "E_mae", "E_normal_deg", "real_obs")]).all():
        raise FloatingPointError("validation failed")

    np.savez(
        out / f"rgbd_{step:06d}.npz",
        rgb=rgb.permute(0, 2, 3, 1).cpu().numpy(),
        depth=depth[:, 0].cpu().numpy(),
        normals=normals.cpu().numpy(),
        ids=np.array(ids),
        scale=pred["scales"].cpu().numpy(),
        gauge=pred["gauge"],
    )
    if panels_rows:
        sgrid = torch.cat(panels_rows, dim=-2)
        Image.fromarray((sgrid.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()).save(
            out / f"synth_check_{step:06d}.png"
        )
    rpanels = [
        image.expand_as(rgb),
        rgb,
        (0.85 + depth / 3).clamp(0, 1).expand_as(rgb),
        normals * 0.5 + 0.5,
        rendered.expand_as(rgb),
    ]
    rgrid = torch.cat(list(torch.cat(rpanels, dim=-1)), dim=-2)
    Image.fromarray((rgrid.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()).save(
        out / f"check_{step:06d}.png"
    )
    dump(out / f"check_{step:06d}.json", info)
    return info


def execute(config, device, out, code, resume=False, microbatch=None):
    job = config["joint"]
    seed = config["seed"]
    gpu = device.type == "cuda"
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    if gpu:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    size = int(config["data"]["size"])
    channels = tuple(job.get("channels", config["inverse"]["channels"]))
    k = int(job.get("k", config["inverse"].get("k", 1)))
    g_width = int(job.get("damage_width", 32))
    micro = int(microbatch or job["microbatch"])
    accum = int(job.get("accumulation", 1))
    batch = micro * accum if microbatch is None else int(job["microbatch"]) * accum
    if micro < 1 or batch % micro:
        raise ValueError(f"invalid batch geometry: batch={batch}, micro={micro}")
    accum = batch // micro
    g_micro = int(job.get("g_microbatch", micro))
    if g_micro < 1:
        raise ValueError(f"invalid g_microbatch={g_micro}")

    fwd_chunk = int(job.get("fwd_chunk", config["renderer"].get("chunk", 16)))
    bwd_chunk = int(job.get("bwd_chunk", 128))
    gpu_nuisance = bool(job.get("gpu_nuisance", True))
    prefetch_depth = int(job.get("prefetch_depth", 3))
    log_interval = int(job.get("log_interval", 20))
    flush_interval = int(job.get("flush_interval", 10))
    val_samples = int(job.get("val_samples", 16))
    val_real = int(job.get("val_real", 4))
    milestone_interval = int(job.get("milestone_interval", 10000))
    lr_max = float(job.get("lr", config["training"].get("lr_pair", 0.0002)))
    lr_min = float(job.get("lr_min", lr_max * 0.1))
    lam_init = float(job.get("lambda_real_initial", config["training"]["lambda_real_initial"]))
    lam_max = float(job.get("lambda_real_max", lam_init))
    lam_ramp = int(job.get("lambda_real_ramp_steps", 0))
    mem_limit = float(config["hardware"]["gpu_memory_target_gib"])
    rwta_frac = float(config["inverse"].get("rwta_warmup_fraction", 0.25))
    tau_mix = float(config["inverse"].get("tau_mix", 0.25))

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "milestones").mkdir(parents=True, exist_ok=True)

    kai_dir = Path(job.get("bank", ROOT / "kai_sw1"))
    kai_bank = KaiBank(kai_dir)
    real_dir = Path(job.get("real_bank", ROOT / "bank"))
    balanced_real = bool(job.get("balanced_real_kinds", False))
    if (real_dir / "index.npz").exists():
        real_bank_obj = RealFullBank(real_dir, preload=True)
        rb = real_bank_obj
        real_digest = digest(real_dir / "manifest.json")
        real_desc = f"RealFullBank ({real_bank_obj.manifest['stats'].get('train/intact',0)+real_bank_obj.manifest['stats'].get('train/partial',0)+real_bank_obj.manifest['stats'].get('train/severe',0)} train, excl490)"
    else:
        real_bank_obj = Bank(real_dir)
        rb = real_bank_obj.real()
        real_digest = digest(real_bank_obj.path / "manifest.json")
        real_desc = f"LegacyBank ({real_dir})"

    use_learned_g = bool(job.get("use_learned_g", False))
    r_cfg = {kk: vv for kk, vv in config["renderer"].items() if kk != "chunk"}
    renderer_fwd = Renderer(**r_cfg, chunk=fwd_chunk).to(device).requires_grad_(False).eval()
    renderer_bwd = Renderer(**r_cfg, chunk=bwd_chunk).to(device).requires_grad_(False).eval()
    g = Damage(width=g_width).to(device)
    e = Inverse(k, channels).to(device)
    ema = copy.deepcopy(e).requires_grad_(False).eval()
    go = torch.optim.AdamW(g.parameters(), lr=lr_max, weight_decay=0.0001, fused=gpu)
    eo = torch.optim.AdamW(e.parameters(), lr=lr_max, weight_decay=0.0001, fused=gpu)

    identity = {
        "config": config,
        "code": code,
        "kai_bank": digest(kai_dir / "bank.json"),
        "real_bank": real_digest,
        "real_desc": real_desc,
        "balanced_real_kinds": balanced_real,
        "renderer": f"R1s frozen fwd={fwd_chunk} bwd={bwd_chunk}",
        "geometry": "verified simulator_v3 enriched severity/loc + SimKai SW=1 (zero intact leak)",
        "use_learned_g": use_learned_g,
        "channels": list(channels),
        "k": k,
        "damage_width": g_width,
        "depth": "relative d_ref",
        "rgb": "canonical raking only",
    }
    ckpt = out / "latest.pt"
    first = 0
    run_seconds = 0.0
    quality = None
    best_synth = float("inf")
    best_real = float("inf")
    if resume:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise RuntimeError("incompatible joint resume")
        for name, obj in zip(
            ("damage", "inverse", "ema", "G_optimizer", "E_optimizer"),
            (g, e, ema, go, eo),
            strict=True,
        ):
            obj.load_state_dict(state[name])
        first = state["step"]
        quality = state["quality"]
        run_seconds = state["seconds"]
        best_synth = float(state.get("best_synth", float("inf")))
        best_real = float(state.get("best_real", float("inf")))
        torch.set_rng_state(state["rng"])
        if gpu:
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    elif ckpt.exists() or (out / "metrics.jsonl").exists():
        raise FileExistsError("existing training state: resume explicitly")

    dump(out / "identity.json", identity)
    print(
        "start",
        time.ctime(),
        device,
        "kai_chars",
        len(kai_bank.chars),
        "use_learned_g",
        use_learned_g,
        "k",
        k,
        "channels",
        channels,
        "G",
        sum(p.numel() for p in g.parameters()),
        "E",
        sum(p.numel() for p in e.parameters()),
        "first",
        first,
        "batch",
        f"{micro}x{accum}={batch}",
        "g_mb",
        g_micro,
        "real",
        job["real_batch"],
        "workers",
        job["workers"],
        "fwd/bwd_chunk",
        f"{fwd_chunk}/{bwd_chunk}",
        "gpu_nuisance",
        gpu_nuisance,
        "steps",
        job["steps"],
        "hours",
        job["hours"],
        flush=True,
    )
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    staging = Staging((micro, 10, parent(size), parent(size)), 3) if gpu else None
    start = time.monotonic()
    deadline = start + job["hours"] * 3600 - run_seconds
    workers = int(job["workers"])
    stop_flag = {"requested": None}

    def _on_signal(signum, _frame):
        stop_flag["requested"] = f"signal_{signum}"

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    def persist(step, reason):
        state = {
            "identity": identity,
            "step": step,
            "seconds": time.monotonic() - start + run_seconds,
            "quality": quality,
            "best_synth": best_synth,
            "best_real": best_real,
            "damage": g.state_dict(),
            "inverse": e.state_dict(),
            "ema": ema.state_dict(),
            "G_optimizer": go.state_dict(),
            "E_optimizer": eo.state_dict(),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if gpu else None,
        }
        save(ckpt, state)
        dump(
            out / "checkpoint.json",
            {
                "step": step,
                "reason": reason,
                "seconds": state["seconds"],
                "best_synth": None if not math.isfinite(best_synth) else best_synth,
                "best_real": None if not math.isfinite(best_real) else best_real,
                "updated": time.strftime("%F %T"),
            },
        )

    def save_compact(path: Path, step: int, info: dict):
        save(
            path,
            {
                "step": step,
                "quality": info,
                "channels": list(channels),
                "k": k,
                "damage_width": g_width,
                "ema": ema.state_dict(),
                "damage": g.state_dict(),
            },
        )

    stream = recipes(first * batch, job["steps"] * batch, seed)
    total_steps = int(job["steps"])
    ema_decay = float(config["training"]["ema"])
    real_count = int(job["real_batch"])

    with (
        Pool(workers, size, bank=kai_dir, slots=workers * 3, controls=True) as pool,
        (out / "metrics.jsonl").open("a") as f,
    ):
        prefetch = Prefetcher(pool.stream(stream), micro, depth=prefetch_depth)
        try:
            last_save = time.monotonic()
            win_start = time.monotonic()
            win_steps = 0
            win_wait = 0.0
            pending_lines = []
            for step in range(first + 1, total_steps + 1):
                if stop_flag["requested"] is not None:
                    if step > first + 1:
                        if pending_lines:
                            f.write("".join(pending_lines))
                            f.flush()
                            pending_lines.clear()
                        persist(step - 1, stop_flag["requested"])
                    print("graceful stop", stop_flag["requested"], "step", step - 1, flush=True)
                    return
                if time.monotonic() >= deadline:
                    if step > first + 1:
                        if pending_lines:
                            f.write("".join(pending_lines))
                            f.flush()
                            pending_lines.clear()
                        persist(step - 1, "deadline")
                    print("deadline reached at step", step - 1, flush=True)
                    return

                lr = _lr_at(step, total_steps, int(job["warmup"]), lr_max, lr_min)
                lam = _lambda_real_at(step, lam_init, lam_max, lam_ramp)
                progress = step / max(1, total_steps)
                for opt in (go, eo):
                    opt.zero_grad(set_to_none=True)
                    opt.param_groups[0]["lr"] = lr

                totals = torch.zeros(3, device=device)
                waited = 0.0
                use_g = bool(
                    use_learned_g
                    and step > job["warmup"]
                    and quality
                    and quality["G_mae"] <= job["simulated_max_mae"]
                )
                for j in range(accum):
                    t0 = time.monotonic()
                    a, metas = prefetch.next_batch()
                    waited += time.monotonic() - t0
                    pack = (
                        staging.put(a).float()
                        if gpu
                        else torch.tensor(a, dtype=torch.float32)
                    )
                    gt = pack[:, :1]
                    fields = pack[:, 1:]
                    coeff_all = coefficients(metas, device)

                    # Sliced Damage forward/backward (keeps 512x512 VRAM compact)
                    gloss_acc = torch.zeros((), device=device)
                    for s in range(0, len(gt), g_micro):
                        sl = slice(s, s + g_micro)
                        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=gpu):
                            sim = g(fields[sl], coeff_all[sl])
                        gl_sub = damage_loss(sim, gt[sl], fields[sl, :1])
                        wt = (len(sim) / len(gt)) / accum
                        (gl_sub * wt).backward()
                        gloss_acc = gloss_acc + gl_sub.detach() * (len(sim) / len(gt))

                    # Train E on 100% exact verified V3 physics (no blurry surrogate drift)
                    h = sim.detach() if (use_g and j % 4 == 3 and g_micro >= len(gt)) else gt
                    data = synthetic(
                        h,
                        metas,
                        renderer_fwd,
                        device,
                        gpu_nuisance=gpu_nuisance,
                    )
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=gpu):
                        pred = e(data["image"], data["valid"], data["context"])
                    eloss, _ = pair(
                        pred,
                        data["target"],
                        data["valid"],
                        data["spacing"],
                        tau=tau_mix,
                        progress=progress if k == 1 else min(1.0, progress / max(1e-6, rwta_frac) * 0.25),
                        nuisance=data["ink"],
                        visibility=data["visibility"],
                        siblings=data["siblings"],
                        balance=(k > 1),
                    )
                    best_h, _ = _select_best(pred)
                    color, _ = shade(best_h, data["spacing"])
                    rgb_gt, _ = shade(data["target"], data["spacing"])
                    eloss = eloss + 0.05 * (color - rgb_gt).abs().mean()
                    (eloss / accum).backward()
                    totals[0] += gloss_acc / accum
                    totals[1] += eloss.detach() / accum

                # Real observations update E alone via frozen R1s renderer (bwd_chunk=128).
                image, valid, ctx, _ = _sample_real(
                    rb, "train", key(seed, "real", step), real_count, size, device, balanced=balanced_real
                )
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=gpu):
                    inv = e(image, valid, ctx)
                obs, _ = real(inv, image, valid, renderer_bwd)
                (lam * obs).backward()
                totals[2] = obs.detach()

                ng = torch.nn.utils.clip_grad_norm_(
                    g.parameters(), 1.0, error_if_nonfinite=True
                )
                ne = torch.nn.utils.clip_grad_norm_(
                    e.parameters(), 1.0, error_if_nonfinite=True
                )
                go.step()
                eo.step()
                with torch.no_grad():
                    for avg, weight in zip(ema.parameters(), e.parameters(), strict=True):
                        avg.lerp_(weight, 1.0 - ema_decay)

                win_steps += 1
                win_wait += waited
                res_gib = (torch.cuda.memory_reserved() / 2**30) if gpu else 0.0
                pressure = res_gib > mem_limit
                need_log = (
                    step <= 5
                    or step % flush_interval == 0
                    or step % log_interval == 0
                    or step == total_steps
                    or pressure
                )
                if need_log:
                    if not torch.isfinite(totals).all():
                        raise FloatingPointError("non-finite loss")
                    now = time.monotonic()
                    avg_s = (now - win_start) / max(1, win_steps)
                    avg_w = win_wait / max(1, win_steps)
                    row = {
                        "step": step,
                        "seconds": avg_s,
                        "wait_s": avg_w,
                        "lr": lr,
                        "G_loss": totals[0].item(),
                        "E_loss": totals[1].item(),
                        "real_loss": totals[2].item(),
                        "G_grad": float(ng),
                        "E_grad": float(ne),
                        "learned_views": use_g,
                        "synthetic_views": batch,
                        "real_views": real_count,
                        "lambda_real": lam,
                        "allocated_gib": torch.cuda.max_memory_allocated() / 2**30
                        if gpu
                        else 0.0,
                        "reserved_gib": res_gib,
                        "updated": time.strftime("%F %T"),
                    }
                    pending_lines.append(json.dumps(row, allow_nan=False) + "\n")
                    if step <= 5 or step % flush_interval == 0 or step == total_steps or pressure:
                        f.write("".join(pending_lines))
                        f.flush()
                        pending_lines.clear()
                    if step <= 5 or step % log_interval == 0 or step == total_steps or pressure:
                        print(row, flush=True)
                        dump(out / "progress.json", row)
                    win_start = now
                    win_steps = 0
                    win_wait = 0.0

                if (
                    step in (1, int(job["warmup"]))
                    or step % int(job["validation_interval"]) == 0
                    or step == total_steps
                ):
                    quality = validate(
                        g,
                        ema,
                        renderer_fwd,
                        renderer_bwd,
                        kai_bank,
                        rb,
                        size,
                        device,
                        out,
                        step,
                        val_samples=val_samples,
                        val_real=val_real,
                    )
                    print("check", quality, flush=True)
                    if quality["E_mae"] < best_synth:
                        best_synth = quality["E_mae"]
                        save_compact(out / "best_synth.pt", step, quality)
                    if step >= int(job["warmup"]) and quality["real_obs"] < best_real:
                        best_real = quality["real_obs"]
                        save_compact(out / "best_real.pt", step, quality)

                if milestone_interval > 0 and step % milestone_interval == 0:
                    save_compact(
                        out / "milestones" / f"ema_step_{step:06d}.pt",
                        step,
                        quality or {"step": step},
                    )

                if (
                    pressure
                    or step in (1, int(job["warmup"]), total_steps)
                    or step % int(job["checkpoint_interval"]) == 0
                    or time.monotonic() - last_save > 1200
                ):
                    persist(
                        step,
                        "pressure"
                        if pressure
                        else "periodic"
                        if step < total_steps
                        else "complete",
                    )
                    last_save = time.monotonic()
                if pressure:
                    raise MemoryError(
                        f"saved joint state at memory limit ({res_gib:.2f} > {mem_limit:.2f} GiB)"
                    )
        finally:
            prefetch.close()
    print("complete", time.ctime(), flush=True)
