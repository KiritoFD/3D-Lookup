"""Shared optimizer, atomic state and matched synthetic exposure across forks."""

import copy
import json
import time

import numpy as np
import torch

from .common import ROOT, digest, dump, key, parent, read
from .glyph_bank import Bank
from .inverse import Inverse, transfer_b0
from .losses import intervene, pair, real
from .pool import Pool, Staging
from .rubbing_torch import Renderer
from .system import memory
from .train_pair import real_batch, recipes, synthetic


def save(path, state):
    tmp = path.with_suffix(".pending")
    torch.save(state, tmp)
    tmp.replace(path)


def checkpoint(path, model, ema, opt, identity, step, index, prior):
    save(
        path,
        {
            "identity": identity,
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step,
            "next_scene": index,
            "sampler": prior,
            "torch_rng": torch.get_rng_state(),
            "device_rng": torch.cuda.get_rng_state()
            if next(model.parameters()).is_cuda
            else None,
        },
    )


def restore(path, model, ema, opt, identity):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["identity"] != identity:
        raise ValueError("resume config, data or code changed")
    model.load_state_dict(state["model"])
    ema.load_state_dict(state["ema"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    if state["device_rng"] is not None:
        torch.cuda.set_rng_state(state["device_rng"])
    return state["step"], state["next_scene"], state["sampler"]


def step_budget(seconds, measurements):
    if len(measurements) < 200 or min(measurements) <= 0:
        raise ValueError("need >=200 positive steady steps")
    return int(max(0, seconds) * 0.85 / np.median(measurements[-500:]))


def train(
    config, arm, steps, deadline, device, code_hash, resume=False, intervention=False
):
    arms = config["arms"]
    spec = arms[arm]
    tr = config["training"]
    cfg = config["data"]
    size = cfg["size"]
    hw = config["hardware"]
    out = ROOT / spec["stage"] / arm
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "latest.pt"
    if ckpt.exists() and not resume:
        raise FileExistsError("checkpoint exists, use --resume")
    seed = config["seed"]
    torch.manual_seed(seed)
    k = spec.get("k", 1)
    model = Inverse(k, tuple(config["inverse"]["channels"])).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    renderer = (
        Renderer(**{**config["renderer"], "mode": spec["renderer"]})
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    use_real = spec.get("real", False)
    if intervention and not use_real:
        raise ValueError("intervention requires real adaptation")
    lr = tr["lr_real"] if spec["stage"] == "p4" else tr["lr_pair"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    bank = Bank()
    real_data = bank.real() if use_real else None
    state = None
    if spec.get("calibrated"):
        cal = read(ROOT / "p2/sampler_versions.json")
        if cal["approved"] and not read(ROOT / "p2/critic_audit.json")["alarm"]:
            state = {"Cr": cal["states"][-1]}
            if cal.get("Cg") and read(ROOT / "p2/critic_audit.json")["cg_approved"]:
                state["Cg"] = cal["Cg"]
    start = index = 0
    identity = {
        "name": arm,
        "config": config,
        "code": code_hash,
        "bank": digest(bank.path / "manifest.json"),
        "sampler": state,
        "intervention": intervention,
        "steps": steps,
    }
    if resume:
        start, index, state = restore(ckpt, model, ema, opt, identity)
    elif spec.get("parent"):
        source = spec["parent"]
        source_file = ROOT / arms[source]["stage"] / source / "latest.pt"
        saved = torch.load(source_file, map_location="cpu", weights_only=True)
        if (
            saved["identity"]["bank"] != identity["bank"]
            or saved["identity"]["code"] != identity["code"]
            or saved["identity"]["config"] != config
            or saved["identity"]["name"] != source
        ):
            raise ValueError("incompatible fork")
        if arm == "A6-s":
            transfer_b0(model, saved["model"])
            transfer_b0(ema, saved["ema"])
        else:
            model.load_state_dict(saved["model"])
            ema.load_state_dict(saved["ema"])
            opt.load_state_dict(saved["optimizer"])
        index = saved["next_scene"]
        dump(
            out / "fork.json",
            {"source": source, "hash": digest(source_file), "sampler": state},
        )
    dump(out / "identity.json", identity)
    effective = tr["effective_batch_target"]
    micro = tr["microbatch"]
    if effective % micro or micro < 2:
        raise ValueError("invalid accumulation")
    if start == steps and resume:
        return (
            read(out / "stage.json")
            if (out / "stage.json").exists()
            else {"completed": start}
        )
    accumulation = effective // micro
    workers = hw["producer_workers"]
    is_gpu = device.type == "cuda"
    staging = (
        Staging((micro, 1, parent(size), parent(size)), hw["staging_buffers"])
        if is_gpu
        else None
    )
    since = time.monotonic()
    completed = start
    slots = max(workers * 2, hw["queue_batches"] * micro)
    slots = ((slots + workers - 1) // workers) * workers
    iterator = recipes(
        index,
        index + (steps - start) * effective,
        seed,
        state,
        cfg["replay_wide_prior_fraction"],
    )
    with (
        Pool(workers, size, slots=slots) as pool,
        (out / "metrics.jsonl").open("a") as log,
    ):
        source = pool.stream(iterator)
        for step in range(start, steps):
            t = time.monotonic()
            if t >= deadline:
                break
            warm = min(1.0, (step + 1) / min(400, max(1, steps // 5)))
            for group in opt.param_groups:
                group["lr"] = lr * warm
            opt.zero_grad(set_to_none=True)
            paired_loss = wait = 0.0
            seen = 0
            usage = []
            for _ in range(accumulation):
                a = time.monotonic()
                batch = [next(source) for _ in range(micro)]
                wait += time.monotonic() - a
                arrays, metas, _ = zip(*batch)
                data = synthetic(
                    np.stack(arrays),
                    metas,
                    renderer,
                    device,
                    cfg["sibling_scene_fraction"],
                    state,
                    staging,
                )
                seen += data["unique"]
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=is_gpu):
                    pred = model(data["image"], data["valid"], data["context"])
                loss, stats = pair(
                    pred,
                    data["target"],
                    data["valid"],
                    data["spacing"],
                    config["inverse"]["tau_mix"],
                    step / steps,
                    data["ink"],
                    data["visibility"],
                    data["siblings"],
                )
                (loss / accumulation).backward()
                paired_loss += loss.detach().item() / accumulation
                usage.append(stats["responsibility"])
            real_loss = 0.0
            lam = 0.0
            if use_real:
                count = max(
                    1,
                    round(
                        effective
                        * cfg["train_real_fraction_initial"]
                        / (1 - cfg["train_real_fraction_initial"])
                    ),
                )
                lam = min(
                    tr["lambda_real_max"],
                    tr["lambda_real_initial"]
                    * (1 if step < steps * 0.3 else 2 if step < steps * 0.65 else 4),
                )
                for offset in range(0, count, tr["batch_real"]):
                    n = min(tr["batch_real"], count - offset)
                    image, valid, context, _ = real_batch(
                        real_data,
                        "train",
                        key(seed, index, offset, "real"),
                        n,
                        size,
                        device,
                    )
                    with torch.autocast(
                        device.type, dtype=torch.bfloat16, enabled=is_gpu
                    ):
                        pred = model(image, valid, context)
                    cycle, _ = real(
                        pred,
                        image,
                        valid,
                        renderer,
                        gradient=tr["lambda_real_gradient"],
                    )
                    if intervention and step >= steps // 2:
                        theta = {
                            "tau": 0.17,
                            "temp": 0.07,
                            "ink": 3.0,
                            "black": 0.04,
                            "paper": 0.88,
                        }
                        cycle = cycle + 0.02 * intervene(
                            ema, model, renderer, image, valid, theta
                        )
                    (cycle * lam * n / count).backward()
                    real_loss += cycle.detach().item() * n / count
            norm = float(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
            )
            opt.step()
            with torch.no_grad():
                for avg, p in zip(ema.parameters(), model.parameters(), strict=True):
                    avg.lerp_(p, 1 - tr["ema"])
            completed = step + 1
            index += effective
            if is_gpu:
                torch.cuda.synchronize()
            elapsed = time.monotonic() - t
            row = {
                "step": completed,
                "elapsed": elapsed,
                "wait": wait,
                "starvation": wait / elapsed,
                "scenes": seen,
                "views": effective,
                "real": count if use_real else 0,
                "grad": norm,
                "responsibility": torch.cat(usage).mean(0).tolist(),
                "pair": paired_loss,
                "cycle": real_loss,
                "lambda_real": lam,
                "lr": opt.param_groups[0]["lr"],
                "next_scene": index,
            }
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            pressure = memory()["headroom"] < pool.start_mem["reserve"]
            if is_gpu:
                pressure = (
                    pressure
                    or torch.cuda.memory_reserved()
                    > hw["gpu_memory_target_gib"] * 2**30
                )
            if (
                pressure
                or completed % tr["checkpoint_steps"] == 0
                or time.monotonic() - since >= tr["checkpoint_seconds"]
            ):
                checkpoint(ckpt, model, ema, opt, identity, completed, index, state)
                since = time.monotonic()
            if pressure:
                raise MemoryError("Resource threshold reached, checkpoint saved")
        if completed > start:
            checkpoint(ckpt, model, ema, opt, identity, completed, index, state)
    report = {
        "arm": arm,
        "completed": completed,
        "target": steps,
        "calibrated": bool(state),
        "passed": None,
        "status": "trained_pending_eval" if completed == steps else "deadline",
        "resume": str(ckpt),
    }
    dump(out / "stage.json", report)
    return report
