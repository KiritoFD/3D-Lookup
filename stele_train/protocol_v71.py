"""Shared data and run contracts for the single-card V7.1 experiment."""

import os
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

from .common import digest, dump, key, read
from .sampler import prior, sample
from .system import memory

LOCKED = ("crack_gain_scale", "depth_scale", "rough_scale", "crack_prob")
WIDE = prior("Cg", wide_mass=1.0)


def params(state, rng, n):
    rows, draws = sample(state, rng, n)
    for row in rows:
        for k in LOCKED:
            del row[k]
    return rows, draws


def stream(start, seed, ds, wide_fraction):
    for i in range(start, 10**9):
        rng = np.random.default_rng(key(seed, "distribution", i))
        source = WIDE if rng.random() < wide_fraction else ds
        kw = {"scene_id": i, "seed": seed}
        if source:
            kw["overrides"] = params(source, rng, 1)[0][0]
        yield kw


def start_run(cfg, out, smoke):
    hw = cfg["hardware"]
    uuid, used = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "2",
                "--query-gpu=uuid,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .split(", ")
    )
    if (
        uuid != hw["gpu_uuid"]
        or int(used) > 1024
        or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid
    ):
        raise RuntimeError(f"GPU2 mismatch or occupied: {uuid}, {used} MiB")
    rc = cfg["renderer"]
    if (rc["parent_crop"] - rc["central_roi"]) // 2 < 2 * max(rc["scales"]) + 7:
        raise ValueError("insufficient halo for soft closing and PSF")
    if cfg["ds"]["learned_proxy"] or cfg["ds"]["fit_depth_prior"]:
        raise ValueError("V7.1 freezes depth priors and has no neural damage proxy")
    if sum(cfg["stages_hours"].values()) > cfg["budget_hours"]:
        raise ValueError("invalid time budget")
    sources = {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}
    from benchmarks.stele_joint_eval.degradation_sim import simulator_v3

    sources["simulator_v3"] = digest(simulator_v3.__file__)
    file = out / "schedule.json"
    identity = {"config": cfg, "smoke": smoke, "sources": sources}
    if file.exists():
        old = read(file)
        if any(old[k] != v for k, v in identity.items()):
            raise RuntimeError(
                "refusing to mix changed sources, config or smoke with an existing run"
            )
        return old
    start = time.time()
    info = dict(
        **identity,
        started=time.strftime("%F %T"),
        epoch=start,
        deadline=start + 3600 * cfg["budget_hours"],
        reserve_bytes=max(32 * 2**30, memory()["headroom"] // 4),
    )
    dump(file, info)
    return info


def resources(out):
    mem = memory()
    util = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "2",
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    return {
        "free_disk": shutil.disk_usage(out).free,
        "pss": psutil.Process().memory_full_info().pss,
        "gpu_util": int(util),
        "allocated": torch.cuda.memory_allocated(),
        "headroom": mem["headroom"],
        "events": mem["events"],
    }


def verify_assets(cfg, kai, rb):
    path = Path(cfg["data"]["real490_inputs"])
    excluded = {x["page_id"] for x in read(path)}
    if (
        len(excluded) != 490
        or digest(path) != rb.manifest["excluded_sha"]
        or excluded.intersection(p["stem"] for p in rb.pages)
    ):
        raise ValueError("real490 exclusion mismatch")
    if (
        digest(rb.path / "index.npz") != rb.manifest["index_sha"]
        or digest(kai.path / "masks.u8") != kai.manifest["mask_sha"]
    ):
        raise ValueError("bank integrity failure")
    if len(set(kai.chars)) != len(kai.chars):
        raise ValueError("repeated character across splits")
    # First exploratory smoke on 2026-12-23 reached volume 21. Exclude whole pages.
    probed = {
        "FS_21_389_2",
        "FS_21_182_2",
        "FS_21_144_1",
        "FS_21_283_1",
        "FS_21_326_1",
        "FS_21_94_1",
        "FS_21_385_2",
        "FS_21_249_1",
    }
    blocked = [i for i, page in enumerate(rb.pages) if page["stem"] in probed]
    if len(blocked) != len(probed) or any(
        rb.pages[i]["split"] != "test" for i in blocked
    ):
        raise ValueError("unexpected volume 21 inventory")
    for split_kind, indices in rb.kind_choices.items():
        if split_kind[0] == "test":
            rb.kind_choices[split_kind] = indices[
                ~np.isin(rb.page_idx[indices], blocked)
            ]
    rb.choices["test"] = np.concatenate(
        [v for (s, _), v in rb.kind_choices.items() if s == "test"]
    )
    hashes = []
    for i, page in enumerate(rb.pages):
        if page["split"] == "test":
            continue
        thumbnail = cv2.resize(rb._get_page(i), (32, 32), interpolation=cv2.INTER_AREA)
        hashes.append(
            (
                page["stem"],
                page["split"],
                cv2.dct(thumbnail.astype("f4"))[:8, :8].ravel()[1:],
            )
        )
    bits = np.stack([v > np.median(v) for _, _, v in hashes])
    train = np.array([s == "train" for _, s, _ in hashes])
    near = []
    for i in np.flatnonzero(~train):
        for j in np.flatnonzero(train & ((bits != bits[i]).sum(1) <= 4)):
            near.append([hashes[i][0], hashes[j][0]])
    if near:
        raise ValueError(f"near-duplicate train/val pages: {near[:5]}")
    return {
        "excluded_sha": digest(path),
        "pages_sha": digest(rb.path / "pages.json"),
        "mask_sha": kai.manifest["mask_sha"],
        "train_val_phash_pairs": near,
        "excluded_probe_pages": sorted(probed),
        "final_protocol": "one eligible crop per real490 page, RNG seed keyed by page ID",
    }


def prefer_joint(joint, pair):
    return (
        joint["real_val"]["real_obs_err"] < pair["real_val"]["real_obs_err"]
        and joint["ood"]["mae"] <= 1.03 * pair["ood"]["mae"]
        and joint["v3"]["mae"] <= 1.05 * pair["v3"]["mae"]
        and joint["phantom"]["pure_ink_spot_mae"]
        <= pair["phantom"]["pure_ink_spot_mae"] + 0.03
    )


def bootstrap(diff):
    x = np.asarray(diff, dtype=float)
    draws = np.random.default_rng(71).choice(x, (2000, len(x))).mean(axis=1)
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
    }
