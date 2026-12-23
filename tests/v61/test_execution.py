"""Use the EPYC bank where available and tiny isolated fixtures elsewhere."""

import json
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from stele_train.common import ROOT, dump
from stele_train.pool import Pool

CONFIG = Path("configs/v61_single4090.yaml").resolve()


@pytest.fixture(autouse=True)
def dataset(tmp_path, monkeypatch):
    from stele_train import pool, train_joint
    from stele_train.glyph_bank import WIDTH

    original = ROOT.resolve()
    folder = tmp_path / "work"
    folder.mkdir()
    monkeypatch.chdir(folder)
    ROOT.mkdir(parents=True)
    if (original / "bank/real.u8").is_file() and (
        original / "p2/sampler_versions.json"
    ).is_file():
        (ROOT / "bank").symlink_to(original / "bank", target_is_directory=True)
        (ROOT / "p2").symlink_to(original / "p2", target_is_directory=True)
        return

    # A workstation with <24 GiB free cannot run the production gate. Exercise
    # slot lifetime and optimizer resume against a simulated budget here.
    def budget():
        return {"cap": 2**30, "headroom": 2**30, "reserve": 2**28, "events": {}}

    monkeypatch.setattr(pool, "memory", budget)
    monkeypatch.setattr(train_joint, "memory", budget)
    bank = ROOT / "bank"
    bank.mkdir()
    dump(ROOT / "p2/sampler_versions.json", {"approved": False})
    dump(bank / "manifest.json", {"test": True})
    dump(
        bank / "glyphs.json",
        [
            {"kind": k, "glyph_id": k, "source_group": k, "split": "train"}
            for k in ("proxy", "ttf")
        ],
    )
    mask = np.zeros((2, WIDTH, WIDTH), dtype="u1")
    mask[:, 20:170, 60:76] = 255
    mask.tofile(bank / "masks.u8")
    np.where(mask > 0, 4, -4).astype("f2").tofile(bank / "dist.f16")
    dump(bank / "real.json", [{"kind": "partial", "split": "train"}])
    image = np.random.default_rng(9).integers(0, 256, (3, 256, 256), dtype="u1")
    image[1] = 255
    image.tofile(bank / "real.u8")


def test_ring(tmp_path):
    jobs = [{"scene_id": i} for i in range(11)]

    def collect(n):
        with Pool(n, 64, slots=2 * n, store=tmp_path) as ring:
            data = [(batch, meta) for batch, meta, _ in ring.stream(jobs)]
            assert not ring.busy and min(ring.gen) >= 2
            return data

    for (x, x_meta), (y, y_meta) in zip(collect(1), collect(2), strict=True):
        assert np.array_equal(x, y)
        assert x_meta == y_meta
    assert not list(tmp_path.glob("tmp*"))


def test_worker_errors_propagate(tmp_path):
    with (
        pytest.raises(RuntimeError, match="independent operator"),
        Pool(2, 64, store=tmp_path) as ring,
    ):
        list(ring.stream([{"scene_id": 5, "operator": "holdout"}]))
    assert not list(tmp_path.glob("tmp*"))


def test_resume_forks_and_real():
    import torch

    from stele_train.run import code_hash
    from stele_train.train_joint import train

    torch.set_num_threads(2)
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["hardware"].update(producer_workers=2, queue_batches=2)
    cfg["training"].update(
        microbatch=4, effective_batch_target=4, batch_real=1, checkpoint_steps=1
    )
    cfg["data"]["size"] = 64
    cfg["inverse"]["channels"] = [8, 16, 32, 64, 64]
    device = torch.device("cpu")

    def run(name, resume=False):
        return train(
            cfg, name, 2, time.monotonic() + 90, device, code_hash(), resume=resume
        )

    for name in ("A3", "A3-cont", "A4", "A5", "A6-s", "A6-r"):
        assert run(name)["completed"] == 2
    assert run("A3", True)["completed"] == 2
    a, b = [
        torch.load(
            ROOT / "p3" / arm / "latest.pt", map_location="cpu", weights_only=True
        )
        for arm in ("A3-cont", "A4")
    ]
    assert a["next_scene"] == b["next_scene"] == 16
    if a["sampler"] == b["sampler"]:
        assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    for arm in ("A5", "A6-r"):
        rows = [
            json.loads(s)
            for s in (ROOT / "p4" / arm / "metrics.jsonl").read_text().splitlines()
        ]
        assert all(r["cycle"] > 0 and r["real"] == 1 for r in rows)
    assert not torch.cuda.is_initialized()


def test_joint(tmp_path):
    import torch

    from stele_train.joint_loop import execute

    if not (ROOT / "bank/manifest.json").exists() or not (ROOT / "bank").is_symlink():
        pytest.skip("requires real bank with held-out validation group")
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["data"]["size"] = 64
    cfg["inverse"]["channels"] = [8, 16, 32, 64, 64]
    cfg["joint"].update(
        steps=2, workers=2, microbatch=4, accumulation=1, real_batch=1, warmup=1
    )
    out = tmp_path / "cpu_joint"
    execute(cfg, torch.device("cpu"), out, "smoke")
    state = torch.load(out / "latest.pt", weights_only=True, map_location="cpu")
    assert (
        state["step"] == 2
        and state["G_optimizer"]["state"]
        and state["E_optimizer"]["state"]
    )
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert all(r["G_grad"] > 0 and r["E_grad"] > 0 and r["real_loss"] > 0 for r in rows)
    assert np.load(out / "rgbd_000002.npz")["depth"].shape == (2, 64, 64)
