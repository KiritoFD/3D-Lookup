import itertools

import cv2
import numpy as np
import pytest
import torch

from stele_train import protocol_v71 as protocol
from stele_train.common import digest, dump, read
from stele_train.eval_v71 import evaluate_real490_locked
from stele_train.geometry import scene
from stele_train.kai_bank import KaiBank
from stele_train.real_full_bank import RealFullBank
from stele_train.rubbing_torch import Renderer
from stele_train.yd_net import YDNet, real_obs_loss


def test_replay_and_lock():
    s = list(itertools.islice(protocol.stream(0, 42, None, 0.30), 512))
    assert 115 < sum("overrides" in x for x in s) < 195
    assert s[-20:] == list(itertools.islice(protocol.stream(492, 42, None, 0.30), 20))
    assert all(not set(protocol.LOCKED).intersection(x.get("overrides", {})) for x in s)
    with pytest.raises(ValueError, match="unknown geometry"):
        scene(KaiBank(), 42, overrides={"radius": 0.2})


def test_immutable_damage():
    bank = KaiBank()
    for mode in ("clean", "ink_only", "spall", "composite", "crack"):
        kw = next(protocol.stream(112, 52, None, 1))
        data = scene(bank, mode=mode, controls=True, **kw)
        h, _, env, *_, crack = data["controls"]
        intact = (env == 0) & (crack == 0)
        assert np.array_equal(h[intact], data["Hd"][intact])
        assert (data["Hd"] <= h).all()
        if mode in ("clean", "ink_only"):
            assert np.array_equal(h, data["Hd"])
        assert data["meta"]["source_group"] == "simkai_sw1"


def test_bank():
    bank = RealFullBank(preload=False)
    cfg = {"data": {"real490_inputs": bank.manifest["excluded_source"]}}
    report = protocol.verify_assets(cfg, KaiBank(), bank)
    pages = {bank.pages[i]["stem"] for i in bank.page_idx[bank.choices["test"]]}
    assert len(pages) == 66
    assert not pages.intersection(report["excluded_probe_pages"])
    assert not pages.intersection(
        x["page_id"] for x in read(cfg["data"]["real490_inputs"])
    )


def test_grad_and_grid():
    model = YDNet((8, 16, 24, 32, 40), attention=False)
    x = torch.rand(2, 1, 96, 96)
    pred = model(x)
    eta = pred["eta"]
    rel = eta["ink"] / eta["m_eff_global"][:, None, None, None] - 1
    assert rel.abs().max() <= 0.120001
    assert rel.mean((-2, -1)).abs().max() < 1e-5
    y = x[..., 16:-16, 16:-16]
    loss, _, img = real_obs_loss(pred, y, torch.ones_like(y), Renderer(), scales=(2, 4))
    assert img.shape == y.shape
    loss.backward()
    for w in (model.depth_head.weight, model.eta.global_fc.weight):
        assert torch.isfinite(w.grad).all() and w.grad.norm() > 0


def test_locked_reader(tmp_path):
    # Generated fixtures only. No real490 image or label paths are opened.
    from types import SimpleNamespace

    inputs = tmp_path / "inputs.json"
    rows = []
    for i in range(490):
        path = tmp_path / f"fake_{i}.png"
        assert cv2.imwrite(str(path), np.full((128, 128), 64, dtype=np.uint8))
        rows.append({"page_id": path.stem, "image_path": str(path)})
    dump(inputs, rows)
    cfg = {
        "data": {"real490_inputs": str(inputs)},
        "renderer": {"central_roi": 32, "parent_crop": 64},
    }
    rb = SimpleNamespace(
        manifest={"excluded_sha": digest(inputs), "source": str(tmp_path)}
    )
    weights = tmp_path / "final/yd_ema.pt"
    weights.parent.mkdir()
    weights.write_bytes(b"fixture")
    dump(tmp_path / "final/frozen.json", {"weights": digest(weights)})
    model = YDNet((8, 16, 24, 32, 40), attention=False).eval()
    args = (tmp_path, model, Renderer(), rb, torch.device("cpu"), (2, 4))
    dump(tmp_path / "schedule.json", {"config": cfg, "smoke": True})
    with pytest.raises(PermissionError):
        evaluate_real490_locked(*args)
    dump(tmp_path / "schedule.json", {"config": cfg, "smoke": False})
    result = evaluate_real490_locked(*args)
    assert result["n"] == 490 and np.isfinite(result["mean"])
    assert result == evaluate_real490_locked(*args)
