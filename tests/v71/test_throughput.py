import json

import pytest
import torch

from stele_train.common import dump
from stele_train.rubbing_torch import Renderer, close, gauss, separable_close
from stele_train.throughput_v71 import (
    budget,
    completed_seconds,
    forecast,
    recover_metrics,
)
from stele_train.train_pair import synthetic, unique_count


@pytest.mark.parametrize("radius", [7, 21])
def test_physics_and_adjoint(radius):
    torch.manual_seed(123)
    x = (torch.rand(3, 1, 72, 72) * 7 - 3.9).requires_grad_()
    weight = torch.randn_like(x)
    new = separable_close(x, radius)
    old = close(x, radius, chunk=128)
    ga, gb = [torch.autograd.grad(t, x, weight)[0] for t in (new, old)]
    torch.testing.assert_close(new, old, atol=4e-6, rtol=2e-6)
    torch.testing.assert_close(ga, gb, atol=2e-4, rtol=2e-4)


def test_gauss_adjoint():
    x = torch.randn(7, 1, 48, 48, requires_grad=True)
    w = torch.randn_like(x)
    old = gauss(x, torch.full((7,), 0.95))
    new = gauss(x, 0.95)
    torch.testing.assert_close(old, new)
    g1, g2 = [torch.autograd.grad(t, x, w)[0] for t in (new, old)]
    torch.testing.assert_close(g1, g2, atol=1e-6, rtol=1e-5)


def test_skipped_geometry_same_images():
    assert unique_count(68) == 54
    b = 10
    n = unique_count(b)
    h = torch.randn(b, 1, 64, 64) * 0.15
    metas = [
        {
            "scene_id": i,
            "seed": 123,
            "split": "train",
            "theta_g": {"mode": "spall"},
            "crop_transform": [16, 16, 32, 32],
            "pixel_spacing": 1.0,
        }
        for i in range(b)
    ]
    r = Renderer(fast=True)
    ref = synthetic(h, metas, r, torch.device("cpu"), scales=(2, 4))
    new = synthetic(
        h[:n], metas[:n], r, torch.device("cpu"), scales=(2, 4), output_views=b
    )
    for key in ("image", "target", "ink", "siblings"):
        assert torch.equal(ref[key], new[key])


def test_update_budget(tmp_path):
    cfg = {"minimum_yd_hours": 48}
    dump(
        tmp_path / "yd/B/stage_done.json", {"update_seconds": 4 * 3600, "elapsed_h": 6}
    )
    assert budget(cfg, tmp_path, "final_refine", False) == 44 * 3600
    assert budget(cfg, tmp_path, "final_refine", True) == 0
    assert budget(cfg, tmp_path, "B2", False) == 22 * 3600
    dump(
        tmp_path / "yd/final_refine/stage_done.json",
        {"update_seconds": 40 * 3600, "rolled_back": True},
    )
    assert budget(cfg, tmp_path, "B2", False) == 2 * 3600
    dump(tmp_path / "yd/B2/stage_done.json", {"update_seconds": 2 * 3600})
    assert budget(cfg, tmp_path, "A2", False) == 2 * 3600
    assert completed_seconds(tmp_path) == 46 * 3600
    assert (
        forecast([0.5] * 200, [0.1] * 200, 100, 100, 200, 1000, 102)[
            "predicted_end_step"
        ]
        == 600
    )


def test_resume_excludes_wait_and_abandoned_steps(tmp_path):
    log = tmp_path / "metrics.jsonl"
    rows = [
        json.dumps({"step": i, "s_step": 0.75, "wait_s": 0.25}) + "\n"
        for i in range(1, 4)
    ]
    log.write_text("".join(rows) + "{")
    assert recover_metrics(tmp_path, 2) == 1
    assert log.read_text() == "".join(rows[:2])
    assert next(tmp_path.glob("uncommitted*")).read_text() == rows[2] + "{"
