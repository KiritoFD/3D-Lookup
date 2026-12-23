"""CPU regression tests, no model downloads or device discovery."""

import cv2
import numpy as np
import pytest
import torch

from stele_train.common import dump, parent, radii, streams
from stele_train.geometry import MODES, scene
from stele_train.glyph_bank import WIDTH, Bank, page_split
from stele_train.inverse import Inverse, physical, transfer_b0
from stele_train.losses import intervene, mixture, pair, real
from stele_train.rubbing_cpu import soft_close
from stele_train.rubbing_torch import Renderer, close, observe
from stele_train.run import accelerator, pipeline_complete
from stele_train.sampler import fit, prior, sample
from stele_train.train_joint import checkpoint, restore, step_budget

torch.set_num_threads(1)


@pytest.fixture
def bank(tmp_path):
    mask = np.zeros((WIDTH, WIDTH), "u1")
    cv2.line(mask, (30, 90), (150, 90), 255, 16)
    b = (mask > 0).astype("u1")
    dist = cv2.distanceTransform(b, 2, 5) - cv2.distanceTransform(1 - b, 2, 5)
    mask.tofile(tmp_path / "masks.u8")
    dist.astype("f2").tofile(tmp_path / "dist.f16")
    dump(
        tmp_path / "glyphs.json",
        [{"glyph_id": "test", "split": "train", "source_group": "font", "kind": "ttf"}],
    )
    return Bank(tmp_path)


def test_random_streams_and_halo():
    a = [g.random() for g in streams(17)[1]]
    b = [g.random() for g in streams(17, view=1)[1]]
    assert a[:3] == b[:3] and a[3] != b[3] and a[4] != b[4]
    assert streams(17)[0] != streams(17, split="test")[0]
    for size in [64, 128, 256]:
        assert (parent(size) - size) // 2 >= 2 * max(radii(size)) + 8


def test_group_split():
    assert page_split("FS_12_10_1", {12}) is None
    assert page_split("FS_14_10_1", {14}) is None
    assert page_split("FS_14_10_1", set()) == page_split("FS_14_10_2", set()) == "train"
    assert page_split("FS_21_10_1", set()) == "test"


def test_geometry(bank):
    with pytest.raises(ValueError, match="held-out"):
        scene(bank, 0, 64, glyph_split="test")
    for op in MODES:
        a = scene(bank, 1, 64, kind="ttf", mode=op, background=False)
        assert a["Hd"].dtype == np.float32 and np.all(a["H0"] >= a["Hd"])
        assert np.array_equal(a["material_loss"], a["H0"] - a["Hd"])
        if op in ("clean", "ink_only"):
            assert not a["material_loss"].any()
    a, b = [
        scene(
            bank,
            2,
            64,
            kind="ttf",
            mode="spall",
            background=False,
            overrides={"edge": e},
        )
        for e in (0.0, 0.55)
    ]
    assert (
        np.array_equal(a["H0"], b["H0"])
        and (a["Hd"] >= b["Hd"]).all()
        and b["edge"].max() > 0
    )
    with pytest.raises(ValueError):
        scene(bank, 1, 64, operator="holdout")


@pytest.mark.parametrize("drop", [0.25, 0.75, 1.5])
def test_rubbing(drop):
    h = torch.randn(1, 1, 24, 24, dtype=torch.float64) * 0.2
    out = close(h, 4, drop=drop)
    expected = soft_close(h.numpy()[0, 0], 4, drop)
    np.testing.assert_allclose(out.numpy()[0, 0], expected, atol=1e-10)
    assert torch.allclose(close(h + 3, 4, drop), out + 3)
    assert torch.allclose(close(h.rot90(1, (-2, -1)), 4, drop), out.rot90(1, (-2, -1)))
    assert torch.allclose(close(torch.zeros_like(h), 4), torch.zeros_like(h))
    y = h.clone().requires_grad_()
    grad = torch.autograd.grad(close(y, 3).sum(), y)[0]
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_monotone():
    g = torch.linspace(0, 1, 12).reshape(12, 1, 1, 1)
    light, p = observe(g, 0.1, 0.06, 1.0, 0.03, 0.8)
    dark, _ = observe(g, 0.1, 0.06, 2.0, 0.03, 0.8)
    assert torch.all(p.diff(dim=0) <= 0) and torch.all(light >= dark)


def test_mixture_and_no_evidence():
    z = torch.zeros(3, 4, requires_grad=True)
    a = torch.tensor([[4000.0, 4001.0, 4002.0, 4003.0]] * 3, requires_grad=True)
    loss, w = mixture(a, z, 0.25)
    assert torch.isfinite(loss).all() and torch.allclose(w.sum(1), torch.ones(3))
    loss.mean().backward()
    assert torch.isfinite(a.grad).all()
    net = Inverse(4, (8, 16, 32, 64, 64))
    x = torch.rand(2, 1, 64, 64)
    pred = net(x)
    assert pair(pred, x, torch.zeros_like(x))[0].item() == 0
    assert (pred["scales"] >= 0.02).all() and (pred["scales"] <= 0.8).all()


def test_frozen_r_and_bounded_nuisance():
    model = Inverse(1, (8, 16, 32, 64, 64))
    student = Inverse(4, (8, 16, 32, 64, 64))
    transfer_b0(student, model.state_dict())
    x = torch.rand(1, 1, 64, 64)
    pred = student(x)
    glob, grid = pred["nuisance"]
    assert glob.numel() + grid.numel() == 42 and grid.mean((-2, -1)).abs().max() < 1e-6
    assert physical((glob, grid), 64)["ink"].min() >= 0
    r = Renderer().eval().requires_grad_(False)
    valid = torch.ones_like(x)
    pred["H_candidates"].retain_grad()
    loss, _ = real(pred, x, valid, r)
    loss.backward()
    assert pred["H_candidates"].grad.norm() > 0
    teacher = Inverse(1, (8, 16, 32, 64, 64))
    d = intervene(
        teacher,
        student,
        r,
        x,
        valid,
        {"tau": 0.15, "temp": 0.05, "ink": 2.0, "black": 0.05, "paper": 0.9},
    )
    d.backward()
    assert all(p.grad is None for p in teacher.parameters())


def test_sampler_guards():
    rng = np.random.default_rng(7)
    for name in ("Cr", "Cg"):
        state = prior(name)
        params, z = sample(state, rng, 384)
        assert not {"depth", "rough", "tau", "profile"}.intersection(params[0])
        new, stat = fit(state, z, rng.normal(size=(384, 8)))
        assert (
            stat["fraction"] >= 0.4
            and min(new["weights"]) >= 0.05
            and np.isclose(sum(new["weights"]), 1.0)
        )
        assert abs(np.array(new["mean"]) - state["mean"]).max() <= 0.25000001
        assert fit(state, z, np.ones((384, 8)))[1]["rollback"]
        with pytest.raises(ValueError):
            fit(state, z, np.full((384, 8), np.nan))


def test_resume(tmp_path):
    model = torch.nn.Linear(3, 1)
    opt = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 3)).sum().backward()
    opt.step()
    before = model.weight.detach().clone()
    p = tmp_path / "state.pt"
    checkpoint(p, model, model, opt, {"id": 3}, 2, 32, None)
    v = torch.rand(4)
    model.weight.data.zero_()
    assert restore(p, model, model, opt, {"id": 3}) == (2, 32, None)
    assert torch.equal(model.weight, before) and torch.equal(torch.rand(4), v)
    with pytest.raises(ValueError):
        restore(p, model, model, opt, {"id": 2})
    assert step_budget(1000, [0.5] * 200) == 1700


def test_no_gpu_before_pipeline(tmp_path):
    dump(
        tmp_path / "status.json",
        {
            "dgl": 490,
            "text": 300,
            "verified": 300,
            "rendered": 160,
            "gpu2": "Qwen-Image",
        },
    )
    assert not pipeline_complete(tmp_path)
    for uuid in (None, "GPU-00000000-0000-0000-0000-000000000000"):
        with (
            pytest.raises(RuntimeError),
            accelerator({"hardware": {"pipeline": tmp_path}}, uuid),
        ):
            pytest.fail("GPU guard failed")
    assert not torch.cuda.is_initialized()


def test_serial_assignment(tmp_path):
    from stele_train.run import training_device_ready

    status = {"mode": "serial_gpu0", "gpu2": "draining", "dgl": 490}
    dump(tmp_path / "status.json", status)
    assert not training_device_ready(tmp_path, "gpu2", "gpu2")
    dump(tmp_path / "status.json", {**status, "gpu2": "reserved_v61"})
    assert training_device_ready(tmp_path, "gpu2", "gpu2")
    assert not training_device_ready(tmp_path, "gpu0", "gpu2")


def test_damage_controls(bank):
    from stele_train.damage import Damage, coefficients, shade

    net = Damage(8)
    for mode in ("ink_only", "composite"):
        item = scene(bank, 2, 64, kind="ttf", mode=mode, controls=True)
        original = scene(bank, 2, 64, kind="ttf", mode=mode)
        assert np.array_equal(item["Hd"], original["Hd"])
        fields = torch.tensor(np.stack(item["controls"]))[None]
        height = net(fields, coefficients([item["meta"]], "cpu"))
        assert (height <= fields[:, :1]).all()
        if mode == "ink_only":
            assert torch.equal(height, fields[:, :1])
        else:
            height.mean().backward()
            assert any(p.grad.abs().sum() > 0 for p in net.parameters())
        rgb, n = shade(height, 1.0)
        assert rgb.shape[1] == 3 and torch.allclose(
            n.norm(dim=1), torch.ones_like(height[:, 0]), atol=1e-5
        )


def test_calibration_and_rollback():
    from stele_train.gates import safety
    from stele_train.shape_calibration import allow_shape

    cr = {"approved": True, "updates": [{"fraction": 0.93, "rollback": False}]}
    labeled = {"manual": [100, 100, 60, 40]}
    assert not allow_shape({"alarm": True, "after_auc": 0.97}, cr, labeled)
    assert not allow_shape({"alarm": False, "after_auc": 0.71}, cr, {"manual": None})
    assert allow_shape({"alarm": False, "after_auc": 0.71}, cr, labeled)
    baseline = {
        "iid": {"mae": 0.2, "normal_deg": 4.0},
        "cross_operator": {"mae": 0.3, "normal_deg": 5.0},
    }
    shifted = {**baseline, "cross_operator": {"mae": 0.32, "normal_deg": 5.0}}
    assert not safety(baseline, shifted)["stable"]


def test_completed_status_requires_all_page_ids(tmp_path):
    dump(
        tmp_path / "status.json",
        {"gpu2": "complete", "dgl": 490, "verified": 490, "rendered": 490, "text": 490},
    )
    pages = [{"page_id": str(i)} for i in range(490)]
    dump(tmp_path / "inputs.json", pages)
    dump(tmp_path / "image_inputs/index.json", {"pages": pages})
    assert not pipeline_complete(tmp_path)
