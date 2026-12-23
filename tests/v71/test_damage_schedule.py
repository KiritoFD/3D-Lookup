"""Regression tests for damaged-only P2 and both continuation paths."""

import numpy as np
import torch
import yaml

from stele_train import run_v71_64h as run
from stele_train.common import dump, read


def test_p3_never_repeats_baseline():
    calls = []

    def train(name, ds):
        calls.append((name, ds))
        return name

    assert run.p3_comparison(train, None) == (None, "B-cont")
    assert calls == [("B-cont", None)]
    calls.clear()
    candidate = {"version": 2}
    assert run.p3_comparison(train, candidate) == ("C", "B-cont")
    assert calls == [("C", candidate), ("B-cont", None)]


def test_p2_only_damage_and_no_auc_gate(tmp_path, monkeypatch):
    with open("configs/v71_yd_ds_64h.yaml", encoding="utf8") as f:
        cfg = yaml.safe_load(f)
    dump(tmp_path / "schedule.json", {"deadline": run.time.time() + 64000})
    sampled = []

    def real(rb, split, kinds, n, size, seed):
        sampled.append((split, kinds))
        return torch.ones(n, 1, 8, 8)

    class Local:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def map(self, fn, jobs, chunksize):
            for i, (sid, ovr, mode, split) in enumerate(jobs):
                assert mode in ("shallow", "spall", "crack", "composite")
                yield np.full((8, 8), i / 512, dtype="f4"), {}

    def render(renderer, hd, meta, *args, **kwargs):
        return torch.from_numpy(np.stack(hd))[:, None]

    class Judge:
        def state_dict(self):
            return {}

    monkeypatch.setattr(run.cf, "ProcessPoolExecutor", Local)
    monkeypatch.setattr(run, "_sample_real_256", real)
    monkeypatch.setattr(run, "_render_hds", render)
    monkeypatch.setattr(run, "_fit_critic", lambda *args, **kw: (Judge(), 1.0))
    monkeypatch.setattr(run, "_score_critic", lambda c, x, d: x[:, 0, 0, 0].numpy())
    result = run.run_p2_ds_calibration(
        cfg, None, None, None, None, "cpu", tmp_path, smoke=True
    )
    assert sampled == [("train", ("partial", "severe")), ("val", ("partial", "severe"))]
    assert result["version"] == 2
    report = read(tmp_path / "ds/calibration_report.json")
    assert report["auc_before"] == report["auc_after"] == 1
    assert report["review"] == "unreviewed"
    assert (
        run.run_p2_ds_calibration(
            cfg, None, None, None, None, "cpu", tmp_path, smoke=True
        )
        == result
    )
    assert len(sampled) == 2
