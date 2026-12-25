from collections import Counter

import numpy as np

from stele3d.ds_v4_mixture import H1_MIXTURE_PROBS, apply_h1_damage_heightfield


def test_h1_mixture_probs_sum_to_one():
    assert abs(sum(p for _, p in H1_MIXTURE_PROBS) - 1.0) < 1e-9


def test_all_families_and_tiers_shapes_and_bounds():
    h0 = np.zeros((96, 96), dtype=np.float32)
    h0[30:66, 42:54] = 0.85
    rng = np.random.default_rng(42)

    for sev in ("intact", "shallow", "medium", "severe", "void"):
        out, meta = apply_h1_damage_heightfield(h0, sev, rng)
        assert out.shape == h0.shape
        assert out.dtype == np.float32
        assert np.isfinite(out).all()
        assert 0.0 <= float(out.min()) and float(out.max()) <= 1.5
        if sev == "void":
            assert meta.is_void is True
            assert meta.damaged_frac == 1.0
        else:
            assert meta.is_void is False


def test_mixture_sampling_matches_h1_ratios():
    h0 = np.zeros((96, 96), dtype=np.float32)
    rng = np.random.default_rng(123)
    counts = Counter()
    for _ in range(400):
        _, meta = apply_h1_damage_heightfield(h0, "severe", rng)
        counts[meta.family] += 1
    assert 0.52 <= counts["fbm_v42"] / 400.0 <= 0.68
    assert 0.18 <= counts["jagged_oval"] / 400.0 <= 0.32
    assert 0.09 <= counts["smooth"] / 400.0 <= 0.21


def test_deterministic_reproducibility():
    h0 = np.zeros((128, 112), dtype=np.float32)
    h0[20:100, 50:62] = 0.9
    o1, m1 = apply_h1_damage_heightfield(h0, "medium", np.random.default_rng(777), family="fbm_v42")
    o2, m2 = apply_h1_damage_heightfield(h0, "medium", np.random.default_rng(777), family="fbm_v42")
    assert np.array_equal(o1, o2)
    assert m1 == m2
