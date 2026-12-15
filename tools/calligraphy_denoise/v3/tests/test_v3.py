from __future__ import annotations

import unittest

import numpy as np

from degradation import degrade3
from proposals import apply_candidate, proposals


def fixture():
    target = np.zeros((256, 256), bool)
    target[60:180, 120:132] = True
    target[60:72, 60:180] = True
    target[170:182, 60:180] = True
    return target


class DegradationTest(unittest.TestCase):
    def setUp(self):
        self.target = fixture()
        self.shape = np.ones((6, 6), np.uint8)
        fragment = np.zeros((10, 30), np.uint8)
        fragment[4:6, :] = 1
        self.fragments = [fragment]

    def test_physical_gap_degrades_both_layers(self):
        _, raw, unknown, kind, tier = degrade3(self.target, self.target.astype(float),
                                               np.random.default_rng(3), "phys_gap", [self.shape], self.fragments)
        self.assertEqual(kind, "phys_gap")
        self.assertIn(tier, ("s", "m", "l"))
        self.assertGreater(float(unknown.sum()), 0)
        self.assertTrue(np.all(raw[unknown > 0] == 0))

    def test_binary_gap_keeps_raw_evidence(self):
        source, raw, unknown, _, _ = degrade3(self.target, self.target.astype(float),
                                              np.random.default_rng(5), "bin_gap", [self.shape], self.fragments)
        removed = self.target & ~source
        self.assertGreater(int(removed.sum()), 0)
        self.assertGreater(float(raw[removed].mean()), 0.1)
        self.assertEqual(float(unknown.sum()), 0.0)

    def test_counterfactual_adds_foreign_ink(self):
        source, _, _, kind, _ = degrade3(self.target, self.target.astype(float),
                                        np.random.default_rng(11), "cf_background", [self.shape], self.fragments)
        self.assertEqual(kind, "cf_background")
        self.assertGreater(int((source & ~self.target).sum()), 0)

    def test_identity_is_exact(self):
        source, _, _, kind, _ = degrade3(self.target, self.target.astype(float),
                                        np.random.default_rng(1), "identity", [self.shape], self.fragments)
        self.assertEqual(kind, "identity")
        np.testing.assert_array_equal(source, self.target)


class ProposalTest(unittest.TestCase):
    def test_candidates_preserve_outside_and_identity(self):
        source = fixture()
        source[20:26, 20:26] = True
        raw = source.astype(float)
        candidates = proposals(source, raw)
        for name, candidate in candidates.items():
            output = apply_candidate(source, candidate)
            if name == "identity":
                np.testing.assert_array_equal(output, source)
        output = apply_candidate(source, candidates["trim_small"])
        self.assertFalse(output[23, 23])
        self.assertTrue(output[100, 126])


if __name__ == "__main__":
    unittest.main()
