from __future__ import annotations

import unittest

import numpy as np

from corrupt import degrade


class CorruptionContractTest(unittest.TestCase):
    def test_mixed_has_foreign_and_local_loss(self):
        target = np.zeros((64, 64), bool)
        target[20:44, 28:36] = True
        shape = np.ones((1, 1), np.uint8)
        samples = [degrade(target, np.random.default_rng(seed), "mixed", [shape], target.astype(float)) for seed in range(20)]
        self.assertTrue(any((source & ~target).any() for source, _, _, _ in samples))
        self.assertTrue(any((target & ~source).any() for source, _, _, _ in samples))
        source, raw, unknown, kind = samples[0]
        self.assertEqual(kind, "mixed")
        self.assertEqual(source.shape, raw.shape)
        self.assertEqual(source.shape, unknown.shape)


if __name__ == "__main__":
    unittest.main()
