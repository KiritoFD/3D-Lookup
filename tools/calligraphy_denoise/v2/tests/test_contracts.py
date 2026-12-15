from __future__ import annotations

import unittest

import numpy as np

from contracts import apply_edit


class EditContractTest(unittest.TestCase):
    def test_black_remove_and_white_add(self):
        source = np.zeros((4, 4), np.float32)
        source[1, 1] = 1
        remove = np.zeros_like(source)
        add = np.zeros_like(source)
        remove[1, 1] = add[2, 2] = 1
        output, removed, added = apply_edit(source, remove, add,
                                            np.ones_like(source, bool), np.ones_like(source, bool),
                                            np.zeros_like(source, bool), np.zeros_like(source, bool))
        self.assertFalse(output[1, 1])
        self.assertTrue(output[2, 2])
        self.assertTrue(removed[1, 1])
        self.assertTrue(added[2, 2])

    def test_protect_unknown_and_outside_are_exact(self):
        source = np.zeros((8, 8), np.uint8)
        source[2, 2] = source[3, 3] = 1
        remove = np.ones_like(source, np.float32)
        add = np.ones_like(source, np.float32)
        allow_remove = np.zeros_like(source, bool)
        allow_add = np.zeros_like(source, bool)
        allow_remove[2, 2] = allow_add[4, 4] = True
        protect = np.zeros_like(source, bool)
        protect[2, 2] = True
        unknown = np.zeros_like(source, bool)
        unknown[4, 4] = True
        output, removed, added = apply_edit(source, remove, add, allow_remove, allow_add, protect, unknown)
        np.testing.assert_array_equal(output, source)
        self.assertEqual(int(removed.sum()), 0)
        self.assertEqual(int(added.sum()), 0)

    def test_input_scales_have_same_binary_result(self):
        source = np.array([[0, 255], [1, 0]], np.uint8)
        remove = np.ones((2, 2), np.float32)
        add = np.zeros((2, 2), np.float32)
        allow = np.ones((2, 2), bool)
        output8, _, _ = apply_edit(source, remove, add, allow, allow, ~allow, ~allow)
        output1, _, _ = apply_edit(source / 255, remove, add, allow, allow, ~allow, ~allow)
        np.testing.assert_array_equal(output8, output1)


if __name__ == "__main__":
    unittest.main()
