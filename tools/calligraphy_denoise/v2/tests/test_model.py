from __future__ import annotations

import unittest

import torch

from model import RestoreNetV2, loss_function


class ModelContractTest(unittest.TestCase):
    def test_edit_heads_and_backward(self):
        model = RestoreNetV2("A0")
        value = torch.rand(2, 7, 64, 64)
        source = torch.rand(2, 1, 64, 64).round()
        target = source.clone()
        target[:, :, 20:24, 20:24] = 1 - target[:, :, 20:24, 20:24]
        valid = torch.ones_like(source)
        uncertainty = torch.zeros_like(source)
        logits = model(value)
        self.assertEqual(logits.shape, (2, 3, 64, 64))
        loss, _ = loss_function(logits, source, target, valid, uncertainty, torch.ones(2))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.head.weight.grad)


if __name__ == "__main__":
    unittest.main()
