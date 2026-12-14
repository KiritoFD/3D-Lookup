import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from train import (
    RestorationData,
    RestoreNet,
    group_train_split,
    load_restore_model,
    restore_image,
)


class RestoreNetTests(unittest.TestCase):
    def test_group_split_has_no_leakage_and_excludes_eval(self):
        rows = [{"img_id": str(index)} for index in range(100)]
        master = {row["img_id"]: {"source_group_id": f"group-{index // 2}", "eval200_id_overlap": "1" if index in (0, 1) else "0"}
                  for index, row in enumerate(rows)}
        train, validation = group_train_split(rows, master, 90)
        train_groups = {master[row["img_id"]]["source_group_id"] for row in train}
        validation_groups = {master[row["img_id"]]["source_group_id"] for row in validation}
        self.assertFalse(train_groups & validation_groups)
        self.assertNotIn("0", {row["img_id"] for row in train + validation})
        self.assertNotIn("1", {row["img_id"] for row in train + validation})

    def test_zero_initialized_high_threshold_is_identity(self):
        model = RestoreNet((8, 16, 32, 64)).eval()
        image = np.full((64, 64), 255, np.uint8)
        image[20:40, 25:45] = 0
        restored = restore_image(model, image, device="cpu", threshold=0.7)
        self.assertTrue(np.array_equal(restored, image))

    def test_load_restore_model_restores_weights(self):
        model = RestoreNet((8, 16, 32, 64))
        torch.nn.init.normal_(model.out.weight, std=0.1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"model": model.state_dict(), "config": {"channels": [8, 16, 32, 64]}, "step": 1}, path)
            loaded, _ = load_restore_model(path, "cpu")
            self.assertTrue(torch.equal(loaded.out.weight, model.out.weight))
            defect, _ = loaded(torch.rand(1, 3, 64, 64))
            self.assertGreater(float(defect.detach().abs().max()), 0)

    def test_resume_offset_matches_skipped_sample_indices(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "glyph.png"
            image = np.full((256, 256), 255, np.uint8)
            cv2.line(image, (30, 40), (220, 210), 0, 9)
            cv2.imwrite(str(path), image)
            rows = [{"image_path": str(path)}]
            first = RestorationData(rows, 10, 1, 90)
            resumed = RestorationData(rows, 10, 1, 90, offset=5)
            for index in range(5):
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(first[5 + index], resumed[index])))


if __name__ == "__main__":
    unittest.main()
