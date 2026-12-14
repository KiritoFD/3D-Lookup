import unittest

import cv2
import numpy as np
from defects import binary_metrics, classical_methods, corrupt, detect_features


def clean_line():
    image = np.full((256, 256), 255, np.uint8)
    cv2.line(image, (35, 40), (220, 215), 0, 9)
    cv2.line(image, (70, 210), (205, 45), 0, 5)
    return image


class DefectTests(unittest.TestCase):
    def test_clean_strokes_are_not_foreign_candidates(self):
        features, foreign, _ = detect_features(clean_line())
        self.assertEqual(features["foreign_pixels"], 0)
        self.assertFalse(foreign.any())

    def test_safe_cc_removes_speck_without_damaging_strokes(self):
        clean = clean_line()
        dirty, foreign, ink_loss = corrupt(clean, np.random.default_rng(90), "speck")
        prediction = classical_methods(dirty)["safe_cc"]
        metrics = binary_metrics(prediction, clean, foreign, ink_loss)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertGreater(metrics["clutter_removed"], 0.9)

    def test_fade_is_ink_loss_not_foreign_dirt(self):
        clean = clean_line()
        dirty, foreign, ink_loss = corrupt(clean, np.random.default_rng(91), "fade")
        self.assertFalse(foreign.any())
        self.assertTrue(ink_loss.any())
        self.assertGreater(binary_metrics(dirty, clean)["mae"], 0.01)

    def test_foreign_mask_excludes_preexisting_black_strokes(self):
        clean = clean_line()
        _, foreign, _ = corrupt(clean, np.random.default_rng(92), "mixed")
        self.assertFalse(np.any(foreign & (clean < 128)))

    def test_safe_cc_accepts_fully_faded_image(self):
        blank = np.full((256, 256), 255, np.uint8)
        self.assertTrue(np.array_equal(classical_methods(blank)["safe_cc"], blank))

    def test_open3_preserves_white_paper_black_ink_polarity(self):
        opened = classical_methods(clean_line())["open3"]
        self.assertEqual(int(opened[0, 0]), 255)
        self.assertTrue(np.any(opened < 128))


if __name__ == "__main__":
    unittest.main()
