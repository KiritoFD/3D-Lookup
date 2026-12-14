import unittest

from evaluate import summarize


class EvaluationSummaryTests(unittest.TestCase):
    def test_summary_ignores_metadata_and_handles_missing_optional_metrics(self):
        records = [
            {"kind": "real", "img_id": "1", "method": "model", "iou": 0.8, "mae": 0.1},
            {"kind": "real", "img_id": "2", "method": "model", "iou": 0.9, "mae": 0.05, "clutter_removed": 0.7},
            {"kind": "real", "img_id": "3", "method": "none", "iou": 0.7, "mae": 0.2},
        ]
        result = summarize(records)
        self.assertEqual(set(result), {"model", "none"})
        self.assertAlmostEqual(result["model"]["metrics"]["iou"]["mean"], 0.85)
        self.assertAlmostEqual(result["model"]["metrics"]["clutter_removed"]["mean"], 0.7)


if __name__ == "__main__":
    unittest.main()
