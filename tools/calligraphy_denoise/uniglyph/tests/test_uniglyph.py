from __future__ import annotations

import unittest

import numpy as np

from common import metrics, parse_json_object
from cv_candidates import allowed_region, annotated_binary, extract_candidates, guidance_image


class CandidateTest(unittest.TestCase):
    def setUp(self):
        self.binary = np.zeros((256, 256), np.uint8)
        self.binary[60:180, 120:132] = 0
        self.binary[:] = 255
        self.binary[60:180, 120:132] = 0
        self.binary[20:26, 20:26] = 0
        self.raw = 255 - (255 - self.binary)

    def test_isolated_component_is_remove_candidate(self):
        candidates = extract_candidates(self.binary, self.raw)
        self.assertTrue(any(c["action"] == "remove" and c["mask"][23, 23] for c in candidates))

    def test_guidance_and_outside_identity(self):
        candidates = extract_candidates(self.binary, self.raw)
        guide = guidance_image(self.binary, candidates)
        self.assertEqual(guide.shape, (256, 256, 3))
        allowed = allowed_region(self.binary.shape, candidates=candidates, margin=2)
        self.assertTrue(allowed[23, 23])
        self.assertFalse(allowed[200, 200])
        annotated = annotated_binary(self.binary, candidates)
        self.assertEqual(annotated.shape, (256, 256, 3))

    def test_parse_json_with_prose_and_nested(self):
        parsed = parse_json_object('说明\n```json\n{"literal_read":"永","decisions":[{"roi_id":"remove_01","action":"keep"}]}\n```')
        self.assertEqual(parsed["literal_read"], "永")
        self.assertEqual(parsed["decisions"][0]["action"], "keep")

    def test_metrics_exact(self):
        a = np.zeros((4, 4), bool)
        b = a.copy()
        b[1, 1] = True
        self.assertEqual(metrics(a, a)["exact"], True)
        self.assertGreater(metrics(b, a)["error_pixels"], 0)


if __name__ == "__main__":
    unittest.main()
