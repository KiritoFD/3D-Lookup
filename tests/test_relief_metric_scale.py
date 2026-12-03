import unittest

from scripts.benchmark_relief_metric_scale import depth_stage, ideal_stage


class MetricScaleTest(unittest.TestCase):
    def test_ideal_area_and_thin_stroke_fail_independently(self):
        coarse, fine = [ideal_stage(p,.45,.45) for p in (.1,.0625)]
        self.assertEqual((coarse["legacy"]["passing"],fine["legacy"]["passing"]),(0,1024))
        self.assertEqual(coarse["area_only"]["passing"],1024)
        coarse = ideal_stage(.1,.12,4.)
        self.assertEqual(coarse["legacy"]["passing"],192)
        self.assertEqual(coarse["area_only"]["passing"],192)
        self.assertEqual(coarse["metric"]["passing"],1024)

    def test_fixed_window_has_a_real_tradeoff_not_a_default(self):
        groove = depth_stage(.0625,.48,"plane")
        false_surface = depth_stage(.0625,0.,"ripple")
        self.assertEqual(groove["legacy"]["passing"],32)
        self.assertEqual(groove["window_only"]["passing"],256)
        self.assertEqual(false_surface["legacy"]["passing"],0)
        self.assertEqual(false_surface["metric"]["passing"],256)
        self.assertGreater(false_surface["metric"]["median_off_truth_area_mm2"],6.)
