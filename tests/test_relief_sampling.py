from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.benchmark_relief_sampling import coupon, real_scan


class ReliefSamplingTests(unittest.TestCase):
    def test_coupon_bounds_and_analytic_alias_probability(self):
        rows = coupon()["rows"]
        self.assertEqual(len(rows), 60)
        for r in rows:
            mesh = np.array(r["mesh_depth_p05_median_p95_mm"])
            raster = np.array(r["rendered_depth_p05_median_p95_mm"])
            self.assertTrue((0 <= raster).all())
            self.assertTrue((raster <= mesh + 1e-12).all())
            self.assertTrue((mesh <= r["depth_mm"] + 1e-12).all())
            if not r["depth_mm"]:
                self.assertEqual(r["rendered_zero_fraction"], 1.)
            if r["depth_mm"] == .30 and r["native_step_mm"] == 1.20:
                self.assertEqual(r["rendered_zero_fraction"], .50)

    def test_native_nested_cameras_on_known_triangles(self):
        with tempfile.TemporaryDirectory() as t:
            source = Path(t)/"plane.obj"
            source.write_text("v 0 0 0\nv 1 0 .1\nv 1 1 .3\nv 0 1 .2\nf 1 2 3\nf 1 3 4\n")
            result = real_scan(source,Path(t)/"probe","front")
            self.assertEqual(result["unit"],"model_unit")
            self.assertEqual(result["source_faces"],2)
            for lev in result["levels"]:
                self.assertEqual(lev["hits"],lev["resolution"]**2)
                self.assertLess(lev["barycentric_max_residual_model_units"],1e-7)
                if "nested" in lev:
                    self.assertEqual(lev["nested"]["hit_state_agreement"],1.)
                    self.assertLess(lev["nested"]["common_hit_max_abs_depth_delta_model_units"],1e-12)
                    # On a coplanar shared edge either face can win numerical ties.
                    self.assertGreater(lev["nested"]["common_hit_same_face_fraction"],.98)
