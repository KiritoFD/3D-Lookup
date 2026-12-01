from pathlib import Path
import tempfile
import unittest

from scripts.benchmark_relief_ambiguity import run


class ReliefAmbiguityTest(unittest.TestCase):
    def test_one_packet_seats_two_incompatible_interiors(self):
        with tempfile.TemporaryDirectory() as t:
            result = run(Path(t)/"case")
        self.assertIs(result["observed_mesh_bytes_equal"],True)
        self.assertEqual(result["observed_vertices_core"],5140)
        self.assertEqual(result["hidden_vertices"],1421)
        self.assertEqual(result["historical_relief"]["stroke_continuity"],"unresolved")
        self.assertIs(result["historical_relief"]["unique_reconstruction_authorized"],False)
        joined = result["native"]["joined"]
        split = result["native"]["interrupted"]
        self.assertEqual((joined["centerline_runs"],split["centerline_runs"]),(1,2))
        self.assertAlmostEqual(joined["hidden_vertex_mae_mm"]["interrupted"],.0126671358,9)
        self.assertAlmostEqual(result["worst_case_fixed_center_depth_error_lower_bound_mm"],.15)
        for row in (joined,split):
            gate=row["native_gate"]
            self.assertEqual(gate["status"],"engineering_checks_passed_not_authorized")
            self.assertEqual(gate["locked_seam_vertices"],160)
            self.assertEqual(gate["proposal_coverage"],1.)
            self.assertEqual(gate["source_geometry_replaced"],0)
            self.assertIs(gate["mesh_write_authorized"],False)
        self.assertEqual(result["harmonic"]["measured_samples_overwritten"],0)
