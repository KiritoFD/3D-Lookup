"""Unit tests for Stele3D v4 metrology: Nyquist spacing gate, quadratic detrending, and dual-wall slope."""
import unittest

import numpy as np

from stele3d.geometry import local_relief, surface_base
from stele3d.hypothesis_verify import verify_candidate_glyph
from stele3d.metrology import (
    GeometricEvidenceBundle,
    extract_multiscale_relief,
    nyquist_resolvability_gate,
    surface_base_quadratic,
    verify_relief_v4,
)


def _make_curved_tablet(h: int = 180, w: int = 280, pitch_mm: float = 0.05):
    """Simulate a gently curved W3Dge-like clay/stone surface (~14 x 9 mm) with 0.35 mm dome warp."""
    yy, xx = np.indices((h, w), dtype=np.float64)
    x_mm = (xx - w / 2.0) * pitch_mm
    y_mm = (yy - h / 2.0) * pitch_mm
    # Gentle macroscopic dome + tilt (0.35 mm height drop toward edges)
    dome = 0.35 - 0.0045 * (x_mm**2) - 0.0055 * (y_mm**2) + 0.012 * x_mm - 0.008 * y_mm
    return x_mm, y_mm, dome


def _add_impressed_wedge(z_mm: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray, depth_mm: float = 0.72):
    """Add a 3.6 mm wide, 6.0 mm long impressed triangular wedge (W3Dge-scale)."""
    # Triangular wedge spanning x in [-3.0, +3.0], tapering width from 3.6 mm at left to 0.4 mm at right
    u = (x_mm + 3.0) / 6.0
    in_x = (u >= 0.0) & (u <= 1.0)
    half_w = np.clip(1.8 * (1.0 - 0.85 * u), 0.2, 1.8)
    dist_y = np.abs(y_mm) / half_w
    in_y = dist_y <= 1.0
    mask = in_x & in_y
    # Smooth V-shaped wedge cross-section deeper on left head, tapering to tail
    profile = np.clip(1.0 - dist_y, 0.0, 1.0) * np.clip(1.0 - 0.55 * u, 0.2, 1.0)
    z_out = z_mm.copy()
    z_out[mask] -= depth_mm * profile[mask]
    return z_out, mask


class MetrologyV4Tests(unittest.TestCase):
    def test_wide_wedge_recovery_vs_legacy_collapse_and_curved_before_zero_fp(self):
        pitch = 0.05
        x_mm, y_mm, z_before = _make_curved_tablet(180, 280, pitch)
        z_after, wedge_mask = _add_impressed_wedge(z_before, x_mm, y_mm, depth_mm=0.72)
        hit = np.ones_like(wedge_mask, dtype=bool)

        # Legacy 5x5 (0.25 mm) closing collapses inside the wide 3.6 mm wedge!
        legacy_after = np.maximum(0.0, local_relief(z_after, surface_base(z_after)))
        legacy_hits = int((legacy_after >= 0.15).sum())

        # v4 quadratic + wall-slope metrology on curved uncarved BEFORE -> 0 FP!
        v4_before = verify_relief_v4(z_before, hit, wedge_mask, pitch_mm=(pitch, pitch), threshold_mm=0.15)
        self.assertEqual(v4_before["surface_metrology"]["confirmed_pixels"], 0)
        self.assertEqual(v4_before["verdict"], "inconclusive_over_abraded")

        # v4 on impressed AFTER -> captures >80% of deep (>0.15 mm) wedge region and supports hypothesis!
        v4_after = verify_relief_v4(z_after, hit, wedge_mask, pitch_mm=(pitch, pitch), threshold_mm=0.15)
        true_deep = int(((z_before - z_after) >= 0.15).sum())
        recovered = v4_after["surface_metrology"]["confirmed_pixels"]
        self.assertGreater(recovered / max(1, true_deep), 0.80)
        self.assertGreater(recovered, legacy_hits * 5)
        self.assertEqual(v4_after["verdict"], "supported_partial_residue")
        self.assertLess(v4_after["intact_stone_conflict"], 0.20)

        # Wrong-stroke falsification test: candidate placed over flat intact stone MUST be rejected!
        wrong_cand = (np.abs(x_mm - 4.5) <= 0.6) & (np.abs(y_mm - 2.5) <= 1.2)
        v4_wrong = verify_relief_v4(z_after, hit, wrong_cand, pitch_mm=(pitch, pitch), threshold_mm=0.15)
        self.assertEqual(v4_wrong["verdict"], "rejected_intact_conflict")
        self.assertGreater(v4_wrong["intact_stone_conflict"], 0.80)

    def test_nyquist_gate_blocks_false_intact_conflict_on_coarse_mesh(self):
        # Analytical counterfactual from RELIEF_CALIBRATION.md:
        # w_min = 0.60 mm, coarse mesh s_local = 1.20 mm -> P_miss = 0.50 > 0.25 -> MUST abstain, NEVER reject!
        pitch = 0.05
        x_mm, y_mm, z_flat = _make_curved_tablet(120, 120, pitch)
        # Candidate stroke mask (0.6 mm wide vertical bar)
        cand = (np.abs(x_mm) <= 0.30) & (np.abs(y_mm) <= 1.5)
        hit = np.ones_like(cand, dtype=bool)

        # Case A: Fine mesh (s = 0.20 mm <= 0.60 mm -> P_miss = 0.0 -> resolvable)
        s_fine = np.full_like(z_flat, 0.20)
        nyq_fine = nyquist_resolvability_gate(s_fine, hit, min_stroke_width_mm=0.60)
        self.assertEqual(nyq_fine["unresolved_fraction"], 0.0)
        self.assertEqual(nyq_fine["mean_p_miss"], 0.0)

        # Case B: Coarse mesh (s = 1.20 mm -> P_miss = 0.50 -> unresolvable)
        s_coarse = np.full_like(z_flat, 1.20)
        nyq_coarse = nyquist_resolvability_gate(s_coarse, hit, min_stroke_width_mm=0.60)
        self.assertEqual(nyq_coarse["unresolved_fraction"], 1.0)
        self.assertAlmostEqual(nyq_coarse["mean_p_miss"], 0.50, places=4)

        res_coarse = verify_relief_v4(
            z_flat, hit, cand, pitch_mm=(pitch, pitch), threshold_mm=0.15,
            s_local_mm=s_coarse, min_stroke_width_mm=0.60, max_p_miss=0.25,
        )
        self.assertEqual(res_coarse["verdict"], "inconclusive_nyquist_undersampled")
        self.assertIn("nyquist_mesh_undersampled", res_coarse["verdict_reasons"])

    def test_quadratic_surface_base_accuracy_on_curved_surface(self):
        _, _, dome = _make_curved_tablet(100, 140, 0.05)
        fit = surface_base_quadratic(dome)
        self.assertLess(float(np.max(np.abs(fit - dome))), 1e-6)

    def test_unified_geometric_evidence_bundle_schema(self):
        b = GeometricEvidenceBundle(
            schema_version="v1",
            source_modality="real_3d_mesh",
            asset_id="w3dge_001",
            unit="mm",
            damage_state="preserve",
            nyquist_resolvable_fraction=1.0,
            preserve_stroke_fraction=0.42,
            damage_fraction=0.05,
        )
        d = b.to_dict()
        self.assertEqual(d["source_modality"], "real_3d_mesh")
        self.assertEqual(d["damage_state"], "preserve")


if __name__ == "__main__":
    unittest.main()
