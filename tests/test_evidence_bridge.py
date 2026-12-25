"""Unit tests for Track 4.3 Unified Geometric Evidence Bridge (Stele3D Real-Mesh <-> YD-Net 2D Rubbing)."""
import unittest

import numpy as np

from stele3d.evidence_bridge import (
    from_real_mesh_slot,
    from_yd_rubbing_slot,
    summarize_evidence_decision,
)


class EvidenceBridgeTests(unittest.TestCase):
    def test_zero_branch_downstream_parity_between_3d_mesh_and_2d_yd(self):
        # 1. Real 3D mesh slot with a clear carved groove on a curved stone (intact preserve)
        pitch = 0.05
        yy, xx = np.indices((120, 120), dtype=np.float64)
        x = (xx - 60.0) * pitch
        y = (yy - 60.0) * pitch
        z = 0.25 - 0.004 * (x * x + y * y)
        groove = (np.abs(x) <= 0.5) & (np.abs(y) <= 1.8)
        z[groove] -= 0.40 * (1.0 - np.abs(x[groove]) / 0.5)
        hit = np.ones_like(groove, dtype=bool)
        s_fine = np.full_like(z, 0.20)

        b3d_preserve = from_real_mesh_slot(
            z, hit, (pitch, pitch), asset_id="stele_mesh_01", s_local_mm=s_fine, candidate_mask=groove
        )
        d3d_preserve = summarize_evidence_decision(b3d_preserve)
        self.assertEqual(d3d_preserve["action"], "preserve_commit")
        self.assertFalse(d3d_preserve["allow_generation"])
        self.assertTrue(d3d_preserve["protect_surviving_strokes"])

        # 2. Real 3D mesh slot that is Nyquist-undersampled (s = 1.2 mm > w_min = 0.6 mm) -> ABSTAIN
        z_flat = 0.25 - 0.004 * (x * x + y * y)
        s_coarse = np.full_like(z_flat, 1.20)
        b3d_abstain = from_real_mesh_slot(
            z_flat, hit, (pitch, pitch), asset_id="stele_mesh_coarse", s_local_mm=s_coarse, candidate_mask=groove
        )
        d3d_abstain = summarize_evidence_decision(b3d_abstain)
        self.assertEqual(d3d_abstain["action"], "abstain_no_hallucination")
        self.assertEqual(d3d_abstain["abstain_reason"], "nyquist_mesh_undersampled")

        # 3. 2D YD rubbing slot: non-corpus obliterated void -> ABSTAIN (exact same downstream action!)
        b2d_abstain = from_yd_rubbing_slot(
            d_patch=np.full((48, 48), 1.6, dtype=np.float32),
            prv_patch=np.zeros((48, 48), dtype=np.float32),
            drw_patch=np.full((48, 48), 0.85, dtype=np.float32),
            c4_damage_prob=0.96,
            asset_id="rubbing_noncorpus_void",
            corpus_aligned=False,
            ocr_p1=0.07,
            vlm_conf=0.55,
            reliability_score=0.22,
        )
        d2d_abstain = summarize_evidence_decision(b2d_abstain)
        self.assertEqual(d2d_abstain["action"], "abstain_no_hallucination")
        self.assertFalse(d2d_abstain["allow_generation"])

        # 4. 2D YD rubbing slot: corpus-aligned damaged char with surviving strokes -> REPAIR WITH PRESERVE MASK
        prv = np.zeros((48, 48), dtype=np.float32)
        prv[10:38, 20:26] = 0.85
        b2d_repair = from_yd_rubbing_slot(
            d_patch=np.full((48, 48), 0.9, dtype=np.float32),
            prv_patch=prv,
            drw_patch=np.full((48, 48), 0.45, dtype=np.float32),
            c4_damage_prob=0.82,
            asset_id="rubbing_taisho_med",
            corpus_aligned=True,
            ocr_p1=0.35,
        )
        d2d_repair = summarize_evidence_decision(b2d_repair)
        self.assertEqual(d2d_repair["action"], "repair_with_preserve_mask")
        self.assertTrue(d2d_repair["allow_generation"])
        self.assertTrue(d2d_repair["protect_surviving_strokes"])

        # Both modalities produce the exact same decision schema keys
        self.assertEqual(set(d3d_preserve.keys()), set(d2d_repair.keys()))


if __name__ == "__main__":
    unittest.main()
