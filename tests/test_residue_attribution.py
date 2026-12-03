import unittest

from scripts.benchmark_residue_attribution import report
from stele3d.hypothesis_verify import plan_next_loop_action, verify_passage_attribution


class ResidueAttributionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = report()

    def test_distant_residue_does_not_prove_local_contradiction(self):
        cases = self.result["runs"]
        a = cases["base"]["candidates"]["a"]
        b = cases["extra_patch"]["candidates"]["a"]
        c = cases["threshold_sweep"]["candidates"]["a"]
        self.assertEqual([x["residue_recall"] for x in (a,b,c)],[1.,.3333,1.])
        self.assertTrue(all(x["intact_stone_conflict"] == 0. and
                            x["stroke_precision_on_intact"] == 1. for x in (a,b,c)))
        self.assertEqual(b["verdict"],"rejected_intact_conflict")
        self.assertEqual(b["verdict_reasons"],["low_explained_slot_residue"])
        self.assertEqual(b["support_counts"]["slot_unexplained_residue"],128)
        self.assertEqual(b["support_counts"]["candidate_near_thresholded_relief"],64)
        self.assertTrue(b["legacy_assist_action"].startswith("abstain"))
        self.assertEqual(verify_passage_attribution([b],0)["verdict"],"passage_ambiguous")
        legacy = {**b}
        legacy.pop("verdict_reasons")
        legacy["intact_stone_conflict"] = 1.
        self.assertTrue(plan_next_loop_action([legacy])["action"].startswith("abstain"))

    def test_smooth_foil_and_candidate_diff_not_conflated(self):
        cases = self.result["runs"]
        foil = cases["extra_patch"]["candidates"]["b"]
        self.assertIn("candidate_over_smooth",foil["verdict_reasons"])
        self.assertEqual(foil["intact_stone_conflict"],1.)
        self.assertFalse(plan_next_loop_action([foil])["invalidate_current_source"])
        self.assertEqual(verify_passage_attribution([foil],0)["verdict"],"passage_falsified")
        self.assertEqual(cases["base"]["separate_difference_probe"]["contrast_a_minus_b"],1.)
        self.assertEqual(cases["extra_patch"]["separate_difference_probe"]["contrast_a_minus_b"],1.)
        self.assertEqual(cases["extra_patch"]["separate_difference_probe"]["residue_outside_both"],128)
        self.assertEqual(self.result["missing_difference_control"],{
            "status":"incomplete_difference_support","difference_observed":96,"difference_expected":128})
