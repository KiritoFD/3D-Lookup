import unittest

from stele3d.review_eval import evaluate_review
from stele3d.slot_eval import SCHEMA


class ReviewEval(unittest.TestCase):
    def setUp(self):
        self.params={"mesh_sha256":"mesh","raw_sha256":"ray","view_id":"view","eligible_ids":{"0","1","2","3"}}
        self.ref={"schema":SCHEMA,"mesh_sha256":"mesh","view_raw_sha256":"ray","slots":[]}
        self.draft=[]
        for i,(label,observed) in enumerate(zip("何鵷高人一","可鶴高人_",strict=True)):
            box=[i*200,0,(i+1)*200,300]
            self.ref["slots"].append({"id":str(i),"bbox_1000":box,"text":label})
            self.draft.append({"id":str(i),"bbox_1000":box,"observed_text":observed if observed!="_" else None,
                               "evidence_ids":["view"]})

    def test_rescue_and_collateral_damage_are_separate(self):
        result=evaluate_review(self.ref,self.draft,{"0":{"action":"replace","text":"何"},
                               "1":{"action":"withhold"},"2":{"action":"replace","text":"髙"},
                               "3":{"action":"withhold"}},**self.params)
        self.assertEqual(result["wrong_corrected"],1)
        self.assertEqual(result["wrong_withheld"],1)
        self.assertEqual(result["correct_overwritten"],1)
        self.assertEqual(result["correct_withheld"],1)
        self.assertEqual(result["reviewed"]["exact"],1)
        self.assertEqual(result["uniform_retention_at_same_count_expected_exact"],1)

    def test_matched_coverage_leaves_other_drafts_unchanged(self):
        args={**self.params,"eligible_ids":{"0","2"}}
        result=evaluate_review(self.ref,self.draft,{"0":{"action":"withhold"}},**args)
        self.assertEqual(result["uniform_retention_at_same_count_expected_exact"],1.5)
        self.assertEqual(result["uniform_retention_at_same_count_expected_errors"],1.5)
        self.assertEqual(result["untouched_nonempty"],2)
        with self.assertRaisesRegex(ValueError,"eligible paired set"):
            evaluate_review(self.ref,self.draft,{"3":{"action":"withhold"}},**args)
        empty=evaluate_review(self.ref,self.draft,{},**{**args,"eligible_ids":set()})
        self.assertEqual(empty["uniform_retention_at_same_count_expected_exact"],2)

    def test_unreviewable_or_changed_geometry_fails(self):
        for rule in ({"4":{"action":"replace","text":"一"}},{"absent":{"action":"keep"}},
                     {"0":{"action":"replace","text":"何","bbox_1000":[0,0,1,1]}}):
            with self.assertRaises(ValueError):
                evaluate_review(self.ref,self.draft,rule,**self.params)


if __name__=="__main__":
    unittest.main()
