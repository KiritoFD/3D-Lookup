import unittest

from stele3d.slot_eval import score,reference_grid,SCHEMA


class TestSlotEval(unittest.TestCase):
    def setUp(self):
        self.ref={"schema":SCHEMA,"mesh_sha256":"mesh","view_raw_sha256":"grid",
                  "slots":[{"id":"a","bbox_1000":[0,0,500,500],"text":"人"},
                           {"id":"b","bbox_1000":[500,0,1000,500],"text":"一"}]}

    def check(self,glyphs,**override):
        args={"mesh_sha256":"mesh","raw_sha256":"grid","view_id":"v",**override}
        return score(self.ref,glyphs,**args)

    def test_geometry_matches_not_text_duplicates_and_outside_are_penalized(self):
        def g(k,box,text):
            return {"id":k,"bbox_1000":box,"observed_text":text,"evidence_ids":["v"]}
        result=self.check([g("second",[720,220,780,280],None),
                           g("closer_but_wrong",[210,210,290,290],"入"),
                           g("duplicate_correct",[370,220,430,280],"人"),
                           g("out",[500,800,600,900],"一")])
        self.assertEqual(result["localized_slots"],2)
        self.assertEqual(result["exact_characters"],0)
        self.assertEqual(result["wrong_characters_in_matched_slots"],1)
        self.assertEqual(result["unread_localized_slots"],1)
        self.assertEqual(result["nonnull_predictions"],3)
        self.assertEqual(result["character_precision"],0)
        self.assertEqual(result["reading_order_accuracy"],0)
        self.assertEqual(result["duplicate_glyph_ids"],["duplicate_correct"])
        self.assertEqual(result["outside_glyph_ids"],["out"])

    def test_empty_and_different_grid(self):
        result=self.check([])
        self.assertIsNone(result["character_precision"])
        self.assertEqual(result["missed_slots"],2)
        with self.assertRaisesRegex(ValueError,"different mesh or ray grid"):
            self.check([],raw_sha256="different")

    def test_only_matching_child_native_zoom_can_use_old_coords(self):
        g={"id":"g","coverage_view_id":"v","evidence_ids":["zoom"],"observed_text":"人",
           "bbox_1000":[0,0,1000,1000],"layout_bbox_1000":[210,210,290,290]}
        ev={"id":"zoom","parent_view_id":"v","slot_id":"g","provenance":"native_texture_slot"}
        report={"glyphs":[g],"evidence":[ev]}
        self.assertEqual(self.check(reference_grid(report,"v"))["exact_characters"],1)
        self.assertEqual(g["evidence_ids"],["zoom"])
        self.assertEqual(g["bbox_1000"],[0,0,1000,1000])
        ev["slot_id"]="different"
        with self.assertRaisesRegex(ValueError,"non-reference"):
            reference_grid(report,"v")


if __name__=="__main__":
    unittest.main()
