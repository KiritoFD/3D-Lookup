import unittest

from stele3d.handoff import _claims,_semantic


VIEW={"image_sha256":{"relief_local":"relief-hash","texture":"color-hash"},"raw_sha256":"raw-hash"}
VIEWS={"spot":VIEW}
GLYPH={"id":"g","panel":"front","canonical_rect":[0,0,1,1],"confidence_class":"observed_partial",
       "evidence_ids":["spot"],"face_mask_sha256":"face-hash","inferred_candidates":[]}


def event(step,text,modes,tool="register_findings", actor="model", result=None):
    args={"view_id":"spot","glyphs":[{"observed_text":text}]} if tool=="register_findings" else {"view_id":"spot","observed_text":text}
    return {"step":step,"actor":actor,"observations":[{"view_id":"spot","mode":m} for m in modes],
            "action":{"tool":tool,"args":args},"result":{"glyphs":["g"]} if result is None else result}


class TestReadingProvenance(unittest.TestCase):
    def semantic(self,last,trace):
        _,_,_,h=_claims(trace)
        return _semantic({**GLYPH,"observed_text":last},h["g"],VIEWS,50)

    def test_identical_native_location_does_not_mean_same_reading_modality(self):
        color=self.semantic("何",[event(1,"何",["texture","relief_local"])])
        relief=self.semantic("何",[event(1,"何",["relief_local"]),event(2,None,["texture"],"recall",result={})])
        self.assertEqual(color["native_location_provenance"],relief["native_location_provenance"])
        self.assertIs(color["native_location_provenance"]["observed_stroke_geometry_verified"],False)
        self.assertEqual(color["reading_provenance"]["offered_modality"],"texture_available_in_claim_turn")
        self.assertEqual(color["reading_provenance"]["offered_images"][0]["image_sha256"],"color-hash")
        self.assertEqual(relief["reading_provenance"]["offered_modality"],"geometric_render_available_in_claim_turn")

    def test_later_delivery_does_not_verify_current_or_make_declarations_independent(self):
        out=self.semantic("可",[event(1,"何",["relief_local"]),event(2,"可",["texture"],"read_slot")])
        p=out["reading_provenance"]
        self.assertEqual(p["verification_status"],"disputed_reader_hypotheses")
        self.assertEqual(p["earlier_distinct_readings"],["何"])
        null=self.semantic(None,[event(1,None,["relief_local"]),event(2,None,["texture"],"read_slot",result={"status":"unresolved"})])
        self.assertEqual(null["reading_provenance"]["claim_step"],1)
        self.assertEqual(null["reading_provenance"]["verification_status"],"located_unread")
        no_receipt=self.semantic("何",[event(1,"何",["texture"],"recall",result={}),event(2,"何",[])])
        self.assertEqual(no_receipt["reading_provenance"]["offered_modality"],"unknown_at_claim")

    def test_primary_cannot_be_reassigned_after_the_reader_action(self):
        _,_,_,h=_claims([event(1,"何",["relief_local"])])
        with self.assertRaisesRegex(ValueError,"primary evidence"):
            _semantic({**GLYPH,"observed_text":"何","evidence_ids":["other"]},h["g"],VIEWS,50)


if __name__=="__main__":
    unittest.main()
