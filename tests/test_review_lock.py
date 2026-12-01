import json
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from stele3d.geometry import sha_file
from stele3d.review_lock import checked_reference,eligible_from_bundle,INSTRUCTION,DRAFT_WARNING


class ReviewLock(unittest.TestCase):
    def test_reference_bytes_are_locked_not_just_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"reference.json"
            p.write_text('{"letter":"A"}')
            lock={"reference_sha256":sha_file(p),"input_manifest_sha256":"m"}
            self.assertEqual(checked_reference(p,lock,"m"),{"letter":"A"})
            p.write_text('{"letter":"B"}')
            with self.assertRaisesRegex(ValueError,"committed holdout lock"):
                checked_reference(p,lock,"m")

    def test_bundle_requires_selected_slots_and_exact_images_and_call_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); q=p/"reader"; q.mkdir()
            glyphs=[{"id":str(i),"observed_text":"文","bbox_1000":[0,0,500,500]} for i in range(4)]
            ids=sorted(glyphs,key=lambda g:sha256(json.dumps(["m","a",g["id"]]).encode()).hexdigest())
            images=[]
            for mode in ("texture","relief_local"):
                f=q/(mode+".png")
                Image.new("RGB",(256,256)).save(f)
                images.append({"mode":mode,"file":f.name,"pixels":256**2,"sha256":sha_file(f)})
            a={"id":"a_1","instruction":INSTRUCTION,"images":images}
            (q/"blind.json").write_text(json.dumps({"rows":[a]}))
            (q/"draft_shown.json").write_text(json.dumps({"rows":[{**a,"initial_hypothesis":"文","hypothesis_warning":DRAFT_WARNING}]}))
            audit={"draft_sha256":"d","input_manifest_sha256":"m","limit_per_case":2,
                   "samples":[{"id":"a_1","case":"a","glyph_id":ids[0]["id"],"status":"paired",
                               "images":images,"bbox_1000":ids[0]["bbox_1000"]},
                              {"id":"a_2","case":"a","glyph_id":ids[1]["id"],"status":"ineligible_source_hits"}],
                   "paired_queries_per_arm":1,"pixels_per_arm":2*256**2}
            f=p/"audit.json"; f.write_text(json.dumps(audit))
            valid={"arm":"blind","draft_sha256":"d","verifier_audit_sha256":sha_file(f),
                   "receipts":[{"id":"a_1","image_sha256":[x["sha256"] for x in images]}]}
            drafts={"a":{"glyphs":glyphs}}
            self.assertEqual(eligible_from_bundle(p,drafts,valid,"m","d"),{"a":{ids[0]["id"]}})
            with self.assertRaisesRegex(ValueError,"Receipt"):
                eligible_from_bundle(p,drafts,{**valid,"receipts":[{"id":"a_2","image_sha256":[]}]}, "m","d")
            with self.assertRaisesRegex(ValueError,"Incomplete"):
                eligible_from_bundle(p,drafts,{**valid,"receipts":[]}, "m","d")
            (q/"texture.png").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"Paired image hash"):
                eligible_from_bundle(p,drafts,valid,"m","d")


if __name__=="__main__":
    unittest.main()
