import base64
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from stele3d.review_lock import DRAFT_WARNING, INSTRUCTION
from stele3d.review_transport import body_for, execute, sha, validate_wire_pair


class ReviewTransport(unittest.TestCase):
    def test_stateless_equal_images_and_raw_pair_binding(self):
        with tempfile.TemporaryDirectory() as td:
            bundle=Path(td)/"bundle"; reader=bundle/"reader"; reader.mkdir(parents=True)
            out=Path(td)/"out"
            images=[]
            for mode in ("texture","relief_local"):
                f=reader/(mode+".png")
                Image.new("RGB",(256,256),(5,6,7) if mode=="texture" else (99,1,7)).save(f)
                images.append({"mode":mode,"file":f.name,"pixels":256**2,"sha256":sha(f.read_bytes())})
            row={"id":"a_1","instruction":INSTRUCTION,"images":images}
            for arm,data in (("blind",row),("draft_shown",{**row,"initial_hypothesis":"甲","hypothesis_warning":DRAFT_WARNING})):
                (reader/(arm+".json")).write_text(json.dumps({"rows":[data]}))
            bbox=[0,0,500,500]
            (bundle/"audit.json").write_text(json.dumps({"draft_sha256":"d","input_manifest_sha256":"m",
              "limit_per_case":1,"samples":[{"id":"a_1","case":"a","glyph_id":"one","status":"paired",
              "bbox_1000":bbox,"images":images}],"paired_queries_per_arm":1,"pixels_per_arm":2*256**2}))
            drafts={"a":{"glyphs":[{"id":"one","observed_text":"甲","bbox_1000":bbox}]}}
            calls={}
            def send(body,req):
                data=json.loads(body)
                self.assertEqual(len(data["messages"]),1)
                call=data["messages"][0]["content"]
                self.assertEqual([sha(base64.b64decode(c["image_url"]["url"].split(",")[1]))
                                  for c in call if c["type"]=="image_url"],[x["sha256"] for x in images])
                seen="首读：甲" in call[0]["text"]
                calls["draft_shown" if seen else "blind"]=sha(body)
                return json.dumps({"model":"qwen-flash","id":req,"choices":[{"finish_reason":"stop","message":
                                    {"content":json.dumps({"text":"甲" if seen else None})}}]}).encode()
            with self.assertRaisesRegex(ValueError,"Use a Flash"):
                body_for(reader,row,"qwen-27b")
            reports=execute(bundle,drafts,"m","d",out,"qwen-flash",send)
            self.assertEqual(reports["blind"]["cases"][0]["decisions"],{"one":{"action":"withhold"}})
            self.assertEqual(reports["draft_shown"]["cases"][0]["decisions"],{"one":{"action":"keep"}})
            self.assertNotEqual(calls["blind"],calls["draft_shown"])
            self.assertEqual(validate_wire_pair(bundle,drafts,reports,"m","d",out),{"a":{"one"}})
            mix=deepcopy(reports)
            mix["blind"]["receipts"][0]["body_sha256"]=calls["draft_shown"]
            with self.assertRaisesRegex(ValueError,"serialized arm"):
                validate_wire_pair(bundle,drafts,mix,"m","d",out)
            mix=deepcopy(reports)
            mix["draft_shown"]["receipts"][0]["request_id"]=mix["blind"]["receipts"][0]["request_id"]
            with self.assertRaisesRegex(ValueError,"duplicate request ID"):
                validate_wire_pair(bundle,drafts,mix,"m","d",out)
            mix=deepcopy(reports)
            mix["blind"]["cases"][0]["decisions"]["one"]={"action":"keep"}
            with self.assertRaisesRegex(ValueError,"decisions differ"):
                validate_wire_pair(bundle,drafts,mix,"m","d",out)
            p=out/(reports["blind"]["receipts"][0]["request_id"]+".response.json")
            p.write_bytes(p.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError,"Raw response hash"):
                validate_wire_pair(bundle,drafts,reports,"m","d",out)
