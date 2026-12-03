import json
from pathlib import Path
import unittest

from stele3d.review_scope import describe_crop
from stele3d.slot_eval import score


class ReviewScope(unittest.TestCase):
    def test_same_center_score_despite_conflicting_crop_scope(self):
        edges=[0,333,667,1000]
        cells=[{"id":f"{i}{j}","text":"文","bbox_1000":[edges[i],edges[j],edges[i+1],edges[j+1]]}
               for i in range(3) for j in range(3)]
        ref={"schema":"stele3d-slot-reference-v1","mesh_sha256":"m","view_raw_sha256":"r","slots":cells}
        boxes=[[0,0,1000,1000],[330,330,670,670],[370,370,630,630],[490,490,510,510],[490,370,510,630]]
        got=[]
        for box in boxes:
            g={"id":"g","observed_text":"文","bbox_1000":box,"evidence_ids":["v"]}
            self.assertEqual(score(ref,[g],mesh_sha256="m",raw_sha256="r",view_id="v")["exact_characters"],1)
            got.append(describe_crop(box,cells)["flags"])
        self.assertEqual(got,[["context_risk"],["contained_extent"],["contained_extent"],
                              ["small_extent_risk"],["small_extent_risk"]])

    def test_real_pilot_tighter_than_slot_not_a_scope_failure(self):
        path=Path(__file__).resolve().parents[1]/"docs/experiments"
        ref=json.loads((path/"yuanmi_slot_reference_v1.json").read_text())
        actions=json.loads((path/"yuanmi_flash_actions.json").read_text())
        def find(data):
            if isinstance(data,dict):
                if isinstance(data.get("glyphs"),list) and len(data["glyphs"])==12:
                    yield data["glyphs"]
                for v in data.values(): yield from find(v)
            elif isinstance(data,list):
                for v in data: yield from find(v)
        rows=next(find(actions))
        d=[describe_crop(g["bbox_1000"],ref["slots"]) for g in rows]
        self.assertEqual(len(d),12)
        self.assertTrue(all(x["flags"]==["contained_extent"] and x["target_purity"]==1 for x in d))
        self.assertAlmostEqual(min(i["target_coverage"] for i in d),.1884,places=4)
        self.assertAlmostEqual(max(i["target_coverage"] for i in d),.2530,places=4)
