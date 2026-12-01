"""Replay two already-recorded Flash actions over exactly the same real crop. No API calls."""
import argparse
import json
from pathlib import Path
from collections import Counter
import tempfile

from stele3d.agent import Survey
from stele3d.geometry import Mesh
from stele3d.metrics import audit_run
from stele3d.handoff import build
from stele3d.report import export
from stele3d.slot_eval import score

SHA="3d3bae774a169d10b9ed272fc646aace706d9b47c4183151a093e7415ea78980"
ROI=[-.30610893028921426,-.32254293122155653,-.1696272416252334,-.18611993916410063]


class Reader:
    model="replay-of-qwen3.8-flash"

    def __init__(self,action):
        self.action=action

    def next(self,ctx,images,previous):
        if ctx["phase"]!="survey" or len(images)!=3:
            raise ValueError("Replay requires the same bounded reader input layout")
        return self.action,{}


def replay(mesh,source,root,reference=None,handoff_audit=False):
    rows=[]
    for item in source:
        on=item["texture"]
        settings=dict(arm="B6",model=Reader.model,max_calls=2,max_seconds=150,max_pixels=9_000_000,max_tokens=0,
                      tiles=1,overview_resolution=160,min_resolution=192,fixed_resolution=320,
                      atlas_resolution=640,max_images_turn=3,slot_limit=0,director="bounded",surface_dedup=True,with_texture=on)
        run=root/str(on)
        s=Survey(mesh,run,Reader(item["action"]),settings)
        try:
            s.boot()
            r=s.state["regions"]["front_1_1"]
            s.state["regions"]={r["id"]:{**r,"rect":ROI}}
            s.ledger.commit()
            s.run(stop_after=None if handoff_audit else 2)
            trace=s.ledger.trace()
            report=export(run,mesh,s.state,trace)
            audit=audit_run(report,[],[],{},run)
            if trace[-1]["observations"]!=item["observations"]:
                raise ValueError("Recorded and replayed delivery layouts differ")
            rows.append({"with_texture":on,"replay_result":trace[-1]["result"],"evidence":audit["evidence"]["glyph"],
                         "delivered_pixels":report["stats"]["pixels_sent"],"raw_sha256":s.view("v0001")["raw_sha256"],
                         "observed_nonnull":sum(g["observed_text"] is not None for g in report["glyphs"])})
            if reference is not None:
                proof=audit["evidence"]["glyph"]
                if (proof["ungrounded_ids"] or proof["face_binding_failure_ids"] or
                    proof["exact_face_bindings_scored"]!=proof["claims"] or audit["delivery"]["invalid_receipts"]):
                    raise ValueError("Cannot score unbound observations")
                rows[-1]["slot_score"]=score(reference,report["glyphs"],mesh_sha256=mesh.hash,
                                              raw_sha256=s.view("v0001")["raw_sha256"],view_id="v0001")
            if handoff_audit:
                packet=build(mesh,run,root/("packet_"+str(on)))
                glyphs=packet["localized_glyphs"]
                rows[-1]["handoff_audit"]={
                    "localized_glyphs":len(glyphs),
                    "offered_modality_counts":dict(Counter(
                        g["reading_provenance"]["offered_modality"] for g in glyphs)),
                    "verified_stroke_geometry":sum(g["native_location_provenance"]["observed_stroke_geometry_verified"] for g in glyphs),
                    "mesh_write_authorized":packet["policy"]["mesh_write_authorized"]}
        finally:
            s.ledger.db.close()
            s.ledger.lock.close()
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mesh",type=Path,required=True)
    p.add_argument("--record",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--handoff-audit",action="store_true",help="Also export and audit the repair packet offline")
    p.add_argument("--reference",type=Path,help="Evaluation-only slot labels, never presented to reader")
    a=p.parse_args()
    mesh=Mesh(a.mesh)
    if mesh.hash!=SHA: raise ValueError("Unexpected Yuan Mi asset digest")
    with tempfile.TemporaryDirectory() as d:
        ref=json.loads(a.reference.read_text(encoding="utf-8")) if a.reference else None
        rows=replay(mesh,json.loads(a.record.read_text(encoding="utf-8")),Path(d),ref,a.handoff_audit)
    a.out.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
