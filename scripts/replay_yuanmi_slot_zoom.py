"""Test one bounded reread on the Yuan Mi crop, defaulting to replay (no network)."""
import argparse
import json
from pathlib import Path
import tempfile

from replay_yuanmi_reader import SHA, ROI
from stele3d.adapter import Qwen
from stele3d.agent import Survey
from stele3d.geometry import Mesh
from stele3d.metrics import audit_run
from stele3d.report import export
from stele3d.slot_eval import score, reference_grid


class Reader:
    model="bounded-yuanmi-slot-pilot"

    def __init__(self,first,second=None,remote=None):
        self.first=first; self.second=second; self.remote=remote
        self.did_slot=False

    def next(self,ctx,images,previous):
        if ctx["phase"]=="survey":
            return self.first,{}
        if ctx["phase"]!="slot" or self.did_slot:
            raise EOFError()
        self.did_slot=True
        if self.remote:
            return self.remote.next(ctx,images,previous)
        return self.second,{}


def run(mesh,root,reader,ref,variant):
    settings=dict(arm="B6",model=reader.model,max_calls=12,max_seconds=180,max_pixels=5_000_000,max_tokens=0,tiles=1,
                  overview_resolution=160,min_resolution=192,fixed_resolution=320,atlas_resolution=640,max_images_turn=3,
                  slot_limit=1,director="bounded",surface_dedup=True,with_texture=True,texture_slot_zoom=variant)
    s=Survey(mesh,root,reader,settings)
    try:
        s.boot()
        r=s.state["regions"]["front_1_1"]
        s.state["regions"]={r["id"]:{**r,"rect":ROI}}
        s.ledger.commit()
        s.run()
        tr=s.ledger.trace()
        report=export(root,mesh,s.state,tr)
        actions=[e for e in tr if e.get("phase",{}).get("kind")=="slot" and e["actor"]=="model"]
        if len(actions)!=1: raise ValueError("No single bounded reread on this fixture")
        event=actions[0]
        verdict=audit_run(report,[],[],{},root)
        proof=verdict["evidence"]["glyph"]
        if (proof["ungrounded_ids"] or proof["face_binding_failure_ids"] or
            proof["exact_face_bindings_scored"]!=proof["claims"] or verdict["delivery"]["invalid_receipts"]):
            raise ValueError("Cannot score unbound observations")
        metrics=score(ref,reference_grid(report,"v0001"),mesh_sha256=mesh.hash,
                      raw_sha256=s.view("v0001")["raw_sha256"],view_id="v0001")
        return {"variant":variant,"action":event["action"],"result":event["result"],"observations":event["observations"],
                "usage":event["usage"],"slot_score":metrics,"source_kind":"one_localized_unread_slot_no_context"}
    finally:
        s.ledger.db.close()
        s.ledger.lock.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mesh",type=Path,required=True)
    p.add_argument("--first-record",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--variant",choices=["raw","contrast"],default="raw")
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--replay",type=Path,help="JSON containing the recorded reread action")
    source.add_argument("--flash-endpoint",help="Explicit HTTPS OpenAI-compatible base URL; uses STELE_API_KEY")
    a=p.parse_args()
    mesh=Mesh(a.mesh)
    if mesh.hash!=SHA: raise ValueError("Unexpected Yuan Mi asset digest")
    first=next(x["action"] for x in json.loads(a.first_record.read_text(encoding="utf-8")) if x["texture"])
    second=json.loads(a.replay.read_text(encoding="utf-8"))["action"] if a.replay else None
    remote=Qwen(a.flash_endpoint,"qwen3.8-flash",allow_remote=True,timeout=70,output_tokens=320) if a.flash_endpoint else None
    with tempfile.TemporaryDirectory() as d:
        result=run(mesh,Path(d),Reader(first,second,remote),json.loads(a.reference.read_text(encoding="utf-8")),a.variant)
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
