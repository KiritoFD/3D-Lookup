"""Real, read-only Yuan Mi engineering regression (no VLM; symbols are protocol sentinels)."""
import argparse
import json
from pathlib import Path
import tempfile

from stele3d.agent import Survey
from stele3d.geometry import Mesh
from stele3d.report import public_report

SHA="3d3bae774a169d10b9ed272fc646aace706d9b47c4183151a093e7415ea78980"


class Reader:
    model="opposite-protocol-fixture-not-ocr"

    def next(self,ctx,images,previous):
        if ctx["phase"] in {"damage","fracture"}:
            return {"tool":"skip_damage","args":{"reason":"Engineering fixture does not label damage"}},{}
        panel=ctx["panel"]
        args={"region_id":ctx["region_id"],"view_id":ctx["view_id"],"status":"text","direction":"vertical_right_to_left",
              "glyphs":[{"bbox_1000":[420,420,580,580],"observed_text":"甲" if panel=="front" else "乙"}]}
        if ctx.get("last_error"):
            args.update(status="unresolved",glyphs=[])
        return {"tool":"register_findings","args":args},{}


def run(mesh,root,dedup,texture):
    settings=dict(arm="B6",model=Reader.model,max_calls=30,max_seconds=120,max_pixels=12_000_000,
                  max_tokens=0,tiles=1,overview_resolution=160,min_resolution=192,fixed_resolution=320,
                  atlas_resolution=640,max_images_turn=3,slot_limit=0,director="bounded",surface_dedup=dedup,
                  with_texture=texture)
    s=Survey(mesh,root,Reader(),settings)
    try:
        s.boot()
        # Fixed matched center crop, not a claim of full-tablet survey coverage.
        s.state["regions"]={k:{**r,"rect":[-.14,-.14,.14,.14]} for k,r in s.state["regions"].items()
                            if r["panel"] in {"front","back"}}
        s.ledger.commit()
        final=s.run()
        trace=s.ledger.trace()
        report=public_report(mesh,final,trace)
        evid={v["id"]:v for v in report["evidence"]}
        return {"dedup":dedup,"texture_assisted":texture,"scope":"center square; not whole-tablet coverage",
                "keep_both_winding_or_owner":report.get("surface_identity"),"coverage":report["coverage"],
                "region_dispositions":{r["panel"]:{"status":r["status"],"opposite_support":r.get("opposite_support")}
                                       for r in report["regions"]},
                "claims_per_panel":{p:sum(g["panel"]==p for g in report["glyphs"]) for p in ("front","back")},
                "survey_calls":{p:sum(e.get("phase",{}).get("kind")=="survey" and e["actor"]=="model" and
                                      e["phase"]["key"].startswith(p+"_") for e in trace) for p in ("front","back")},
                "texture_deliveries":sum(o["mode"]=="texture" for e in trace for o in e["observations"]),
                "back_texture_deliveries":sum(o["mode"]=="texture" and evid[o["view_id"]]["panel"]=="back"
                                              for e in trace for o in e["observations"] if o["view_id"]),
                "back_alias_pixels_masked":sum(v.get("opposite_excluded_pixels",0) for v in evid.values() if v["panel"]=="back"),
                "host_probe_pixels":sum(x["raster_pixels"] for x in final.get("surface_checks",{}).values()),
                "delivered_pixels":report["stats"]["pixels_sent"]}
    finally:
        s.ledger.db.close()
        s.ledger.lock.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mesh",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    mesh=Mesh(a.mesh)
    if mesh.hash!=SHA: raise ValueError("Unexpected Yuan Mi asset digest")
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        report={"fixture_not_ocr":True,"asset":mesh.manifest(),"arms":[]}
        for ident,(dedup,texture) in enumerate(((False,True),(True,True),(True,False))):
            report["arms"].append(run(mesh,root/str(ident),dedup,texture))
        a.out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    main()
