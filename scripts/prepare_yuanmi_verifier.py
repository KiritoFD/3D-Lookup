"""Render paired per-glyph verifier images from registered draft slots, not reference slots."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from stele3d.engine import Engine
from stele3d.geometry import Camera, Mesh, bbox1000, sha_file

from stele3d.review_lock import INSTRUCTION, DRAFT_WARNING


def prepare(mesh,manifest,manifest_hash,draft,draft_hash,out,limit=3):
    if not 1<=limit<=3 or mesh.hash!=manifest["source_sha256"] or draft["input_manifest_sha256"]!=manifest_hash:
        raise ValueError("Unexpected mesh, reader bundle or verifier budget")
    tasks={r["id"]:r for r in manifest["tasks"]}
    rows={r["id"]:r for r in draft["cases"]}
    if set(rows)!=set(tasks) or len(rows)!=len(draft["cases"]):
        raise ValueError("Draft does not cover all preregistered cases exactly once")
    out.mkdir(parents=True,exist_ok=False)
    (out/"reader").mkdir()
    engine=Engine(mesh,out/"native")
    blind=[]; shown=[]; audit=[]
    for ident,v in tasks.items():
        d=rows[ident]
        if (d["mesh_sha256"],d["view_id"],d["raw_sha256"])!=(mesh.hash,v["view_id"],v["raw_sha256"]):
            raise ValueError("Draft reading arrived from a different mesh or view")
        cam=Camera(**v["camera"])
        pool=[g for g in d["glyphs"] if g["observed_text"] is not None]
        if len({g["id"] for g in pool})!=len(pool):
            raise ValueError("Duplicate draft glyph ID")
        if any(not g.get("evidence_ids") or g["evidence_ids"][0]!=v["view_id"] or
               not isinstance(g["observed_text"],str) or len(g["observed_text"])!=1 for g in pool):
            raise ValueError("Expected nonempty exactly localized character claims")
        def stable(g):
            return sha256(json.dumps([manifest_hash,ident,g["id"]],ensure_ascii=False).encode()).hexdigest()
        for i,g in enumerate(sorted(pool,key=stable)[:limit],1):
            key=f"{ident}_{i}"
            a,b,c,e=bbox1000(g["bbox_1000"])
            actual=cam.unproject(np.array([a,c]),np.array([e,b]),[0.,0.])
            rect=actual[:,:2].ravel().tolist()
            ev=engine.render("verify_"+key,"front",rect,256,("texture","relief_local"))
            _,face,_,_=engine.raw(ev)
            if not face.size or np.mean(face>=0)<.75:
                # Same predetermined outcome in both arms; never replace it by a handpicked case.
                audit.append({"id":key,"case":ident,"glyph_id":g["id"],"status":"ineligible_source_hits"})
                continue
            images=[]
            root=out/"reader"/key;root.mkdir(parents=True)
            for mode in ("texture","relief_local"):
                f=root/(mode+".png")
                with Image.open(engine.out/ev["images"][mode]) as im:
                    canvas=Image.new("RGB",(256,256),(111,118,132))
                    canvas.paste(im.convert("RGB"),((256-im.width)//2,(256-im.height)//2))
                    canvas.save(f)
                images.append({"file":str(f.relative_to(out/"reader")),"sha256":sha_file(f),"mode":mode,"pixels":256**2})
            sample={"id":key,"instruction":INSTRUCTION,"images":images}
            blind.append(sample)
            shown.append({**sample,"initial_hypothesis":g["observed_text"],
                          "hypothesis_warning":DRAFT_WARNING})
            audit.append({"id":key,"case":ident,"glyph_id":g["id"],"raw_sha256":ev["raw_sha256"],
                          "bbox_1000":g["bbox_1000"],"status":"paired","images":images,
                          "panel_rect":rect,"native_raster_shape":list(face.shape)})
    if not mesh.intact(): raise ValueError("Source changed during verifier bundle preparation")
    for k,data in (("blind",blind),("draft_shown",shown)):
        (out/"reader"/(k+".json")).write_text(json.dumps({"rows":data},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    result={"draft_sha256":draft_hash,"input_manifest_sha256":manifest_hash,
            "samples":audit,"limit_per_case":limit,"paired_queries_per_arm":len(blind),"pixels_per_arm":len(blind)*2*256**2}
    (out/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    p=argparse.ArgumentParser()
    for k in ("mesh","manifest","draft","out"): p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--limit-per-case",type=int,default=3)
    a=p.parse_args()
    result=prepare(Mesh(a.mesh),json.loads(a.manifest.read_text()),sha_file(a.manifest),
                   json.loads(a.draft.read_text()),sha_file(a.draft),a.out,a.limit_per_case)
    print(json.dumps({k:result[k] for k in ("paired_queries_per_arm","pixels_per_arm")}))


if __name__=="__main__":
    main()
