"""CPU prepare. The geometry/reader bundle never opens any transcription or slot labels."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from PIL import Image

from stele3d.engine import Engine
from stele3d.geometry import Camera, Mesh, sha_file
from replay_yuanmi_reader import SHA, ROI

N=1440
PATCHES=(("a",[975,387,1135,546]),("b",[607,386,767,545]),("c",[976,857,1135,1018]))
MODES=("texture","relief_local","validity")


def geometry_overlap(a,b):
    return min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])


def prepare(mesh,out):
    if mesh.hash!=SHA:
        raise ValueError("Unexpected Yuan Mi asset")
    out.mkdir(parents=True,exist_ok=False)
    engine=Engine(mesh,out/"native")
    atlas=mesh.camera("front",res=N)
    used=[ROI]
    tasks=[]
    for ident,(x0,y0,x1,y1) in PATCHES:
        xyz=atlas.unproject(np.array([x0,x1])/atlas.width,np.array([y1,y0])/atlas.height,[0.,0.])
        box=xyz[:,:2]
        ctr=box.mean(axis=0)
        half=max(box[1]-box[0])/2
        rect=np.r_[ctr-half,ctr+half].tolist()
        if any(geometry_overlap(rect,other) for other in used):
            raise ValueError("Holdout rectangle overlaps pilot or another case")
        used.append(rect)
        v=engine.render("holdout_"+ident,"front",rect,512,MODES)
        c=Camera(**v["camera"])
        if (c.width,c.height)!=(512,512):
            raise ValueError("Fixed-budget reader views must be 512 × 512")
        z,f,_,_=engine.raw(v)
        if not np.array_equal(np.isfinite(z),f>=0) or (f>=0).mean()<.99:
            raise ValueError("Holdout is not a supported source-surface ROI")
        reader=out/"reader"/ident
        reader.mkdir(parents=True)
        images=[]
        for mode in MODES:
            src=engine.out/v["images"][mode]
            dst=reader/(mode+".png")
            dst.write_bytes(src.read_bytes())
            with Image.open(dst) as img: size=img.size
            if size!=(c.width,c.height) or sha_file(dst)!=v["image_sha256"][mode]:
                raise ValueError("Reader image differs from rendered evidence")
            images.append({"mode":mode,"file":str(dst.relative_to(out/"reader")),"sha256":sha_file(dst),
                           "pixels":c.width*c.height})
        (out/"native"/(v["id"]+".json")).write_text(json.dumps(v,indent=2)+"\n")
        tasks.append({"id":ident,"rectangle_in_atlas_pixels":[x0,y0,x1,y1],"camera":asdict(c),
                      "canonical_rect":rect,"view_id":v["id"],"raw_sha256":v["raw_sha256"],
                      "image_count":len(images),"image_pixels":sum(x["pixels"] for x in images),"images":images})
    if not mesh.intact():
        raise ValueError("Source changed during holdout preparation")
    result={"schema":"stele3d-yuanmi-holdout-v1","scope":"three new non-overlapping detail crops from the same artifact; not a new artifact",
            "source_sha256":mesh.hash,"atlas_camera":asdict(atlas),"pilot_exclusion_canonical_rect":ROI,
            "tasks":tasks,"label_files_in_reader":0}
    (out/"reader"/"inputs.json").write_text(json.dumps({"cases":[{"id":x["id"],"images":x["images"]} for x in tasks]},indent=2)+"\n")
    (out/"input_manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mesh",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    x=prepare(Mesh(a.mesh),a.out)
    print(json.dumps({"cases":len(x["tasks"]),"pixels":[t["image_pixels"] for t in x["tasks"]]}))


if __name__=="__main__":
    main()
