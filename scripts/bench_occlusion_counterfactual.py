"""Same occluding layer, original versus erased hidden grooves; no VLM required."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from stele3d.geometry import Mesh
from stele3d.active_view import nominate
from stele3d.engine import Engine
from stele3d.synthetic import make
from stele3d.cli import font_default
from benchmark_active_view import mechanically_localize


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=141919)
    p.add_argument("--font",default=font_default())
    a=p.parse_args()
    prior=None; images={}; records={}; cameras={}
    # Use the same camera schedule in a pair, not one selector per result.
    for variant,eras in [("engraved",False),("erased",True)]:
        folder=a.out/variant
        mesh=Mesh(make(folder/"input",folder/"private_gt",a.font,a.seed,4,4,512,.62,False,0,True,eras),"mm")
        eng=Engine(mesh,folder)
        full=eng.render("full","front",res=704,modes=["relief_local"])
        if prior is None:
            roi=mechanically_localize(eng,full)
            best=nominate(eng,"front",roi,[full],1)["candidates"][0]
            prior=[roi,best["yaw_deg"],best["pitch_deg"]]
        roi,yaw,pitch=prior
        front=eng.render("same_crop","front",roi,768,["relief_local"])
        orbit=eng.render("same_pose","front",roi,768,["relief_local"],yaw,pitch)
        cameras[variant]=[front["camera"],orbit["camera"]]
        images[variant]=[np.array(Image.open(folder/z["images"]["relief_local"])) for z in (front,orbit)]
        records[variant]=[np.asarray(eng.raw(z)[0]) for z in (front,orbit)]
    if cameras["engraved"]!=cameras["erased"]:
        raise RuntimeError("Pair does not have exactly the same camera geometry")
    pairs={}
    for i,kind in enumerate(("frontal_crop","oblique_pose")):
        x,y=(images[v][i] for v in ("engraved","erased"))
        assert x.shape==y.shape
        z1,z2=(records[v][i] for v in ("engraved","erased"))
        pix=np.any(x!=y,axis=2)
        zsame=np.isclose(z1,z2,rtol=0,atol=1e-8,equal_nan=True)
        pairs[kind]={"width":x.shape[1],"height":x.shape[0],"bit_exact_rgb_match":not pix.any(),
                     "rgb_pixel_difference_count":int(pix.sum()),"rgb_pixel_difference_fraction":float(pix.mean()),
                     "depth_values_equal_to_atol_1e_8":int(zsame.sum()),"depth_total_pixels":zsame.size}
    result={"seed":a.seed,"shared_action":[yaw,pitch],"pairs":pairs,
            "scope":"Matching or differing pixels under prescribed cameras; not a learned recognizer or a claim about all possible views."}
    (a.out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
