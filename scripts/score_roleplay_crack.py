"""Score a frozen manual polygon versus the tool proposal on the same finished scan."""
from pathlib import Path
import argparse,copy,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from stele3d.geometry import Camera
from stele3d.evaluate import evaluate


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--gt-dir",type=Path,required=True)
    p.add_argument("--manual",type=Path,default=Path("configs/roleplay_curved_b_manual_crack.json"))
    a=p.parse_args()
    read=lambda f:json.loads(f.read_text(encoding="utf-8"))
    r=read(a.run/"survey.json")
    manual=read(a.manual)
    obs=next(x for x in r["evidence"] if x["id"]==manual["view_id"])
    if not obs["aligned"] or obs["panel"]!="front":p.error("Expected a frontal comparison")
    prev=copy.deepcopy(r)
    crack=[x for x in prev["damage_candidates"] if x["damage_status"]=="suspected_crack" and
           x["evidence_ids"][0]==obs["id"] and x["groove_id"]]
    if r["completion_status"]!="surveyed" or len(crack)!=1:p.error("Expected one accepted groove proposal in a finished run")
    cam=Camera(**obs["camera"])
    uv=np.asarray(manual["polygon_1000"],float)/1000
    crack[0]["panel_polygon"]=cam.unproject(uv[:,0],uv[:,1],np.zeros(len(uv)))[:,:2].tolist()
    gt=read(a.gt_dir/"gt.json")
    calc=lambda report:evaluate(report,gt,a.gt_dir/"damage_mask.npz")["damage"]["by_label"]["suspected_crack"]
    print(json.dumps({"manual":calc(prev),"guided":calc(r)},indent=2))
if __name__=="__main__":main()
