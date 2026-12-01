"""Prepare 3 development and 2 evaluation synthetic inputs; GT is physically separate."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stele3d.synthetic import make
from stele3d.cli import font_default

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--out",type=Path,default=Path("data/synthetic"))
    a.add_argument("--gt-out",type=Path,default=Path("data/eval_private"))
    a.add_argument("--font",default=font_default())
    a.add_argument("--grid",type=int,default=512)
    pl=a.parse_args()
    cfg=json.loads((Path(__file__).resolve().parents[1]/"configs/experiment_matrix.json").read_text())
    rows=[]
    for split in ("dev","test"):
        for i,seed in enumerate(cfg[split+"_synthetic_seeds"]):
            name=f"{split}_{i+1:02}"
            size=8+i
            depth=(.3,.6,1.2)[i]
            make(pl.out/name,pl.gt_out/name,pl.font,seed,size,size,pl.grid,depth)
            rows.append({"asset":name,"split":split,"seed":seed,"rows":size,"cols":size,"depth_mm":depth})
    print(json.dumps(rows,indent=2))
if __name__=="__main__":main()
