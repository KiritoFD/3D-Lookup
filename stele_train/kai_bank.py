"""Immutable reference plates. All glyphs including neighbours use the same Kai font."""
import argparse
from functools import lru_cache
from pathlib import Path
import json
import multiprocessing as mp

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from .common import ROOT, digest, dump, read, key

FONT = Path("/root/models/fonts/simkai.ttf")
FONT_SHA = "95b3e69321f4e55f6ecf36b29d1e31a0c1205acfde0117df6472a17494c3cbd2"
SOURCE = Path("/root/bagel_exp/stele_degradation_sim/stele_sim_v3_simkai_sw1_128k")
KAI_ROOT = ROOT/"kai_sw1"
FORMAT = "simkai-sw1-v3-local-1"


@lru_cache(maxsize=4)
def font_at(size):
    return ImageFont.truetype(str(FONT), round(112 * size / 128) * 2)


def raster(ch, size):
    # Match V3's 2x antialiasing. 112 px em / 1 px stroke in reference units.
    if size not in (128,256):
        raise ValueError("native Kai plate sizes are 128 and 256")
    font = font_at(size)
    sw = 2 * (size // 128)
    canvas = Image.new("L", (2*size,2*size))
    d=ImageDraw.Draw(canvas)
    l,t,r,b=d.textbbox((0,0),ch,font=font,stroke_width=sw)
    if max(r-l,b-t)>2*size:
        raise ValueError(f"clipped character {ch!r}")
    d.text((size-(l+r)/2,size-(t+b)/2),ch,fill=255,font=font,stroke_width=sw,stroke_fill=255)
    im=np.asarray(canvas.resize((size,size),Image.Resampling.LANCZOS))
    if im.max()==0:
        raise ValueError(f"empty glyph {ch!r}")
    return im


def render_chunk(job):
    path, start, chars, n, size = job
    masks=np.memmap(path,mode="r+",shape=(n,size,size),dtype="u1")
    for i,c in enumerate(chars,start):
        masks[i]=raster(c,size)
    return len(chars)


def build(folder=KAI_ROOT,size=256,workers=8):
    if digest(FONT)!=FONT_SHA:
        raise ValueError("SimKai font identity mismatch")
    with TTFont(FONT,lazy=True) as tt:
        cmap=tt.getBestCmap()
    with (SOURCE/"index_train.jsonl").open(encoding="utf8") as f:
        train={json.loads(line)["character"] for line in f}
    with (SOURCE/"index_val.jsonl").open(encoding="utf8") as f:
        held={json.loads(line)["character"] for line in f}-train
    with (SOURCE/"index_test.jsonl").open(encoding="utf8") as f:
        held|={json.loads(line)["character"] for line in f}-train
    supported=lambda ch: len(ch)==1 and ord(ch) in cmap
    train=sorted(filter(supported,train))
    held=sorted(filter(supported,held),key=lambda c:key("kai-holdout",c))
    if len(train)<1000 or len(held)<100:
        raise ValueError("unexpected V3 128k character inventory")
    chars=train+held
    n=len(chars)
    splits={"train":[0,len(train)],"val":[len(train),len(train)+len(held)//2],
            "test":[len(train)+len(held)//2,n]}
    folder.mkdir(exist_ok=False,parents=True)
    temp=folder/"masks.pending"
    with temp.open("xb") as f:
        f.truncate(n*size*size)
    print("building",n,splits,flush=True)
    jobs=[(temp,i,chars[i:i+128],n,size) for i in range(0,n,128)]
    with mp.get_context("spawn").Pool(workers) as pool:
        done=sum(pool.imap_unordered(render_chunk,jobs))
    if done!=n:
        raise ValueError("incomplete bank")
    temp.rename(folder/"masks.u8")
    info=dict(version=FORMAT,font="simkai",font_hash=FONT_SHA,sw=1,em=112,size=size,chars=chars,
              splits=splits,source=str(SOURCE),mask_sha=digest(folder/"masks.u8"))
    dump(folder/"bank.json",info)
    print("published",done,info["mask_sha"],flush=True)


class KaiBank:
    def __init__(self,folder=KAI_ROOT):
        self.path=Path(folder)
        self.manifest=read(self.path/"bank.json")
        m=self.manifest
        if (m["version"],m["font"],m["font_hash"],m["sw"],m["em"])!=(FORMAT,"simkai",FONT_SHA,1,112):
            raise ValueError("expected fixed SimKai SW1")
        self.size=m["size"]
        self.chars=m["chars"]
        self.splits=m["splits"]
        self.masks=np.memmap(self.path/"masks.u8",mode="r",dtype="u1",shape=(len(self.chars),self.size,self.size))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--workers",type=int,default=8)
    build(workers=cli.parse_args().workers)
