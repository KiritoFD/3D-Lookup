"""Verified-source asset registry. No downloads requiring authentication are automated."""
import hashlib,os,urllib.request,zipfile,shutil
from datetime import datetime,timezone
from pathlib import Path
from .geometry import sha_file
from .report import dump

WOOD={"id":"aux01","filename":"ChineseWoodPiece.glb",
      "url":"https://www.fdr.uni-hamburg.de/record/8895/files/ChineseWoodPiece.glb?download=1",
      "record":"https://www.fdr.uni-hamburg.de/record/8895",
      "md5":"99a5b113be9bd47d81ee78cb63cdbbe3","license":"CC0-1.0","institution":"Universität Hamburg",
      "description":"Chinese calligraphy on wood piece (not a stone stele)","max_bytes":20000000}
REGISTRY={"aux01":WOOD,"aux01-ply":{**WOOD,"id":"aux01-ply","filename":"ChineseWoodPiece_ply.zip",
     "url":"https://www.fdr.uni-hamburg.de/record/8895/files/ChineseWoodPiece_ply.zip?download=1",
     "md5":"9c2a7f85dd4877e2c0c1c3e96d15106a","max_bytes":150000000}}


def md5(path):
    with open(path,"rb") as f:
        h=hashlib.md5(usedforsecurity=False)
        for p in iter(lambda:f.read(1024*1024),b""):h.update(p)
    return h.hexdigest()


def fetch(key,to,unpack=False):
    item=REGISTRY[key]; dest=Path(to); dest.mkdir(parents=True,exist_ok=True)
    if unpack and key!="aux01-ply": raise ValueError("Only the registered PLY archive can be unpacked")
    p=dest/item["filename"]; tmp=dest/(p.name+".partial")
    if not p.exists() or md5(p)!=item["md5"]:
        with urllib.request.urlopen(item["url"],timeout=60) as source, tmp.open("wb") as f:
            n=0
            for part in iter(lambda:source.read(1024*1024),b""):
                n+=len(part)
                if n>item["max_bytes"]: raise ValueError("Download exceeded asset size cap")
                f.write(part)
        if md5(tmp)!=item["md5"]: raise ValueError("Published MD5 mismatch; partial never promoted")
        os.replace(tmp,p)
    row={**item,"sha256":sha_file(p),"bytes":p.stat().st_size,"checked_utc":datetime.now(timezone.utc).isoformat(),
         "unit":"model_unit","geometry_quality_status":"unknown"}
    dump(dest/"asset_source.json",row)
    if unpack:
        exact="ChineseWoodPiece.ply"
        dest_p=dest/exact
        temp=dest/(exact+".partial")
        # Extract only this known and verified member. No path-based ZIP extraction.
        with zipfile.ZipFile(p) as z:
            if z.namelist()!=[exact] or z.getinfo(exact).file_size!=248105740:
                raise ValueError("Unexpected members or size in the registered archive")
            expected="6085cd48f2b246f8d0b9857602b3ad25e024979d1d48bc29298b9c48251c7c69"
            if not dest_p.is_file() or sha_file(dest_p)!=expected:
                with z.open(exact) as src,temp.open("wb") as dst: shutil.copyfileobj(src,dst,1024*1024)
                if sha_file(temp)!=expected: raise ValueError("Unpacked member SHA-256 mismatch")
                os.replace(temp,dest_p)
        dump(dest/"mesh_asset_source.json",{**row,"archive_sha256":row["sha256"],"filename":exact,
              "sha256":expected,"bytes":dest_p.stat().st_size})
        return dest_p
    return p
