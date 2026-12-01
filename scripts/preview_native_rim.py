"""Minimal deterministic downstream consumer: coarse rim triangulation; never merges."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stele3d.geometry import Camera,sha_file
from stele3d.handoff import check_native


def triangulate(uv):
    if not 3<=len(uv)<=1000: raise ValueError("Only small single loops are supported")
    remaining=list(range(len(uv))); triangles=[]
    cross=lambda a,b: a[...,0]*b[...,1]-a[...,1]*b[...,0]
    sign=np.sign(cross(uv,np.roll(uv,-1,axis=0)).sum())
    if not sign: raise ValueError("Degenerate projected rim")
    eps=1e-12
    while len(remaining)>3:
        done=False
        for n,b in enumerate(remaining):
            a,c=remaining[n-1],remaining[(n+1)%len(remaining)]
            A,B,C=uv[[a,b,c]]
            if sign*cross(B-A,C-A)<=eps:continue
            other=uv[[i for i in remaining if i not in {a,b,c}]]
            inside=(sign*cross(B-A,other-A)>=-eps)&(sign*cross(C-B,other-B)>=-eps)&(sign*cross(A-C,other-C)>=-eps)
            if not inside.any():
                triangles.append((a,b,c));remaining.pop(n);done=True;break
        if not done: raise ValueError("Rim is not a simple triangulable sheet in this view")
    triangles.append(tuple(remaining))
    return np.asarray(triangles,dtype=np.int64)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packet",type=Path,required=True);p.add_argument("--job",required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or a.out.resolve().is_relative_to(a.packet.resolve()):p.error("Use a fresh path outside the packet")
    manifest=a.packet/"handoff.json"
    m=json.loads(manifest.read_text())
    j=next((j for j in m["jobs"] if j["job_id"]==a.job and j["native_patch"]["status"]=="seat_candidate_only"),None)
    if not j:p.error("No validated seam candidate")
    data=(a.packet/j["data"]).resolve()
    if not data.is_relative_to(a.packet.resolve()) or sha_file(data)!=j["data_sha256"]:p.error("Invalid packet data")
    with np.load(data,allow_pickle=False) as f:
        seam,xyz=f["seam_vertex_ids"],f["seam_vertices_canonical"]
        original=f["context_vertex_ids"][f["context_faces"]]
    faces=triangulate(Camera(**j["camera"]).project(xyz)[:,:2])
    first,second=seam[:2]
    if np.any(np.logical_or.reduce([(x[:,0]==first)&(x[:,1]==second) for x in
                                     (original[:,[0,1]],original[:,[1,2]],original[:,[2,0]])])):
        faces=faces[:,::-1]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    # Verify before releasing a file as a usable downstream proposal.
    import tempfile,os
    with tempfile.TemporaryDirectory(dir=a.out.parent,prefix=".rim-") as tmp:
        staged=Path(tmp)/"candidate.npz"
        np.savez_compressed(staged,source_mesh_sha256=m["source"]["mesh_sha256"],packet_sha256=sha_file(manifest),
            job_data_sha256=j["data_sha256"],job_id=a.job,seam_vertex_ids=seam,new_vertices_canonical=np.empty((0,3)),faces=faces)
        result=check_native(a.packet,a.job,staged)
        os.link(staged,a.out)
    print(json.dumps(result,ensure_ascii=False))

if __name__=="__main__":main()
