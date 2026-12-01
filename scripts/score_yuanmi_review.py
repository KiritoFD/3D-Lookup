"""Evaluate saved draft and verifier decisions only. This script does not call a reader."""
import argparse
import json
from pathlib import Path
from collections import Counter

from stele3d.geometry import sha_file
from stele3d.review_eval import evaluate_review


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def case_map(data):
    out={}
    for row in data["cases"]:
        if row["id"] in out:
            raise ValueError("Duplicate case ID")
        out[row["id"]]=row
    return out


def main():
    parser=argparse.ArgumentParser()
    for k in ("reference","draft","review","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    a=parser.parse_args()
    ref,draft,review=map(read,(a.reference,a.draft,a.review))
    if ref.get("input_manifest_sha256")!=draft.get("input_manifest_sha256") or not ref.get("input_manifest_sha256"):
        raise ValueError("Draft not bound to preregistered reader bundle")
    if review["draft_sha256"]!=sha_file(a.draft):
        raise ValueError("Review tied to a different first pass")
    refs,bases,revs=map(case_map,(ref,draft,review))
    if set(refs)!=set(bases) or set(refs)!=set(revs):
        raise ValueError("Cases cannot be silently omitted or added")
    records=[]
    for ident in refs:
        b,r=bases[ident],revs[ident]
        records.append({"id":ident,**evaluate_review(refs[ident]["reference"],b["glyphs"],r["decisions"],
                        mesh_sha256=b["mesh_sha256"],raw_sha256=b["raw_sha256"],view_id=b["view_id"])})
    counts=Counter()
    for row in records: counts.update(row["transitions"])
    totals={}
    for arm in ("initial","reviewed"):
        n,c,m=[sum(x[arm][k] for x in records) for k in ("nonnull","exact","reference_slots")]
        totals[arm]={"nonnull":n,"exact":c,"reference_slots":m,"accepted_errors":n-c,
                     "precision":c/n if n else None,"recall":c/m}
    totals["transitions"]=dict(counts)
    totals["uniform_retention_at_same_count_expected_exact"]=sum(
        x["uniform_retention_at_same_count_expected_exact"] or 0 for x in records)
    totals["uniform_retention_at_same_count_expected_errors"]=sum(
        x["uniform_retention_at_same_count_expected_errors"] or 0 for x in records)
    a.out.write_text(json.dumps({"totals":totals,"cases":records},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
