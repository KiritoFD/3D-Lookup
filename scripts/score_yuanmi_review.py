"""Evaluate saved draft and verifier decisions only. This script does not call a reader."""
import argparse
import json
from pathlib import Path
from collections import Counter

from stele3d.geometry import sha_file
from stele3d.review_eval import evaluate_review
from stele3d.review_lock import checked_reference
from stele3d.review_transport import validate_wire_pair
from stele3d.review_scope import RUBRIC, case_scope, summarize_scope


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
    parser.add_argument("--verifier",type=Path,required=True,help="Directory prepared by prepare_yuanmi_verifier")
    parser.add_argument("--other-review",type=Path,required=True,help="Opposite arm in the same call receipt directory")
    a=parser.parse_args()
    lock=read(Path(__file__).resolve().parents[1]/"docs/06-artifacts/experiment-json/yuanmi/yuanmi_holdout_lock_v1.json")
    draft,review=map(read,(a.draft,a.review))
    ref=checked_reference(a.reference,lock,draft["input_manifest_sha256"])
    if ref["input_manifest_sha256"]!=draft["input_manifest_sha256"]:
        raise ValueError("Reference does not belong to this draft input manifest")
    refs,bases,revs=map(case_map,(ref,draft,review))
    if set(refs)!=set(bases) or set(refs)!=set(revs):
        raise ValueError("Cases cannot be silently omitted or added")
    other=read(a.other_review)
    if a.review.parent.resolve()!=a.other_review.parent.resolve():
        raise ValueError("Paired reviews must share a call receipt directory")
    eligible=validate_wire_pair(a.verifier,bases,{review["arm"]:review,other["arm"]:other},
                                draft["input_manifest_sha256"],sha_file(a.draft),a.review.parent)
    records=[]
    for ident in refs:
        b,r=bases[ident],revs[ident]
        records.append({"id":ident,**evaluate_review(refs[ident]["reference"],b["glyphs"],r["decisions"],
                        mesh_sha256=b["mesh_sha256"],raw_sha256=b["raw_sha256"],view_id=b["view_id"],eligible_ids=eligible[ident])})
        args={k:b[k] for k in ("mesh_sha256","raw_sha256","view_id")}
        records[-1]["crop_scope"]=case_scope(refs[ident]["reference"],b["glyphs"],r["decisions"],eligible[ident],args)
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
    scope=summarize_scope(r for c in records for r in c["crop_scope"])
    a.out.write_text(json.dumps({"arm":review["arm"],"totals":totals,"cases":records,
                                 "crop_scope_rubric":RUBRIC,"crop_scope_strata":scope},
                                ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
