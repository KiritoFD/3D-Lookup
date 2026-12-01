"""Rebuild synthetic cases, replay frozen human tool choices, and grade engineering regressions."""
from pathlib import Path
from tempfile import mkdtemp
import argparse,json,subprocess,sys,os
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from stele3d.cli import font_default
from stele3d.metrics import EVALUATION_SCHEMA


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--font",default=font_default())
    p.add_argument("--case",action="append")
    a=p.parse_args()
    a.out=a.out.resolve()
    a.out.mkdir(parents=True,exist_ok=True)
    suite=json.loads((ROOT/"configs/eval_v2.json").read_text(encoding="utf-8"))
    assert suite["schema"]==EVALUATION_SCHEMA
    use=[x for x in suite["cases"] if not a.case or x["id"] in a.case]
    if not use or (a.case and set(a.case)-{x["id"] for x in use}):p.error("Unknown benchmark case")
    env={**os.environ,"PYTHONPATH":str(ROOT)+os.pathsep+os.environ.get("PYTHONPATH",""),
         "OPENBLAS_NUM_THREADS":os.environ.get("STELE_BENCH_BLAS_THREADS","1")}
    def execute(*args):
        subprocess.run([sys.executable,"-m","stele3d",*map(str,args)],cwd=ROOT,env=env,check=True)
    rows=[]
    for e in use:
        path=a.out/e["id"]
        path.mkdir(exist_ok=True)
        run=Path(mkdtemp(prefix="run_",dir=path))
        execute("synthetic","--seed",e["seed"],"--rows",4,"--cols",4,"--grid",512,"--depth",e["depth"],
                "--challenge-curved","--erase-glyphs",e["erased"],"--font",a.font,
                "--out",run/"input","--gt-out",run/"private_gt")
        execute("run","--mock","--actions",ROOT/e["actions"],"--mesh",run/"input/input.ply","--unit","mm",
                "--tiles",1,"--max-calls",suite["budgets"]["max_calls"],
                "--max-pixels",suite["budgets"]["max_pixels"],"--out",run/"evidence_run")
        execute("evaluate","--run",run/"evidence_run","--gt",run/"private_gt/gt.json",
                "--damage-gt",run/"private_gt/damage_mask.npz","--out",run/"metrics.json")
        m=json.loads((run/"metrics.json").read_text(encoding="utf-8"))
        t=m["text"]; tr=m["trace_audit"]; d=m["damage"]["instance_detection"]["0.5"]["typed"]
        g=tr["evidence"]["glyph"]; dmg=tr["evidence"]["damage"]
        checks={"all_non_erased_supported":t["grounded_read_recall"]==1. and t["unmatched_assertions"]==0,
                "erased_preserved_without_guessing":t["explicit_erased_abstentions"]==e["erased"] and t["erased_assertions"]==0,
                "every_registered_claim_exactly_bound":all(z["claims"]==z["exact_face_bindings_scored"] and
                not z["face_binding_failure_ids"] and not z["ungrounded_ids"] for z in (g,dmg)),
                "damage_floor":d["tp"]>=e["min_damage_typed_tp50"] and d["fp"]<=e["max_damage_typed_fp50"],
                "survey_completed_and_observed_all_slots":
                tr["active_coverage"]["measured_coverage"]==1. and
                json.loads((run/"evidence_run/survey.json").read_text())["completion_status"]=="surveyed" and tr["loop"]["reviews_still_open"]==0}
        rows.append({"case":e["id"],"run":str(run.relative_to(a.out)),"checks":checks,"text":t,"typed_damage_at_iou50":d,
                     "coverage":tr["active_coverage"]["measured_coverage"],"actions":tr["loop"]["n_actions"]})
    total={"suite":suite["suite_id"],"n_cases":len(rows),"passed":all(all(x["checks"].values()) for x in rows),
           "scope":"Frozen human action replay, not VLM quality evidence",
           "aggregate":{"grounded_correct_non_erased":sum(q["text"]["grounded_correct_non_erased"] for q in rows),
                        "non_erased_targets":sum(q["text"]["non_erased_targets"] for q in rows),
                        "erased_abstentions":sum(q["text"]["explicit_erased_abstentions"] for q in rows)},
           "cases":rows}
    (a.out/"summary.json").write_text(json.dumps(total,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:total[k] for k in ("n_cases","passed","aggregate")},ensure_ascii=False))
    if not total["passed"]:sys.exit(1)

if __name__=="__main__":main()
