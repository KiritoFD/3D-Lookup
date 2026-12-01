"""Print a compact audit of finished run directories (no credentials or model calls)."""
import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(run):
    r=json.loads((run/"survey.json").read_text())
    t=[json.loads(l) for l in (run/"trace.jsonl").read_text().splitlines() if l.strip()]
    d=r.get("director",{})
    c=Counter(e.get("phase",{}).get("kind","legacy") for e in t if e["actor"]=="model")
    return {"run":str(run),"status":r["completion_status"],"coverage":r["coverage"],
            "glyphs":len(r["glyphs"]),"read_assertions":sum(g["observed_text"] is not None for g in r["glyphs"]),
            "damage_candidates":len(r["damage_candidates"]),"stage_model_calls":dict(c),
            "model_inspects_executed":sum(e["actor"]=="model" and (e.get("action") or {}).get("tool")=="inspect"
                                        and "error" not in e["result"] for e in t),
            "slot_statuses":dict(Counter(j["status"] for j in d.get("slot_jobs",{}).values())),
            "skipped":d.get("skipped",[]),"stats":r["stats"]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path,nargs="+")
    print(json.dumps([summarize(x) for x in p.parse_args().runs],ensure_ascii=False,indent=2))
