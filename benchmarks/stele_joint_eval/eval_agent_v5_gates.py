"""Offline gate/risk-coverage sweep for agent v5 ledgers against manual GT."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.agent_v5_core import _sim, finalize_ledger


def _eval_subset(policy, ledger, gt_map):
    cells = [dict(c) for c in ledger["cells"]]
    cell_by_id = {c["cell_id"]: c for c in cells}
    if policy in ("visual_only", "balanced", "broad"):
        led = finalize_ledger(cells, gate_mode=policy)
        slots = {s["cell_id"]: s for s in led["slots"]}
        subs = [(cid, slots[cid].get("recovered_character")) for cid in gt_map
                if cid in slots and slots[cid]["disposition"] == "submit"]
    else:
        subs = []
        for cid, g in gt_map.items():
            c = cell_by_id[cid]
            hyp = (c.get("alignment") or {}).get("character")
            if not hyp:
                continue
            obs = c.get("observations") or []
            col = next((o for o in obs if o.get("source") == "column_read"), {})
            locs = [o for o in obs if o.get("source") == "local_crop"]
            cs = col.get("status")
            ls = [o.get("status") for o in locs]
            damaged = False
            if policy == "col_primary":
                damaged = cs in ("partial", "erased")
            elif policy == "col_or_local_erased":
                damaged = cs in ("partial", "erased") or any(s == "erased" for s in ls)
            elif policy == "col_and_local":
                damaged = cs in ("partial", "erased") and (not ls or any(s in ("partial", "erased") for s in ls))
            elif policy == "all_views_damaged":
                damaged = cs in ("partial", "erased") and bool(ls) and all(s in ("partial", "erased") for s in ls)
            elif policy == "local_only":
                damaged = any(s in ("partial", "erased") for s in ls)
            if damaged:
                subs.append((cid, hyp))
    ok = sum(1 for cid, ch in subs if gt_map[cid]["damage"] and _sim(ch) == _sim(gt_map[cid]["char"]))
    n = len(gt_map)
    damaged_n = sum(1 for g in gt_map.values() if g["damage"])
    return {
        "submitted": len(subs),
        "correct": ok,
        "harm": len(subs) - ok,
        "precision": round(ok / max(1, len(subs)), 4) if subs else None,
        "coverage": round(ok / max(1, damaged_n), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--manual-gt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    gt = json.loads(Path(args.manual_gt).read_text(encoding="utf-8"))["cells"]
    gt_map = {c["cell_id"]: c for c in gt}
    policies = ["visual_only", "balanced", "broad", "col_primary", "col_or_local_erased",
                "col_and_local", "all_views_damaged", "local_only"]
    rows = []
    for ledger_path in sorted(Path(args.root).rglob("ledger.json")):
        led = json.loads(ledger_path.read_text(encoding="utf-8"))
        name = ledger_path.parent.name
        row = {"run": name}
        for p in policies:
            r = _eval_subset(p, led, gt_map)
            row[p] = r
        rows.append(row)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'run':24s} {'policy':22s} {'sub':>4s} {'ok':>3s} {'prec':>6s} {'cov':>6s}")
    for row in rows:
        for p in policies:
            r = row[p]
            print(f"{row['run']:24s} {p:22s} {r['submitted']:4d} {r['correct']:3d} "
                  f"{str(r['precision']):>6s} {str(r['coverage']):>6s}")


if __name__ == "__main__":
    main()
