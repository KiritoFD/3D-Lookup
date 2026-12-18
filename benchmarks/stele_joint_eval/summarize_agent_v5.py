"""Summarize agent v5 rollout arms (manual GT aligned metrics + HSR proxy)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-dir", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    rows = []
    for p in sorted(Path(args.summary_dir).rglob("*.json")):
        if p.name != "summary.json":
            # accept flat files exported as <model>_<arm>.json too
            if not (p.parent.name == "wave1" or p.parent.name == "wave2"):
                continue
            data = json.loads(p.read_text(encoding="utf-8"))
            name = p.stem
            if "manual_eval" not in data:
                continue
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
            name = p.parent.name
        me = data.get("manual_eval") or {}
        hsr = data.get("reference_eval_hsr_proxy") or {}
        rows.append({
            "run": name,
            "model": data.get("model_tag", name.split("_")[0]),
            "arm": data.get("arm_tag", name.split("_")[-1]),
            "calls": data.get("vlm_calls"),
            "wall_s": round(float(data.get("wall_seconds") or 0), 1),
            "visual_init_acc": (data.get("initial_visual_accuracy") or {}).get("accuracy_of_known"),
            "visual_final_acc": (data.get("final_visual_accuracy") or {}).get("accuracy_of_known"),
            "align_cov": data.get("alignment_coverage"),
            "manual_sub": me.get("manual_submitted"),
            "manual_ok": me.get("manual_submit_correct"),
            "manual_prec": me.get("manual_submit_precision"),
            "manual_cov": me.get("manual_damage_coverage"),
            "col_sub": me.get("manual_full_column_submitted"),
            "col_ok": me.get("manual_full_column_submit_correct"),
            "col_prec": me.get("manual_full_column_submit_precision"),
            "col_cov": me.get("manual_full_column_damage_coverage"),
            "hsr_prec": hsr.get("submit_precision"),
            "hsr_cov": hsr.get("correct_submit_coverage"),
            "gate": data.get("gate_mode"),
            "tools": ",".join(data.get("local_tools") or []),
            "force_all": data.get("force_all_local"),
            "recheck": data.get("recheck"),
        })
    if not rows:
        raise SystemExit("no summaries found")
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with Path(args.out_csv).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    lines = ["| run | calls | wall(s) | vis_init | vis_final | manual sub/ok | prec | cov | 4col prec | 4col cov | HSR prec |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['calls']} | {r['wall_s']} | {r['visual_init_acc']} | {r['visual_final_acc']} | "
            f"{r['manual_sub']}/{r['manual_ok']} | {r['manual_prec']} | {r['manual_cov']} | "
            f"{r['col_prec']} | {r['col_cov']} | {r['hsr_prec']} |"
        )
    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
