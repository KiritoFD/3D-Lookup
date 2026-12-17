"""Aggregate Layer-1 and Layer-2 results across models into CSV tables and FINAL_REPORT.md."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _load_json(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else [data]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", required=True, help="Root dir containing <model_tag>/text_summary.json & visual_summary.json")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    root = Path(args.results_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    text_rows = []
    visual_rows = []
    eff_rows = []

    for model_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        tag = model_dir.name
        for t in _load_json(model_dir / "text_summary.json"):
            text_rows.append({
                "model": tag,
                "arm": t["arm"],
                "gap1_acc": t.get("all_gap1", {}).get("exact_acc"),
                "gap3_char_acc": t.get("all_gap3", {}).get("char_acc"),
                "gap3_exact_acc": t.get("all_gap3", {}).get("exact_acc"),
                "ambig_gap1": t.get("ambiguous_gap1", {}).get("exact_acc"),
                "out_gap1": t.get("out_of_corpus_gap1", {}).get("exact_acc"),
                "abstention_rate": t.get("abstention_rate"),
                "false_certain_rate": t.get("false_certain_rate"),
            })
            eff_rows.append({
                "model": tag, "layer": "L1_text", "arm": t["arm"],
                "items": t["total_questions"], "wall_seconds": t["wall_seconds"],
                "mean_search_calls": t.get("mean_search_calls", 0),
            })

        for v in _load_json(model_dir / "visual_summary.json"):
            all_m = v.get("ALL", {})
            visual_rows.append({
                "model": tag,
                "arm": v["arm"],
                "intact_acc": all_m.get("intact_acc"),
                "damaged_obs_acc": all_m.get("damaged_obs_acc"),
                "damaged_rec_acc": all_m.get("damaged_rec_acc"),
                "damage_type_acc": all_m.get("damage_type_acc"),
                "s2_3d_rec_acc": v.get("S2", {}).get("damaged_rec_acc"),
                "s3_ret_rec_acc": v.get("S3", {}).get("damaged_rec_acc"),
                "s4_joint_rec_acc": v.get("S4", {}).get("damaged_rec_acc"),
                "s5_false_certain": v.get("S5", {}).get("s5_false_certain"),
            })
            eff_rows.append({
                "model": tag, "layer": "L2_visual", "arm": v["arm"],
                "items": v["steles"], "wall_seconds": v["wall_seconds"],
                "mean_search_calls": "",
            })

    def _write_csv(path: Path, rows: list[dict]):
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(out / "text_metrics.csv", text_rows)
    _write_csv(out / "visual_metrics.csv", visual_rows)
    _write_csv(out / "efficiency.csv", eff_rows)

    lines = ["# 3D-Lookup 文本与视觉联合评测报告", "", "## 表 1：Layer 1 纯文本能力", ""]
    if text_rows:
        lines.append("| 模型 | Arm | 1字准确率 | 3字逐字 | 3字全对 | 歧义1字 | 库外1字 | 误确定率 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for r in text_rows:
            lines.append(
                f"| {r['model']} | {r['arm']} | {r['gap1_acc']} | {r['gap3_char_acc']} | "
                f"{r['gap3_exact_acc']} | {r['ambig_gap1']} | {r['out_gap1']} | {r['false_certain_rate']} |"
            )
    lines.extend(["", "## 表 2：Layer 2 视觉联合能力", ""])
    if visual_rows:
        lines.append("| 模型 | Arm | 完好字 | 损字实读 | 损字恢复 | 损伤定性 | S2(3D) | S3(检索) | S4(联合) | S5误确定 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in visual_rows:
            lines.append(
                f"| {r['model']} | {r['arm']} | {r['intact_acc']} | {r['damaged_obs_acc']} | "
                f"{r['damaged_rec_acc']} | {r['damage_type_acc']} | {r['s2_3d_rec_acc']} | "
                f"{r['s3_ret_rec_acc']} | {r['s4_joint_rec_acc']} | {r['s5_false_certain']} |"
            )
    (out / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out / 'FINAL_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
