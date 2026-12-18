"""Aggregate P0-P4 experimental outputs into metrics.csv, comparison.html, and FINAL_REPORT.md."""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def _svg_bar_chart(title: str, items: list[tuple[str, float, str]], unit: str = "", width: int = 720) -> str:
    if not items:
        return ""
    max_val = max(max(v for _, v, _ in items), 1e-6)
    row_h = 26
    label_w = 230
    bar_w = width - label_w - 95
    height = 42 + len(items) * row_h + 10
    lines = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" style="background:#111827;border-radius:8px;margin:10px 0;">',
        f'<text x="14" y="24" fill="#f3f4f6" font-size="14" font-weight="600" font-family="system-ui,sans-serif">{html.escape(title)}</text>',
    ]
    for i, (lbl, val, color) in enumerate(items):
        y = 40 + i * row_h
        w = max(2, int((val / max_val) * bar_w))
        lines.append(f'<text x="{label_w - 8}" y="{y + 16}" fill="#d1d5db" font-size="12" text-anchor="end" font-family="ui-monospace,monospace">{html.escape(lbl)}</text>')
        lines.append(f'<rect x="{label_w}" y="{y + 4}" width="{w}" height="16" rx="3" fill="{color}"/>')
        lines.append(f'<text x="{label_w + w + 6}" y="{y + 16}" fill="#e5e7eb" font-size="11" font-family="ui-monospace,monospace">{val:.2f}{html.escape(unit)}</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def _flatten_gpu_jobs(rows: list[dict[str, Any]], phase: str) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        base = {
            "phase": phase,
            "job_id": r.get("job_id"),
            "kind": r.get("kind"),
            "status": r.get("status"),
            "max_size": r.get("max_size"),
            "num_timesteps": r.get("num_timesteps"),
            "sdpa_backends": r.get("sdpa_backends"),
            "query_chunk": r.get("query_chunk"),
            "accepted_count": r.get("accepted_count"),
            "roi_count": r.get("roi_count"),
            "estimated_tokens": r.get("estimated_tokens"),
            "wall_seconds": r.get("wall_seconds"),
            "flow_wall_seconds": r.get("flow_wall_seconds"),
            "peak_allocated_gib": r.get("peak_allocated_gib"),
            "error": r.get("error", ""),
        }
        masks = r.get("masks") or {}
        if masks:
            for mname, m in masks.items():
                row = dict(base)
                row["mask_strategy"] = mname
                for k in (
                    "changed_pixels_vs_before",
                    "changed_ratio_vs_before",
                    "changed_outside_edit_mask",
                    "intact_stroke_mae_vs_before",
                    "dmg_psnr",
                    "dmg_ssim",
                    "outside_mae_vs_clean",
                    "stroke_pres_mae_vs_clean",
                ):
                    row[k] = m.get(k)
                out.append(row)
        else:
            m = r.get("metrics") or r.get("metrics_M0") or {}
            row = dict(base)
            row["mask_strategy"] = "M0" if r.get("kind") == "native_dgl_hsr" else ("local" if "local" in str(r.get("kind")) else "")
            for k in (
                "changed_pixels_vs_before",
                "changed_ratio_vs_before",
                "changed_outside_edit_mask",
                "intact_stroke_mae_vs_before",
                "dmg_psnr",
                "dmg_ssim",
                "outside_mae_vs_clean",
                "stroke_pres_mae_vs_clean",
            ):
                row[k] = m.get(k)
            out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="Root results/full_pipeline_16h directory")
    ap.add_argument("--out", default="", help="Output directory (defaults to --root)")
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out) if args.out else root
    out_dir.mkdir(parents=True, exist_ok=True)

    p1_rows = _load_jsonl(root / "p1_metrics.jsonl")
    p2_rows = _load_jsonl(root / "p2_matrix_metrics.jsonl")
    p3_rows = _load_jsonl(root / "p3_holdout_metrics.jsonl")
    p4_rows = _load_jsonl(root / "p4_local_metrics.jsonl")

    csv_rows = (
        _flatten_gpu_jobs(p1_rows, "P1_full_ar_opt")
        + _flatten_gpu_jobs(p2_rows, "P2_full_matrix")
        + _flatten_gpu_jobs(p3_rows, "P3_holdout")
        + _flatten_gpu_jobs(p4_rows, "P4_local")
    )

    csv_cols = [
        "phase", "job_id", "kind", "status", "mask_strategy",
        "max_size", "num_timesteps", "sdpa_backends", "query_chunk",
        "accepted_count", "roi_count", "estimated_tokens",
        "wall_seconds", "flow_wall_seconds", "peak_allocated_gib",
        "changed_pixels_vs_before", "changed_ratio_vs_before", "changed_outside_edit_mask",
        "intact_stroke_mae_vs_before", "dmg_psnr", "dmg_ssim",
        "outside_mae_vs_clean", "stroke_pres_mae_vs_clean", "error",
    ]
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_cols)
        w.writeheader()
        for r in csv_rows:
            w.writerow({c: r.get(c, "") for c in csv_cols})

    # Collect Agent rollouts & gate replays across wave subdirectories
    rollouts = []
    replays = []
    ar_dir = root / "agent_rollouts"
    if ar_dir.exists():
        for p in sorted(ar_dir.rglob("rollouts_summary.json")):
            data = _load_json(p) or []
            for d in data:
                d = dict(d)
                d["_wave"] = p.parent.name
                rollouts.append(d)
        for p in sorted(ar_dir.rglob("gate_replays.json")):
            data = _load_json(p) or []
            for d in data:
                d = dict(d)
                d["_wave"] = p.parent.name
                replays.append(d)

    # Charts
    p1_ok_wall = [
        (r["job_id"], float(r["wall_seconds"]), "#3b82f6" if "flash" in r["job_id"] else "#64748b")
        for r in p1_rows
        if r.get("status") == "ok" and r.get("kind") == "full_ar" and r.get("wall_seconds") is not None
    ]
    p1_mask_drift = []
    for r in p1_rows:
        if r.get("job_id") == "F5_flash_full_2048_50" and r.get("masks"):
            for m in ("M0", "M1", "M2", "M3", "M4"):
                if m in r["masks"] and r["masks"][m].get("intact_stroke_mae_vs_before") is not None:
                    p1_mask_drift.append((f"F5 {m}", float(r["masks"][m]["intact_stroke_mae_vs_before"]), "#10b981" if m in ("M2", "M4") else "#f59e0b"))

    p4_ok_wall = [
        (r["job_id"], float(r["wall_seconds"]), "#8b5cf6" if r.get("kind") == "full_draft_local_hd" else ("#06b6d4" if r.get("kind") == "local_ar" else "#3b82f6"))
        for r in p4_rows
        if r.get("status") == "ok" and r.get("wall_seconds") is not None
    ]

    html_parts = [
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>",
        "<title>Full Pipeline 16h Report</title>",
        "<style>body{font-family:system-ui,-apple-system,sans-serif;background:#0b1120;color:#e5e7eb;max-width:1280px;margin:0 auto;padding:24px;}h1,h2{color:#f9fafb;}table{border-collapse:collapse;width:100%;margin:12px 0 28px;font-size:12px;}th,td{border:1px solid #374151;padding:6px 8px;text-align:left;}th{background:#1f2937;}tr:nth-child(even){background:#111827;}.ok{color:#34d399;}.fail{color:#f87171;}</style></head><body>",
        "<h1>Full Pipeline 16h 实验报告</h1>",
        f"<p>GPU Jobs: {len(p1_rows)+len(p2_rows)+len(p3_rows)+len(p4_rows)} | Agent Rollouts: {len(rollouts)} | Gate Replays: {len(replays)}</p>",
        "<h2>P1 Full AR 优化 (耗时与完好笔画保护)</h2>",
        _svg_bar_chart("P1 Full AR Wall Time (s)", p1_ok_wall, "s"),
        _svg_bar_chart("P1 M0-M4 Intact Stroke MAE vs Before (lower better)", p1_mask_drift, ""),
    ]
    if p4_ok_wall:
        html_parts += [
            "<h2>P4 Local vs Full 对比</h2>",
            _svg_bar_chart("P4 Wall Time (s)", p4_ok_wall, "s"),
        ]

    # GPU tables
    def _render_gpu_table(title: str, rows: list[dict[str, Any]]) -> str:
        if not rows:
            return ""
        t = [f"<h2>{html.escape(title)}</h2><table><tr><th>Job</th><th>Kind</th><th>Status</th><th>Size/Steps</th><th>SDPA/Chunk</th><th>Acc/ROI</th><th>Wall(s)</th><th>Peak(GiB)</th><th>M2/M4 Drift</th><th>PSNR/SSIM</th></tr>"]
        for r in rows:
            st_cls = "ok" if r.get("status") == "ok" else "fail"
            masks = r.get("masks") or {}
            drift = ""
            psnr = ""
            if masks:
                drift = " / ".join(f"{m}:{masks[m].get('intact_stroke_mae_vs_before')}" for m in ("M0", "M2", "M4") if m in masks)
                ref_m = masks.get("M4") or masks.get("M2") or masks.get("M0") or {}
                if ref_m.get("dmg_psnr") is not None:
                    psnr = f"{ref_m.get('dmg_psnr')} / {ref_m.get('dmg_ssim')}"
            else:
                mm = r.get("metrics") or r.get("metrics_M0") or {}
                drift = str(mm.get("intact_stroke_mae_vs_before", ""))
                if mm.get("dmg_psnr") is not None:
                    psnr = f"{mm.get('dmg_psnr')} / {mm.get('dmg_ssim')}"
            t.append(
                f"<tr><td>{html.escape(str(r.get('job_id','')))}</td><td>{html.escape(str(r.get('kind','')))}</td>"
                f"<td class='{st_cls}'>{html.escape(str(r.get('status','')))}</td>"
                f"<td>{r.get('max_size','')}/{r.get('num_timesteps','')}</td>"
                f"<td>{html.escape(str(r.get('sdpa_backends','')))} / {r.get('query_chunk','')}</td>"
                f"<td>{r.get('accepted_count','')}/{r.get('roi_count','')}</td>"
                f"<td>{r.get('wall_seconds','')}</td><td>{r.get('peak_allocated_gib','')}</td>"
                f"<td>{html.escape(drift)}</td><td>{html.escape(psnr)}</td></tr>"
            )
        t.append("</table>")
        return "\n".join(t)

    html_parts.append(_render_gpu_table("P1 Full AR Optimization", p1_rows))
    html_parts.append(_render_gpu_table("P2 Full Pipeline Matrix", p2_rows))
    html_parts.append(_render_gpu_table("P3 Holdout Validation", p3_rows))
    html_parts.append(_render_gpu_table("P4 Local Comparison", p4_rows))

    if rollouts:
        html_parts.append("<h2>Agent Rollouts 汇总</h2><table><tr><th>Wave</th><th>Name</th><th>Strategy</th><th>Sub</th><th>Simp</th><th>Calls</th><th>Rounds</th><th>Wall(s)</th><th>Man Prec/Cov/Acc</th><th>HSR OK/Prec/Cov</th></tr>")
        for s in rollouts:
            me = s.get("manual_eval") or {}
            he = s.get("hsr_eval") or {}
            html_parts.append(
                f"<tr><td>{html.escape(str(s.get('_wave','')))}</td><td>{html.escape(str(s.get('name','')))}</td>"
                f"<td>{html.escape(str(s.get('strategy','')))}</td><td>{s.get('submit_count','')}</td>"
                f"<td>{s.get('simplified_only_count','')}</td><td>{s.get('vlm_calls','')}</td>"
                f"<td>{s.get('rounds_run','')}</td><td>{s.get('wall_seconds','')}</td>"
                f"<td>{me.get('manual_submit_precision','')}/{me.get('manual_damage_coverage','')}/{me.get('manual_char_accuracy_of_submitted','')}</td>"
                f"<td>{he.get('submitted_correct','')}/{he.get('submit_precision','')}/{he.get('correct_submit_coverage','')}</td></tr>"
            )
        html_parts.append("</table>")

    html_parts.append("</body></html>")
    (out_dir / "comparison.html").write_text("\n".join(html_parts), encoding="utf-8")

    # Markdown summary stub
    md = [
        "# Full Pipeline 16h 实验汇总",
        "",
        f"- GPU jobs: {len(p1_rows)+len(p2_rows)+len(p3_rows)+len(p4_rows)} (P1={len(p1_rows)}, P2={len(p2_rows)}, P3={len(p3_rows)}, P4={len(p4_rows)})",
        f"- Agent rollouts: {len(rollouts)}",
        f"- Offline gate replays: {len(replays)}",
        "",
        "## P1 Key Results",
        "",
        "| Job | Size/Steps | SDPA/Chunk | Wall (s) | Peak (GiB) | Status |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in p1_rows:
        md.append(f"| {r.get('job_id')} | {r.get('max_size')}/{r.get('num_timesteps')} | {r.get('sdpa_backends')}/{r.get('query_chunk')} | {r.get('wall_seconds')} | {r.get('peak_allocated_gib')} | {r.get('status')} |")
    if rollouts:
        md += [
            "",
            "## Agent Rollouts",
            "",
            "| Wave | Name | Strategy | Sub | Simp | Calls | Wall (s) | Man Prec/Cov/Acc | HSR OK/Prec |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for s in rollouts:
            me = s.get("manual_eval") or {}
            he = s.get("hsr_eval") or {}
            md.append(
                f"| {s.get('_wave','')} | {s.get('name')} | {s.get('strategy')} | {s.get('submit_count')} | "
                f"{s.get('simplified_only_count')} | {s.get('vlm_calls')} | {s.get('wall_seconds')} | "
                f"{me.get('manual_submit_precision')}/{me.get('manual_damage_coverage')}/{me.get('manual_char_accuracy_of_submitted')} | "
                f"{he.get('submitted_correct')}/{he.get('submit_precision')} |"
            )
    (out_dir / "FINAL_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[report] wrote {out_dir / 'metrics.csv'}, {out_dir / 'comparison.html'}, {out_dir / 'FINAL_REPORT.md'}")


if __name__ == "__main__":
    main()
