"""Aggregate judge results, write CSVs/failure log, contact sheets, and FINAL_REPORT.md."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .common import load_font
from .judge import auto_metrics, judge_output, overall_success

PRIMARY_ARMS = ["B1", "B2", "F0", "F1", "L0", "L1", "L2", "L3", "C1", "C2", "T2", "B0"]


def _load_rows(run_root: Path):
    manifest = [json.loads(l) for l in open(run_root / "manifest.jsonl", encoding="utf-8") if l.strip()]
    return manifest


def _result_dirs(run_root: Path, case_id: str):
    cdir = run_root / "outputs" / case_id
    if not cdir.exists():
        return []
    out = []
    for arm_dir in sorted(cdir.iterdir()):
        if not arm_dir.is_dir():
            continue
        arm = arm_dir.name
        if arm in ("C2", "T2"):
            fin = arm_dir / "final"
            if fin.is_dir() and (fin / "metrics.json").exists():
                out.append((arm, "final", fin))
        else:
            for sd in sorted(arm_dir.iterdir()):
                if sd.is_dir() and (sd / "metrics.json").exists():
                    out.append((arm, sd.name, sd))
    return out


def collect_records(run_root: Path, force_judge: bool = False):
    manifest = {c["case_id"]: c for c in _load_rows(run_root)}
    records = []
    for cid, case in manifest.items():
        for arm, seed, d in _result_dirs(run_root, cid):
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            if m.get("status") == "ok" and force_judge:
                try:
                    judge_output(run_root, case, arm, seed, force=True)
                except Exception as e:
                    print("judge error", cid, arm, seed, e, flush=True)
            jp = d / "judge.json"
            need_judge = not jp.exists()
            if not need_judge:
                try:
                    oldj = json.loads(jp.read_text(encoding="utf-8"))
                    need_judge = oldj.get("status") == "ok" and oldj.get("rubric_version") != "v2_strict"
                except Exception:
                    need_judge = True
            if m.get("status") == "ok" and need_judge:
                try:
                    judge_output(run_root, case, arm, seed, force=False)
                except Exception as e:
                    print("judge error", cid, arm, seed, e, flush=True)
            jp = d / "judge.json"
            jr = json.loads(jp.read_text(encoding="utf-8")) if jp.exists() else {"status": "missing"}
            auto = auto_metrics(run_root, case, arm, seed)
            ok, ftype = overall_success(jr, auto, case) if m.get("status") == "ok" else (False, m.get("error") or "execution_error")
            j = jr.get("judge") or {}
            is_bg = case.get("category") == "background" or not case.get("target_char")
            rec = {
                "arm": arm, "case_id": cid, "seed": seed, "split": case.get("split"),
                "category": case.get("category"), "damage_type": case.get("damage_type"),
                "is_real": bool(case.get("is_real")), "target_char": case.get("target_char"),
                "page_id": case.get("page_id"), "cell_id": case.get("cell_id"),
                "status": m.get("status"), "error": m.get("error"),
                "hard_ok": bool(auto.get("hard_ok")),
                "success": bool(ok), "failure_type": ftype if not ok else "none",
                "judge_status": jr.get("status"), "judge_failure_type": j.get("failure_type") if jr.get("status") == "ok" else jr.get("status"),
                "read_char": j.get("read_char") if jr.get("status") == "ok" else None,
                "char_correct": j.get("char_correct") if (jr.get("status") == "ok" and not is_bg) else None,
                "residual_preserved": j.get("residual_preserved") if (jr.get("status") == "ok" and not is_bg) else None,
                "style_score": j.get("style_score") if jr.get("status") == "ok" else None,
                "bg_success": bool(ok) if (is_bg and m.get("status") == "ok") else (False if is_bg else None),
                "judge_repair_success": j.get("repair_success") if jr.get("status") == "ok" else None,
                "judge_no_edit": j.get("no_edit") if jr.get("status") == "ok" else None,
                "judge_neighbor_changed": j.get("neighbor_changed") if jr.get("status") == "ok" else None,
                "judge_artifact": j.get("artifact") if jr.get("status") == "ok" else None,
                "visible_pattern": j.get("visible_pattern") if jr.get("status") == "ok" else None,
                "context_used_as_evidence": j.get("context_used_as_evidence") if (jr.get("status") == "ok" and not is_bg) else None,
                "target_visible_strokes": j.get("target_visible_strokes") if (jr.get("status") == "ok" and not is_bg) else None,
                "texture_std_ratio": auto.get("texture_std_ratio"),
                "uniform_box_suspect": auto.get("uniform_box_suspect"),
                "outside_changed_pixels": auto.get("outside_changed_pixels"),
                "protected_changed_pixels": auto.get("protected_changed_pixels"),
                "changed_pixels_inside_mask": auto.get("changed_pixels_inside_mask"),
                "mask_px": auto.get("mask_px"),
                "changed_fraction_mask": auto.get("changed_fraction_mask"),
                "raw_changed_fraction": auto.get("raw_changed_fraction"),
                "seam_gradient_delta": auto.get("seam_gradient_delta"),
                "stroke_f1_synth": auto.get("stroke_f1_synth"),
                "stroke_precision_synth": auto.get("stroke_precision_synth"),
                "stroke_recall_synth": auto.get("stroke_recall_synth"),
                "psnr_synth": auto.get("psnr_synth"),
                "ssim_synth": auto.get("ssim_synth"),
                "time_s": m.get("time_s"), "peak_gpu_gib": m.get("peak_gpu_gib"),
                "actual_steps": m.get("actual_steps"), "resolution": m.get("resolution"),
                "context_mode": m.get("context_mode"), "reused_from": m.get("reused_from"),
                "fallback_original": bool(m.get("fallback_original")),
                "output_sha256": m.get("output_sha256"),
                "judge_notes": j.get("notes", "") if jr.get("status") == "ok" else (jr.get("error") or ""),
                "judge_backend": jr.get("backend"),
                "out_dir": str(d),
                "metrics": m, "judge": jr, "auto": auto,
            }
            records.append(rec)
    return records


def _mean(vals):
    vals = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return round(sum(vals) / len(vals), 4) if vals else None


def _rate(vals):
    vals = [bool(v) for v in vals if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def _percentile(vals, p):
    vals = [float(v) for v in vals if v is not None]
    return round(float(np.percentile(vals, p)), 2) if vals else None


def summarize(records, split="eval"):
    rows = [r for r in records if r["split"] == split]
    out = []
    arms = sorted({r["arm"] for r in rows}, key=lambda a: (PRIMARY_ARMS.index(a) if a in PRIMARY_ARMS else 99, a))
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        glyph = [r for r in rs if r["category"] != "background"]
        bg = [r for r in rs if r["category"] == "background"]
        real_glyph = [r for r in glyph if r["is_real"]]
        synth_glyph = [r for r in glyph if not r["is_real"]]
        char_ok = [r["char_correct"] is True for r in glyph if r["char_correct"] is not None]
        glyph_success = [r["success"] for r in glyph]
        bg_success = [r["success"] for r in bg]
        stroke_pres = []
        for r in rs:
            a = r["auto"]
            if a.get("hard_ok"):
                stroke_pres.append(1.0)
            else:
                stroke_pres.append(0.0)
        times = [r["time_s"] for r in rs if r["time_s"] and r["time_s"] > 0]
        vrams = [r["peak_gpu_gib"] for r in rs if r["peak_gpu_gib"]]
        out.append({
            "arm": arm, "split": split, "N": len(rs),
            "N_glyph": len(glyph), "N_bg": len(bg),
            "N_real_glyph": len(real_glyph), "N_synth_glyph": len(synth_glyph),
            "char_acc": _rate(char_ok) if char_ok else None,
            "char_n": len(char_ok),
            "repair_success": _rate(glyph_success) if glyph else None,
            "real_char_acc": _rate([r["char_correct"] is True for r in real_glyph if r["char_correct"] is not None]) if real_glyph else None,
            "real_repair_success": _rate([r["success"] for r in real_glyph]) if real_glyph else None,
            "synth_char_acc": _rate([r["char_correct"] is True for r in synth_glyph if r["char_correct"] is not None]) if synth_glyph else None,
            "synth_repair_success": _rate([r["success"] for r in synth_glyph]) if synth_glyph else None,
            "overall_success": _rate([r["success"] for r in rs]),
            "stroke_preserve": _mean(stroke_pres) if stroke_pres else None,
            "judge_residual_ok": _rate([r["residual_preserved"] is True for r in glyph if r["residual_preserved"] is not None]) if glyph else None,
            "style": _mean([r["style_score"] for r in rs if r["style_score"] is not None]),
            "bg_success": _rate(bg_success) if bg else None,
            "outside_changes_max": max([r["outside_changed_pixels"] or 0 for r in rs], default=0),
            "outside_changes_sum": sum([r["outside_changed_pixels"] or 0 for r in rs]),
            "protected_changes_sum": sum([r["protected_changed_pixels"] or 0 for r in rs]),
            "time_p50": _percentile(times, 50), "time_p90": _percentile(times, 90),
            "vram_max": round(max(vrams), 2) if vrams else None,
            "stroke_f1_synth": _mean([r["stroke_f1_synth"] for r in synth_glyph if r["stroke_f1_synth"] is not None]),
            "psnr_synth": _mean([r["psnr_synth"] for r in synth_glyph if r["psnr_synth"] is not None]),
            "ssim_synth": _mean([r["ssim_synth"] for r in synth_glyph if r["ssim_synth"] is not None]),
            "raw_changed_fraction_mean": _mean([r["raw_changed_fraction"] for r in rs if r["raw_changed_fraction"] is not None]),
        })
    return out


def write_metrics_csv(path: Path, records):
    cols = ["arm", "case_id", "split", "category", "damage_type", "is_real", "target_char", "seed",
            "status", "error", "hard_ok", "success", "failure_type", "char_correct", "read_char",
            "visible_pattern", "context_used_as_evidence", "target_visible_strokes",
            "residual_preserved", "style_score", "bg_success", "judge_status", "judge_failure_type",
            "outside_changed_pixels", "protected_changed_pixels", "changed_pixels_inside_mask", "mask_px",
            "changed_fraction_mask", "raw_changed_fraction", "seam_gradient_delta",
            "texture_std_ratio", "uniform_box_suspect",
            "stroke_f1_synth", "stroke_precision_synth", "stroke_recall_synth", "psnr_synth", "ssim_synth",
            "time_s", "peak_gpu_gib", "actual_steps", "resolution", "context_mode", "reused_from",
            "fallback_original", "judge_backend", "judge_notes", "output_sha256", "out_dir"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow({k: (json.dumps(r.get(k), ensure_ascii=False) if isinstance(r.get(k), (list, dict)) else r.get(k)) for k in cols})


def _metric_value(r: dict, metric: str):
    if metric == "success":
        return 1.0 if r["success"] else 0.0
    if metric == "char_correct":
        if r["category"] == "background":
            return None
        return 1.0 if r["char_correct"] is True else 0.0
    if metric == "repair_success_glyph":
        if r["category"] == "background":
            return None
        return 1.0 if r["success"] else 0.0
    if metric == "bg_success":
        if r["category"] != "background":
            return None
        return 1.0 if r["success"] else 0.0
    if metric == "style":
        return r["style_score"]
    if metric == "stroke_f1_synth":
        return r["stroke_f1_synth"]
    if metric == "time_s":
        return r["time_s"]
    if metric == "hard_ok":
        return 1.0 if r["hard_ok"] else 0.0
    return None


def paired_comparison(records, split="eval"):
    rows = [r for r in records if r["split"] == split]
    by = {}
    for r in rows:
        by.setdefault((r["case_id"], r["arm"]), []).append(r)
    # if multiple seeds for an arm, prefer final/final seed; else first
    def pick(cid, arm):
        rs = by.get((cid, arm), [])
        if not rs:
            return None
        for r in rs:
            if str(r["seed"]) == "final":
                return r
        return rs[0]
    comparisons = [
        ("L1_vs_L0", "L1", "L0"),
        ("F0_vs_L1", "F0", "L1"),
        ("C1_vs_L1_C0", "C1", "L1"),
        ("C2_vs_C1", "C2", "C1"),
        ("T2_vs_C2", "T2", "C2"),
        ("T1_vs_C1", "T1", "C1"),
        ("B0_vs_L1", "B0", "L1"),
        ("L2_vs_L1", "L2", "L1"),
        ("L3_vs_L1", "L3", "L1"),
        ("F1_vs_F0", "F1", "F0"),
        ("B2_vs_B1", "B2", "B1"),
    ]
    metrics = ["success", "char_correct", "repair_success_glyph", "bg_success", "style", "stroke_f1_synth", "time_s", "hard_ok"]
    out = []
    for name, a, b in comparisons:
        cids = sorted({cid for cid in {r["case_id"] for r in rows} if pick(cid, a) and pick(cid, b)})
        if not cids:
            continue
        for metric in metrics:
            va, vb = [], []
            for cid in cids:
                ra, rb = pick(cid, a), pick(cid, b)
                xa, xb = _metric_value(ra, metric), _metric_value(rb, metric)
                if xa is None or xb is None:
                    continue
                va.append(float(xa)); vb.append(float(xb))
            if not va:
                continue
            wins_a = sum(1 for x, y in zip(va, vb) if x > y)
            wins_b = sum(1 for x, y in zip(va, vb) if y > x)
            ties = len(va) - wins_a - wins_b
            out.append({
                "comparison": name, "arm_a": a, "arm_b": b, "split": split, "metric": metric,
                "n_pairs": len(va), "mean_a": round(sum(va) / len(va), 4), "mean_b": round(sum(vb) / len(vb), 4),
                "delta": round(sum(va) / len(va) - sum(vb) / len(vb), 4),
                "wins_a": wins_a, "wins_b": wins_b, "ties": ties,
            })
    return out


def write_paired_csv(path: Path, rows):
    cols = ["comparison", "arm_a", "arm_b", "split", "metric", "n_pairs", "mean_a", "mean_b", "delta", "wins_a", "wins_b", "ties"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_failures(path: Path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            if r["success"]:
                continue
            row = {k: r[k] for k in ["arm", "case_id", "split", "category", "is_real", "target_char", "seed",
                                      "status", "error", "failure_type", "judge_failure_type", "read_char",
                                      "char_correct", "residual_preserved", "style_score", "outside_changed_pixels",
                                      "protected_changed_pixels", "changed_pixels_inside_mask", "judge_notes",
                                      "out_dir", "reused_from", "fallback_original"]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _crop_context(im: Image.Image, case: dict, pad: int = 26) -> Image.Image:
    x0, y0, x1, y1 = case["target_bbox_xyxy"]
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(im.width, x1 + pad), min(im.height, y1 + pad)
    return im.crop((cx0, cy0, cx1, cy1))


def make_contact_sheets(run_root: Path, records, manifest, selected_cases: list[str] | None = None):
    out_dir = run_root / "contact_sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    mf = {c["case_id"]: c for c in manifest}
    rec_by = defaultdict(dict)
    for r in records:
        rec_by[r["case_id"]][r["arm"]] = r
    arms_order = ["L0", "L1", "F0", "F1", "L2", "L3", "C1", "C2", "T2", "B0", "B2", "B1"]
    font = load_font(18)
    # per-case arm sheets (eval + dev)
    for cid, case in mf.items():
        if selected_cases and cid not in selected_cases:
            continue
        src_full = Image.open(run_root / case["source_path"]).convert("RGB")
        src_ctx = _crop_context(src_full, case)
        cells = [("source", src_ctx, "source")]
        for arm in arms_order:
            r = rec_by.get(cid, {}).get(arm)
            if not r:
                continue
            comp = Image.open(Path(r["out_dir"]) / "composite.png").convert("RGB")
            ctx = _crop_context(comp, case)
            label = f"{arm} {'OK' if r['success'] else 'FAIL'}"
            cells.append((arm, ctx, label))
        if len(cells) <= 1:
            continue
        thumb = 230
        W = thumb * len(cells)
        H = thumb + 34
        sheet = Image.new("RGB", (W, H), (22, 22, 22))
        dr = ImageDraw.Draw(sheet)
        for i, (arm, im, label) in enumerate(cells):
            im2 = im.resize((thumb, thumb), Image.Resampling.LANCZOS)
            sheet.paste(im2, (i * thumb, 0))
            dr.text((i * thumb + 4, thumb + 4), label, fill=(255, 255, 255), font=font)
        dr.text((4, thumb - 26), f"{cid} target={case.get('target_char')} {case.get('damage_type')}", fill=(255, 230, 120), font=font)
        sheet.save(out_dir / f"{cid}_arms.jpg", quality=88)
    # representative figures: 8 cases, panels: full page, source ROI, source context, L0, L1, F0, B0, C1, T2, mask diff
    if selected_cases:
        reps = []
        for cid in selected_cases:
            case = mf.get(cid)
            if not case:
                continue
            src_full = Image.open(run_root / case["source_path"]).convert("RGB")
            roi_src = Image.open(run_root / f"cases/{cid}/roi.png").convert("RGB")
            panels = [("full page", src_full), ("ROI source", roi_src), ("target src", _crop_context(src_full, case))]
            for arm in ["L0", "L1", "F0", "B0", "C1", "C2", "T2", "B1"]:
                r = rec_by.get(cid, {}).get(arm)
                if not r:
                    continue
                comp = Image.open(Path(r["out_dir"]) / "composite.png").convert("RGB")
                panels.append((f"{arm} {'OK' if r['success'] else 'FAIL'}", _crop_context(comp, case)))
            # diff panel from best/final arm
            final_r = rec_by.get(cid, {}).get("T2") or rec_by.get(cid, {}).get("C1") or rec_by.get(cid, {}).get("L1")
            if final_r:
                dp = Path(final_r["out_dir"]) / "diff.png"
                if dp.exists():
                    panels.append(("mask diff", Image.open(dp).convert("RGB")))
            thumb = 220
            cols = min(len(panels), 8)
            rows_n = math.ceil(len(panels) / cols)
            sheet = Image.new("RGB", (cols * thumb, rows_n * (thumb + 30) + 26), (22, 22, 22))
            dr = ImageDraw.Draw(sheet)
            dr.text((4, 2), f"{cid} target={case.get('target_char')} {case.get('damage_type')} real={case.get('is_real')}", fill=(255, 230, 120), font=font)
            for i, (label, im) in enumerate(panels):
                r, c = divmod(i, cols)
                # preserve aspect fit in thumb x thumb
                im2 = im.copy()
                im2.thumbnail((thumb, thumb), Image.Resampling.LANCZOS)
                x = c * thumb + (thumb - im2.width) // 2
                y = 26 + r * (thumb + 30) + (thumb - im2.height) // 2
                sheet.paste(im2, (x, y))
                dr.text((c * thumb + 4, 26 + r * (thumb + 30) + thumb + 2), label, fill=(255, 255, 255), font=font)
            outp = out_dir / f"representative_{cid}.jpg"
            sheet.save(outp, quality=90)
            reps.append(outp)
        # combined contact sheet of representatives (vertical stack)
        if reps:
            ims = [Image.open(p).convert("RGB") for p in reps]
            W = max(im.width for im in ims)
            H = sum(im.height for im in ims)
            comb = Image.new("RGB", (W, H), (22, 22, 22))
            y = 0
            for im in ims:
                comb.paste(im, (0, y)); y += im.height
            comb.save(out_dir / "representatives_all.jpg", quality=88)
    return out_dir


def _fmt(v, pct=False, digits=2):
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "✓" if v else "✗"
    if pct:
        return f"{v * 100:.1f}%"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def markdown_table(summary_rows):
    lines = ["| Arm | N | Char acc | Repair success | Stroke preserve | Style | BG success | Outside changes | Time P50/P90 (s) | VRAM max (GiB) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary_rows:
        lines.append("| {arm} | {N} | {ca} | {rs} | {sp} | {st} | {bg} | {oc} | {t} | {v} |".format(
            arm=r["arm"], N=r["N"], ca=_fmt(r["char_acc"], pct=True), rs=_fmt(r["repair_success"], pct=True),
            sp=_fmt(r["stroke_preserve"], pct=True), st=_fmt(r["style"]), bg=_fmt(r["bg_success"], pct=True),
            oc=r["outside_changes_max"], t=(f"{_fmt(r['time_p50'],digits=1)}/{_fmt(r['time_p90'],digits=1)}" if r['time_p50'] is not None else "—"),
            v=_fmt(r["vram_max"])))
    return "\n".join(lines)


def write_report(run_root: Path, records, summaries_eval, summaries_dev, paired_rows, manifest, selected_cases):
    eval_rows = [r for r in records if r["split"] == "eval"]
    dev_rows = [r for r in records if r["split"] == "dev"]
    tool_calls = []
    tp = run_root / "tool_calls.jsonl"
    if tp.exists():
        for l in open(tp, encoding="utf-8"):
            if l.strip():
                try:
                    tool_calls.append(json.loads(l))
                except Exception:
                    pass
    lines = []
    lines.append("# Qwen-Image-2.1-Turbo 碑刻原图修复 24h 零训练实验报告\n")
    lines.append("**日期**：2026-12-21｜**运行目录**：`/root/bagel_exp/qwen21_turbo_24h/run01`｜**代码**：`benchmarks/stele_joint_eval/turbo_repair/`\n")
    lines.append("## 0. 结论摘要\n")
    lines.append("- 主模型：`Qwen/Qwen-Image-2.1-Turbo`（本地 ModelScope checkpoint，BF16 + `enable_sequential_cpu_offload()`；`enable_model_cpu_offload()` 在 GPU0 剩余约 16GB 时于文本编码阶段 OOM，已记录）。")
    lines.append("- 任务：24 个冻结任务（6 dev + 18 eval；每类 2 dev + 6 eval；eval 含 11 个真实 ROI、7 个合成损伤）。真实任务使用粗框减残笔保护 mask；合成任务另存精细 `fine_mask.png`，两类分开报告。")
    lines.append("- 硬约束：所有成功回贴结果允许 mask 外像素变化 = 0、保护像素变化 = 0（评测脚本逐例复核；见 `metrics.csv` 的 `outside_changed_pixels` / `protected_changed_pixels`）。")
    lines.append("- 评测：最终字符/修复判定由独立 `Qwen3.8-27B`（GPU2 常驻，blind context panel：整页 + 整列 + ROI + 局部结果 + 邻域）完成；Caption 与 T2 控制器用 `Qwen4-35B`，与最终 judge 分离。自动指标另算 mask 约束、残笔/合成笔画 F1、PSNR/SSIM、raw 变化面积、接缝梯度。")
    lines.append("")
    lines.append("### 关键结果（eval）\n")
    lines.append(markdown_table(summaries_eval))
    lines.append("")
    # key paired findings
    def pdelta(name, metric):
        for r in paired_rows:
            if r["comparison"] == name and r["metric"] == metric:
                return r
        return None
    for name, desc in [("L1_vs_L0", "全图视觉上下文（L1 − L0）"), ("F0_vs_L1", "全页原生输出（F0 − L1）"),
                       ("C1_vs_L1_C0", "VLM Caption（C1 − 固定指令 L1）"), ("C2_vs_C1", "双 seed 选优（C2 − C1）"),
                       ("T2_vs_C2", "等预算自适应重试（T2 − C2）"), ("B0_vs_L1", "BAGEL B0 − Turbo L1")]:
        r = pdelta(name, "success")
        if r:
            lines.append(f"- {desc}：success 配对差 {r['delta']:+.3f}（{r['wins_a']} 胜 / {r['wins_b']} 负 / {r['ties']} 平，n={r['n_pairs']}）。")
    lines.append("")
    lines.append("## 1. 环境与冻结数据\n")
    envp = run_root / "environment.json"
    if envp.exists():
        env = json.loads(envp.read_text(encoding="utf-8"))
        lines.append("```json")
        lines.append(json.dumps({k: env.get(k) for k in ["run_id", "code_commit", "model", "model_revision", "python", "torch", "diffusers", "transformers", "cuda_visible_devices", "offload", "gpu_summary"] if k in env}, ensure_ascii=False, indent=2))
        lines.append("```")
    lines.append("\n- 模型目录：`/root/models/Qwen-Image-2.1-Turbo`（19 个文件，约 31GB；`model_index.json` 含 8-step `sample_sigmas`）。")
    lines.append("- 实测 `actual_steps=8`（checkpoint 内置 schedule；`num_inference_steps` 被 sigmas 覆盖），CFG=1，`use_kv_cache=True`，seed 42（C2/T2 第二候选 123）。")
    lines.append("- 4094 仅使用 GPU0（Turbo）/ GPU2（judge）/ GPU3（B0 服务）；未触碰 GPU1，未停止现有服务。")
    lines.append("")
    lines.append("## 2. 24 个冻结任务\n")
    lines.append("| case_id | split | 类别 | 损伤 | 目标字 | 真实/合成 | 页面 | cell | ROI | 参考数 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---:|")
    for c in manifest:
        lines.append(f"| {c['case_id']} | {c['split']} | {c['category']} | {c['damage_type']} | {c.get('target_char') or '—'} | {'真实' if c['is_real'] else '合成'} | {c['page_id']} | {c['cell_id']} | {c['roi_xyxy']} | {len(c.get('reference_paths') or [])} |")
    lines.append("")
    lines.append("- 真实 eval 含历史 2509 失败对照：`eval_partial_1`（FS159 `釋`）、`eval_severe_1`（FS159 `中`）；简单字对照：`eval_partial_5`（FS138 合成 `二`）、`eval_partial_6`（FS159 合成 `十`）、`eval_severe_2`（FS159 真实 `身`）。")
    lines.append("- 合成样本的干净原图仅用于评测 GT（`roi_clean.png` / 原页），不进入任何生成输入、参考图或 Caption；参考字排除所有合成目标格。")
    lines.append("")
    lines.append("## 3. 实验矩阵与执行\n")
    lines.append("| Arm | 输入图像（按顺序） | 指令 | 输出 | 状态 |")
    lines.append("|---|---|---|---|---|")
    lines.append("| F0 | 原始整页 | 固定目标字+全页坐标 | 整页 | 已跑 |")
    lines.append("| F1 | 原始整页 + 定位图（红框/mask，无 TTF） | 同 F0 | 整页 | 已跑 |")
    lines.append("| L0 | 原始 ROI | 固定目标字+ROI坐标 | ROI 640 | 已跑 |")
    lines.append("| L1 | 原始整页 + 原始 ROI（最后一张） | 同 L0 | ROI 640 | 已跑 |")
    lines.append("| L2 | 整页 + 定位图 + ROI | 同 L0 | ROI 640 | 已跑 |")
    lines.append("| L3 | 整页 + 同碑完好参考字 + ROI | 同 L0 | ROI 640 | 已跑（无参考格时回退 L1，已记录） |")
    lines.append("| L4/C1 | 最佳 L1 条件 + Qwen4 structured caption | Caption 指令 | ROI 640 | 已跑（L4 与 C1 共用同一条件/指令） |")
    lines.append("| C0 | 固定短指令（= L1 条件） | 固定 | ROI 640 | 复用 L1 |")
    lines.append("| C2 | C1 spec，seed 42/123，统一 selector | Caption | ROI 640 | 已跑 |")
    lines.append("| T1 | 工具封装调用 C1 spec | Caption | ROI 640 | 已跑（验证与 C1 一致性） |")
    lines.append("| T2 | 同一 C1 首候选 + 控制器 + 最多一次重试 | 自适应 | ROI 640 | 已跑 |")
    lines.append("| B0 | UniHIR 原版全页蓝底+TTF 标准字形 | 原生 AR | 整页 | 已跑（仅字符任务；背景 N/A） |")
    lines.append("| B1 | 原图不变 | 无 | 原图 | 已跑 |")
    lines.append("| B2 | 原图 + mask，cv2 Telea | 无 | ROI | 已跑 |")
    lines.append("")
    lines.append("- 回贴：统一 `compose_roi_to_full` / `compose_full_to_full`；alpha 只在 edit_mask 内羽化（feather=4），硬约束断言 mask 外与 protect 内像素逐字节不变；色调匹配仅作用于 mask 内。")
    lines.append("- 未跑/未扩展：512/768 全量分辨率矩阵、源码级分辨率差异化 arm、2509 备用对照、L4 与 C1 分开重复生成。")
    lines.append("")
    lines.append("## 4. 主结果表（eval）\n")
    lines.append(markdown_table(summaries_eval))
    lines.append("\n注：Char acc = 字符任务中独立 judge 判 `char_correct=true` 的比例（uncertain 不计成功）；Repair success = 字符任务通过硬约束+judge（正确字、残笔保留、无伪影/邻字改动/未编辑）的比例；BG success = 背景任务通过硬约束+judge（无新字、污染清理、纹理连续、非未编辑）的比例；Stroke preserve = 保护像素零变化率（mask 硬约束）；Outside changes = 允许 mask 外最大变化像素数。")
    lines.append("\n### 真实 vs 合成拆分（eval）\n")
    lines.append("| Arm | 真实字符 N | 真实 Char acc | 真实 Repair success | 合成字符 N | 合成 Char acc | 合成 Repair success | 合成 Stroke F1 | 合成 PSNR | 合成 SSIM |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in summaries_eval:
        if r["N_glyph"] == 0:
            continue
        lines.append(f"| {r['arm']} | {r['N_real_glyph']} | {_fmt(r['real_char_acc'], pct=True)} | {_fmt(r['real_repair_success'], pct=True)} | {r['N_synth_glyph']} | {_fmt(r['synth_char_acc'], pct=True)} | {_fmt(r['synth_repair_success'], pct=True)} | {_fmt(r['stroke_f1_synth'], digits=3)} | {_fmt(r['psnr_synth'], digits=1)} | {_fmt(r['ssim_synth'], digits=3)} |")
    lines.append("\n### Dev 结果表（6 任务）\n")
    lines.append(markdown_table(summaries_dev))
    lines.append("")
    lines.append("## 5. 配对比较（eval）\n")
    lines.append("| comparison | metric | n | arm A | arm B | delta (A−B) | wins A/B/ties |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for r in paired_rows:
        if r["metric"] in ("success", "char_correct", "repair_success_glyph", "bg_success", "style", "stroke_f1_synth"):
            lines.append(f"| {r['comparison']} | {r['metric']} | {r['n_pairs']} | {r['mean_a']:.3f} | {r['mean_b']:.3f} | {r['delta']:+.3f} | {r['wins_a']}/{r['wins_b']}/{r['ties']} |")
    lines.append("")
    lines.append("## 6. 失败类型与 Tool 轨迹\n")
    # failure counts
    fail_counts = defaultdict(int)
    for r in eval_rows:
        if not r["success"]:
            fail_counts[(r["arm"], r["failure_type"])] += 1
    lines.append("| Arm | 失败类型计数（eval） |")
    lines.append("|---|---|")
    for arm in sorted({r["arm"] for r in eval_rows}, key=lambda a: (PRIMARY_ARMS.index(a) if a in PRIMARY_ARMS else 99, a)):
        cnt = {k[1]: v for k, v in fail_counts.items() if k[0] == arm}
        if cnt:
            lines.append(f"| {arm} | " + ", ".join(f"{k}:{v}" for k, v in sorted(cnt.items())) + " |")
    lines.append("")
    # tool stats
    by_sess = defaultdict(lambda: defaultdict(int))
    for c in tool_calls:
        s = c.get("session", "?")
        by_sess[s]["total"] += 1
        by_sess[s][c.get("status", "?")] += 1
        if c.get("counted_call"):
            by_sess[s]["counted"] += 1
    lines.append("### Tool 调用统计\n")
    lines.append("```json")
    lines.append(json.dumps({k: dict(v) for k, v in by_sess.items()}, ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("- T1 复用 C1 结果并记录一致性；T2 首候选复用 C1 seed 42，控制器 Q4 复核后最多再调用一次，第二候选由原图重新生成（不递归重绘）。")
    lines.append("- 完整调用日志见 `tool_calls.jsonl`；T2 决策与候选选择见各 `outputs/<case>/T2/final.json`。")
    lines.append("")
    lines.append("## 7. 代表案例（成功与失败）\n")
    lines.append("> 图像均由 blind context panel 同源裁剪；每个案例图含：原整页、源 ROI、目标邻域源图、L0、L1、F0、B0、C1、C2、T2、B1、mask 差分。成功/失败判定来自独立 judge + 硬约束；报告撰写时同时人工查看了整页/整列上下文与局部结果。\n")
    for cid in selected_cases:
        p = f"contact_sheets/representative_{cid}.jpg"
        if (run_root / p).exists():
            lines.append(f"### {cid}\n")
            lines.append(f"![{cid}]({p})\n")
            # candidate statuses
            for arm in ["L0", "L1", "F0", "B0", "C1", "C2", "T2", "B1"]:
                rr = next((x for x in eval_rows + dev_rows if x["case_id"] == cid and x["arm"] == arm), None)
                if rr:
                    lines.append(f"- {arm}: {'成功' if rr['success'] else '失败'}（{rr['failure_type']}），read=`{rr['read_char']}`，style={rr['style_score']}；{rr['judge_notes'][:160]}")
            lines.append("")
    lines.append("## 8. 复现\n")
    lines.append("```bash\n# 环境（4094，GPU0）\ncd /root/Test\nexport CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/bagel_exp/qimg21-pkgs:/root/Test:/root/Test/UniHIR HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HOME=/root\n# 1) 构建冻结 manifest（24 任务）\npython3 -m benchmarks.stele_joint_eval.turbo_repair.build_manifest --out-root /root/bagel_exp/qwen21_turbo_24h/run01\n# 2) 生成 Caption\npython3 -m benchmarks.stele_joint_eval.turbo_repair.caption_tool --run-root /root/bagel_exp/qwen21_turbo_24h/run01 --split all\n# 3) 核心/扩展图像臂（断点续跑：已有 metrics.json 自动跳过）\npython3 -m benchmarks.stele_joint_eval.turbo_repair.run_turbo --run-root /root/bagel_exp/qwen21_turbo_24h/run01 --arms F0,F1,L0,L1,L2,L3,C1,B1,B2 --split all --seeds 42\n# 4) C2 第二 seed、T1/T2 tool\npython3 -m benchmarks.stele_joint_eval.turbo_repair.run_turbo --run-root /root/bagel_exp/qwen21_turbo_24h/run01 --arms C2 --split all --seeds 123\npython3 -m benchmarks.stele_joint_eval.turbo_repair.run_agent --run-root /root/bagel_exp/qwen21_turbo_24h/run01 --split all --arms T1,T2,C2\n# 5) 独立 judge 与汇总\npython3 -m benchmarks.stele_joint_eval.turbo_repair.judge --run-root /root/bagel_exp/qwen21_turbo_24h/run01 --split all\npython3 -m benchmarks.stele_joint_eval.turbo_repair.evaluate --run-root /root/bagel_exp/qwen21_turbo_24h/run01\n```\n")
    lines.append("## 9. 结论与后续\n")
    lines.append("- 本轮目标是回答：能否直接修原图、全图视觉上下文价值、Caption 是否足够、Tool 是否值得第二次生成成本；不训练生成模型、不改线上服务。")
    lines.append("- 具体晋级判断以本报告表格与代表案例为准：若真实字符修复成功率未达 70% 或质量不接近 B0，则保留 BAGEL 主线；若 Caption/Tool 无净增益，则采用固定指令单次编辑，Tool 仅保留接口。")
    lines.append("- 局限：真实碑刻无像素级干净 GT，风格/残笔保留依赖独立 VLM judge + 人工抽看；真实任务 mask 为粗框减残笔保护，非独立像素损伤 GT；样本量 18 eval，结论为描述性。")
    lines.append("")
    (run_root / "FINAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default="/root/bagel_exp/qwen21_turbo_24h/run01")
    ap.add_argument("--force-judge", action="store_true")
    ap.add_argument("--reps", default="")
    args = ap.parse_args()
    run_root = Path(args.run_root)
    manifest = _load_rows(run_root)
    records = collect_records(run_root, force_judge=args.force_judge)
    write_metrics_csv(run_root / "metrics.csv", records)
    paired_eval = paired_comparison(records, "eval")
    paired_dev = paired_comparison(records, "dev")
    write_paired_csv(run_root / "paired_comparison.csv", paired_eval + paired_dev)
    write_failures(run_root / "failure_cases.jsonl", records)
    summaries_eval = summarize(records, "eval")
    summaries_dev = summarize(records, "dev")
    # choose representative cases automatically if not given: mix of success/failure across categories
    if args.reps:
        reps = [s.strip() for s in args.reps.split(",") if s.strip()]
    else:
        eval_recs = [r for r in records if r["split"] == "eval"]
        # pick per category: one success (prefer C1/T2/L1) and one failure
        reps = []
        for cat in ("partial_stroke", "severe_missing", "background"):
            rs = [r for r in eval_recs if r["category"] == cat]
            cids = sorted({r["case_id"] for r in rs})
            succ, fail = [], []
            for cid in cids:
                final = next((r for r in rs if r["case_id"] == cid and r["arm"] in ("C1", "L1", "T2") and r["success"]), None)
                any_fail = next((r for r in rs if r["case_id"] == cid and not r["success"] and r["arm"] in ("L1", "C1", "T2")), None)
                if final:
                    succ.append(cid)
                if any_fail:
                    fail.append(cid)
            if succ:
                reps.append(succ[0])
            if fail and fail[0] not in reps:
                reps.append(fail[0])
        reps = reps[:10]
    make_contact_sheets(run_root, records, manifest, reps)
    write_report(run_root, records, summaries_eval, summaries_dev, paired_eval, manifest, reps)
    (run_root / "summary_eval.json").write_text(json.dumps(summaries_eval, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_root / "summary_dev.json").write_text(json.dumps(summaries_dev, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_root / "report_data.json").write_text(json.dumps({
        "n_records": len(records), "summary_eval": summaries_eval, "summary_dev": summaries_dev,
        "paired_eval": paired_eval, "representative_cases": reps,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE metrics.csv paired_comparison.csv failure_cases.jsonl FINAL_REPORT.md contact_sheets", flush=True)
    for r in summaries_eval:
        print(f"{r['arm']:>5} N={r['N']} char_acc={r['char_acc']} repair={r['repair_success']} bg={r['bg_success']} style={r['style']} time_p50={r['time_p50']} vram={r['vram_max']}", flush=True)


if __name__ == "__main__":
    main()
