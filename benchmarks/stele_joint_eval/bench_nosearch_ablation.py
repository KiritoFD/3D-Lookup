"""No-search tool ablation (single backend Qwen3.8-27B).

Question: with retrieval/alignment REMOVED entirely, what does each remaining
agent tool contribute to whole-image character accuracy (M1) and blank
non-false-alarm (M3)? Arms:
  N0 pure reads        : elastic grid + column reads + consensus (pred = visual char)
  N1 +local verify     : N0 + zoom re-reads of disputed cells (production logic)
  N2 +swap self-adjust : N1 + swap-invariant column box shifting before reads
  N3 rigid pure reads  : rigid grid, no elastic, no local verify
  N4 rigid + local     : rigid grid + local verify
Box quality: median centre error (px) vs ink-tight GT boxes, overall + flagged cols.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks.stele_joint_eval.agent_grid_tools import (
    apply_column_shift,
    audit_grid_columns,
    render_ab_col_pair,
    score_column_centering,
    select_best_column_shift_cv,
)
from benchmarks.stele_joint_eval.agent_v5_core import select_disputed, update_visual_consensus
from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import _add_observation, _read_cell, _read_column_half
from bench_frontend_vlm import chat_text, Q27_EP, Q27_MD  # reuse client (same dir on 4094)

CHOICE_RE = re.compile(r"\b([LR])\b")


class Recorder:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, row: dict) -> None:
        row["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False)[:420], flush=True)


def read_columns(img, cells, cache, cache_prefix):
    """Q27H half reads with cache keyed by (prefix,col,dx,rs,re). Returns new cells with obs+consensus."""
    by_col: dict[int, list[dict]] = {}
    for c in cells:
        by_col.setdefault(int(c["column"]), []).append(c)

    def _half(col_id, rs, re_, dx):
        key = (cache_prefix, col_id, dx, rs, re_)
        if key in cache:
            return cache[key]
        c_list = sorted(by_col[col_id], key=lambda x: int(x["row"]))
        rows = _read_column_half(Q27_EP, Q27_MD, img, c_list, rs, re_, tool="edge", api_key="")
        cache[key] = rows
        return rows

    jobs = []
    for col_id in sorted(by_col):
        c_list = sorted(by_col[col_id], key=lambda x: int(x["row"]))
        # dx signature: rounded mean shift of this column vs unshifted copy is encoded by caller via prefix;
        # here dx derived from first cell x0 parity is unreliable, so caller passes distinct cache_prefix per arm.
        n = len(c_list)
        mid = (n + 1) // 2
        for rs, re_ in [(1, mid), (mid + 1, n)]:
            if rs <= re_:
                jobs.append((col_id, rs, re_))
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_half, c, rs, re_, 0): (c, rs, re_) for c, rs, re_ in jobs}
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as exc:
                print(f"col read failed {futs[fut]}: {exc}", flush=True)
    out = copy.deepcopy(cells)
    idx = {(int(c["column"]), int(c["row"])): c for c in out}
    for (col_id, rs, re_) in jobs:
        rows = cache.get((cache_prefix, col_id, 0, rs, re_)) or []
        by_r = {int(r["row"]): r for r in rows if isinstance(r, dict)}
        for r in range(rs, re_ + 1):
            c = idx.get((col_id, r))
            if c is not None and r in by_r:
                _add_observation(c, f"col{col_id:02d}_r{r:02d}", "column_read", by_r[r])
    update_visual_consensus(out)
    return out


def local_verify(img, cells, cache, cache_prefix):
    disputed = select_disputed(cells, set(), 12, allow_recheck=False)
    if not disputed:
        return cells

    def _do(cell):
        key = (cache_prefix, cell["cell_id"], cell.get("visual_char") or "")
        if key in cache:
            return cell, cache[key]
        raw = _read_cell(Q27_EP, Q27_MD, img, cell, "adaptive", "", 0.12)
        cache[key] = ("local_crop", raw)
        return cell, ("local_crop", raw)

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_do, c): c for c in disputed}
        for fut in as_completed(futs):
            try:
                cell, (src, raw) = fut.result()
                _add_observation(cell, f"{src}_{cell['cell_id']}", src, raw)
                update_visual_consensus([cell])
            except Exception as exc:
                print(f"local verify skipped {futs[fut]['cell_id']}: {exc}", flush=True)
    return cells


def swap_adjust_columns(img, cells, max_cols=3):
    """Production §agent self-adjust: CV proposal + swap-invariant L/R judge (Qwen27). Returns (cells, applied_log)."""
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    pitch_x = 58.0
    # estimate pitch_x from cell widths
    widths = [c["bbox_px"][2] - c["bbox_px"][0] for c in cells]
    pitch_x = float(np.median(widths)) if widths else 58.0
    step = max(8, int(round(pitch_x * 0.18)))
    offsets = (-2 * step, -step, 0, step, 2 * step)
    flagged = audit_grid_columns(img, cells)
    by_col: dict[int, list[dict]] = {}
    for c in cells:
        by_col.setdefault(int(c["column"]), []).append(c)
    applied = []
    worst = sorted(flagged, key=lambda x: float(x.get("centering_ratio", 1.0)))[:max_cols]
    q_txt = (
        "左右两图 L 和 R 是同一竖列汉字的两种黄框位置。"
        "哪一个黄框**更居中包住该列白字、左右黑边更对称且不切字/不蹭邻列**？"
        '只输出JSON：{"choice":"L|R"}'
    )
    for item in worst:
        cid = int(item["column"])
        c_list = by_col.get(cid) or []
        if not c_list:
            continue
        before = score_column_centering(gray, c_list)["centering_ratio"]
        probe = select_best_column_shift_cv(gray, c_list, offsets, img.width)
        dx = int(probe["best_dx"])
        after = float(probe["best_ratio"])
        if dx == 0 or after < before * 1.08:
            continue
        trial = copy.deepcopy(c_list)
        apply_column_shift(trial, dx, img.width, reason="cv_prop")
        try:
            im1 = render_ab_col_pair(img, c_list, trial)
            im2 = render_ab_col_pair(img, trial, c_list)
            t1 = chat_text(Q27_EP, Q27_MD, "", q_txt, im1, max_tokens=80)
            t2 = chat_text(Q27_EP, Q27_MD, "", q_txt, im2, max_tokens=80)
        except Exception as exc:
            print(f"swap judge failed C{cid}: {exc}", flush=True)
            continue
        m1 = CHOICE_RE.search(t1 or ""); m2 = CHOICE_RE.search(t2 or "")
        p1 = m1.group(1) if m1 else "?"
        p2 = m2.group(1) if m2 else "?"
        if p1 == "R" and p2 == "L":
            apply_column_shift(c_list, dx, img.width, reason="agent_col_shift_qwen27_swap")
            applied.append({"column": cid, "dx": dx, "before": round(before, 3), "after": round(after, 3), "swap": f"{p1}/{p2}"})
    return cells, applied


def tight_gt_boxes(img_path, grid_cells):
    g = locate_grid_v8(img_path, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
    ink = g["materials"]["carved_ink"]
    tight = {}
    for c in g["cells"]:
        if not (2 <= int(c["column"]) <= 28):
            continue
        x0, y0, x1, y1 = [int(v) for v in c["bbox_px"]]
        sub = ink[y0:y1, x0:x1]
        ys, xs = np.where(sub)
        if len(xs) >= 12:
            tight[c["cell_id"]] = [int(x0 + np.percentile(xs, 2)), int(y0 + np.percentile(ys, 2)),
                                    int(x0 + np.percentile(xs, 98)), int(y0 + np.percentile(ys, 98))]
        else:
            tight[c["cell_id"]] = [x0, y0, x1, y1]
    return tight


def center_errs(cells, tight):
    errs = []
    for c in cells:
        if not (2 <= int(c["column"]) <= 28):
            continue
        tb = tight.get(c["cell_id"])
        if not tb:
            continue
        bb = c["bbox_px"]
        errs.append(float(np.hypot(0.5 * (bb[0] + bb[2]) - 0.5 * (tb[0] + tb[2]),
                                    0.5 * (bb[1] + bb[3]) - 0.5 * (tb[1] + tb[3]))))
    return float(np.median(errs)) if errs else None


def score(cells, gt_by_cell, ref_vis):
    body = [c for c in cells if 2 <= int(c["column"]) <= 28]
    gt_cells = [c for c in body if gt_by_cell.get(c["cell_id"])]
    correct = sum(1 for c in gt_cells if (c.get("visual_char") or "") == gt_by_cell[c["cell_id"]])
    blanks = [c for c in body if not gt_by_cell.get(c["cell_id"]) and not ref_vis.get(c["cell_id"])]
    blank_ok = sum(1 for c in blanks if not (c.get("visual_char") or ""))
    return correct, len(gt_cells), blank_ok, len(blanks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/root/bagel_exp/nosearch")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out_dir / "results.jsonl")
    read_cache: dict = {}
    lv_cache: dict = {}

    pages = {
        "FS159": ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", "/root/Test/results/demo_jobs/fed92f3822/ledger.json"),
        "FS138": ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", "/root/Test/results/demo_jobs/d9b8786cb2/ledger.json"),
    }
    for page_id, (img_path, ref_path) in pages.items():
        img = Image.open(img_path).convert("RGB")
        ref = json.loads(Path(ref_path).read_text(encoding="utf-8"))
        gt_by_cell, ref_vis = {}, {}
        for c in ref["cells"]:
            a = c.get("alignment") or {}
            gt_by_cell[c["cell_id"]] = a.get("source_character") or a.get("character") or ""
            ref_vis[c["cell_id"]] = c.get("visual_char") or ""
        tight = tight_gt_boxes(img_path, None)

        for grid_name, gkw in [("elastic", dict(elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)),
                               ("rigid", dict(elastic_x=False, elastic_y_strip=False, refine_col_tilt=False))]:
            grid = locate_grid_v8(img_path, **gkw)
            base = copy.deepcopy(grid["cells"])
            # N0/N3 pure reads
            t0 = time.perf_counter()
            cells_pure = read_columns(img, copy.deepcopy(base), read_cache, f"{page_id}:{grid_name}:pure")
            reads_s = round(time.perf_counter() - t0, 2)
            ok, tot, bok, btot = score(cells_pure, gt_by_cell, ref_vis)
            rec.add({"task": "nosearch", "page": page_id, "grid": grid_name, "arm": f"N0_pure_{grid_name}",
                     "M1_correct": ok, "M1_total": tot, "M1_acc": round(ok / max(1, tot), 4),
                     "M3_ok": bok, "M3_total": btot, "center_err_px": center_errs(cells_pure, tight), "reads_s": reads_s})
            # N1/N4 + local verify
            cells_lv = copy.deepcopy(cells_pure)
            local_verify(img, cells_lv, lv_cache, f"{page_id}:{grid_name}")
            ok, tot, bok, btot = score(cells_lv, gt_by_cell, ref_vis)
            rec.add({"task": "nosearch", "page": page_id, "grid": grid_name, "arm": f"N1_local_{grid_name}",
                     "M1_correct": ok, "M1_total": tot, "M1_acc": round(ok / max(1, tot), 4),
                     "M3_ok": bok, "M3_total": btot, "center_err_px": center_errs(cells_lv, tight), "reads_s": reads_s})
            if grid_name == "elastic":
                # N2 swap-adjust first, then fresh reads on shifted grid, then local verify
                cells_swap_base = copy.deepcopy(base)
                cells_swap_base, applied = swap_adjust_columns(img, cells_swap_base)
                print(f"{page_id} swap applied: {applied}", flush=True)
                cells_swap = read_columns(img, cells_swap_base, read_cache, f"{page_id}:elastic:swap")
                local_verify(img, cells_swap, lv_cache, f"{page_id}:elastic:swap")
                ok, tot, bok, btot = score(cells_swap, gt_by_cell, ref_vis)
                flagged_ids = [a["column"] for a in applied]
                # centre err on flagged cols only (vs all)
                sub_cells = [c for c in cells_swap if int(c["column"]) in flagged_ids]
                rec.add({"task": "nosearch", "page": page_id, "grid": grid_name, "arm": "N2_swap_local_elastic",
                         "M1_correct": ok, "M1_total": tot, "M1_acc": round(ok / max(1, tot), 4),
                         "M3_ok": bok, "M3_total": btot,
                         "center_err_px": center_errs(cells_swap, tight),
                         "center_err_flagged_px": center_errs(sub_cells, tight) if sub_cells else None,
                         "swap_applied": applied, "reads_s": reads_s})
    print("DONE nosearch ablation ->", out_dir / "results.jsonl", flush=True)


if __name__ == "__main__":
    main()
