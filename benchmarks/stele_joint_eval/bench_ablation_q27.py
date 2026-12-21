"""Whole-image ablation with a single VLM backend (Qwen3.8-27B on GPU2).

Question: with the model fixed, how much does each agent component contribute
to whole-image character accuracy? Arms (all downstream of the same reads):

  FULL        elastic grid + align + anchor bridge + cross-col bridge + local verify
  -ELASTIC    rigid uniform grid instead of elastic grid (everything else identical)
  -ALIGN      no retrieval/alignment at all (prediction = visual consensus)
  -BRIDGE     alignment only (no anchor bridge, no cross-col bridge)
  -CROSSCOL   alignment + anchor bridge, no cross-col tail bridge
  -LOCALVER   FULL minus the local-verify re-read stage

Metrics (one sentence each):
  M1 whole-image accuracy : fraction of GT body cells (C02-C28 with a GT char)
                            whose final predicted char equals GT.
  M3 blank non-false-alarm: fraction of GT-empty & visually-blank body cells
                            whose final prediction is empty.
Prediction per cell: aligned source char if aligned, else consensus visual char, else "".
Column reads are cached per (page, grid) and reused across downstream arms.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8
from benchmarks.stele_joint_eval.edge_agent_v9 import bridge_anchored_gaps_v9, bridge_cross_col_tails_v9
from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever
from benchmarks.stele_joint_eval.agent_v5_core import (
    _sim,
    retrieve_and_align,
    select_disputed,
    update_visual_consensus,
)
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import (
    _add_observation,
    _read_cell,
    _read_column_half,
    _verify_cell_with_candidates,
)

Q27_EP = "http://127.0.0.1:8004/v1"
Q27_MD = "/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf"
CHUNKS = "/root/eval_work/results/qwen38_27b/_merged_chunks.jsonl"


class Recorder:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, row: dict) -> None:
        row["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False)[:400], flush=True)


def read_columns_q27h(img: Image.Image, cells: list[dict], cache: dict, grid_key: str) -> list[dict]:
    """Production Q27H column reads (red-numbered halves), cached per (grid,col,half)."""
    by_col: dict[int, list[dict]] = {}
    for c in cells:
        by_col.setdefault(int(c["column"]), []).append(c)

    def _half(col_id, rs, re_):
        key = (grid_key, col_id, rs, re_)
        if key in cache:
            return col_id, rs, cache[key]
        c_list = sorted(by_col[col_id], key=lambda x: int(x["row"]))
        rows = _read_column_half(Q27_EP, Q27_MD, img, c_list, rs, re_, tool="edge", api_key="")
        cache[key] = rows
        return col_id, rs, rows

    jobs = []
    for col_id in sorted(by_col):
        c_list = sorted(by_col[col_id], key=lambda x: int(x["row"]))
        n = len(c_list)
        mid = (n + 1) // 2
        for rs, re_ in [(1, mid), (mid + 1, n)]:
            if rs <= re_:
                jobs.append((col_id, rs, re_))
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_half, c, rs, re_): (c, rs, re_) for c, rs, re_ in jobs}
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as exc:
                print(f"column read failed {futs[fut]}: {exc}", flush=True)
    # apply cached observations onto a deepcopy
    out = copy.deepcopy(cells)
    by_r_idx = {(int(c["column"]), int(c["row"])): c for c in out}
    for (col_id, rs, re_), rows in [(k[1:], v) for k, v in cache.items() if k[0] == grid_key]:
        by_r = {int(r["row"]): r for r in rows if isinstance(r, dict)}
        for r in range(rs, re_ + 1):
            c = by_r_idx.get((col_id, r))
            if c is not None and r in by_r:
                _add_observation(c, f"col{col_id:02d}_r{r:02d}", "column_read", by_r[r])
    update_visual_consensus(out)
    return out


def doc_window_text(retriever_docs, best, cells) -> str:
    """Same overlapping chunk window as server.py (~1980 chars around the aligned page)."""
    doc_cs = sorted([d for d in retriever_docs if d.get("doc_id") == best.doc_id],
                    key=lambda d: str(d.get("chunk_id") or ""))
    if not doc_cs:
        return ""
    best_cid = getattr(best, "chunk_id", None)
    c_idx = next((i for i, d in enumerate(doc_cs) if best_cid and d.get("chunk_id") == best_cid), None)
    if c_idx is None:
        aln_probe = "".join(str((c.get("alignment") or {}).get("character") or "") for c in cells)
        c_idx = max(range(len(doc_cs)),
                    key=lambda i: sum(1 for k in range(0, max(1, len(aln_probe) - 3), 2)
                                      if aln_probe[k:k + 4] in (doc_cs[i].get("text") or "")))
    win = doc_cs[max(0, c_idx - 2):min(len(doc_cs), c_idx + 6)]
    merged = ""
    for wd in win:
        wt = str(wd.get("text") or "")
        if not merged:
            merged = wt
            continue
        max_ov = min(220, len(merged), len(wt))
        ov_len = 0
        for ol in range(max_ov, 15, -1):
            if merged.endswith(wt[:ol]):
                ov_len = ol
                break
        merged += wt[ov_len:]
    return merged


def local_verify(img: Image.Image, cells: list[dict], cache: dict, grid_key: str) -> None:
    disputed = select_disputed(cells, set(), 12, allow_recheck=False)
    if not disputed:
        return

    def _do(cell):
        vis = cell.get("visual_char")
        hyp = (cell.get("alignment") or {}).get("character")
        dgl_flag = bool((cell.get("dgl_draft") or {}).get("damaged"))
        cands_key = (grid_key, cell["cell_id"], vis or "", hyp or "")
        if cands_key in cache:
            return cell, cache[cands_key]
        if (vis and hyp and _sim(vis) != _sim(hyp)) or (dgl_flag and hyp):
            raw = _verify_cell_with_candidates(Q27_EP, Q27_MD, img, cell, "adaptive", "", 0.12)
            src = "verify_recheck"
        else:
            raw = _read_cell(Q27_EP, Q27_MD, img, cell, "adaptive", "", 0.12)
            src = "local_crop"
        cache[cands_key] = (src, raw)
        return cell, (src, raw)

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_do, c): c for c in disputed}
        for fut in as_completed(futs):
            try:
                cell, (src, raw) = fut.result()
                _add_observation(cell, f"{src}_{cell['cell_id']}", src, raw)
                update_visual_consensus([cell])
            except Exception as exc:
                print(f"local verify skipped {futs[fut]['cell_id']}: {exc}", flush=True)


def pred_char(cell: dict) -> str:
    a = cell.get("alignment") or {}
    ch = a.get("source_character") or a.get("character") or ""
    if ch:
        return ch
    return cell.get("visual_char") or ""


def score_page(cells: list[dict], gt_by_cell: dict[str, str], ref_vis: dict[str, str]) -> dict:
    body = [c for c in cells if 2 <= int(c["column"]) <= 28]
    gt_cells = [c for c in body if gt_by_cell.get(c["cell_id"])]
    correct = sum(1 for c in gt_cells if pred_char(c) == gt_by_cell[c["cell_id"]])
    blanks = [c for c in body if not gt_by_cell.get(c["cell_id"]) and not ref_vis.get(c["cell_id"])]
    blank_ok = sum(1 for c in blanks if not pred_char(c))
    aligned_n = sum(1 for c in body if (c.get("alignment") or {}).get("character"))
    return {
        "M1_correct": correct, "M1_total": len(gt_cells),
        "M1_acc": round(correct / max(1, len(gt_cells)), 4),
        "M3_blank_ok": blank_ok, "M3_blank_total": len(blanks),
        "aligned": aligned_n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/root/bagel_exp/ablation")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out_dir / "results.jsonl")

    t_load = time.perf_counter()
    retriever = JointRetriever(Path(CHUNKS))
    print(f"retriever ready docs={len(retriever.docs)} in {time.perf_counter()-t_load:.1f}s", flush=True)

    pages = {
        "FS159": ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", "/root/Test/results/demo_jobs/fed92f3822/ledger.json"),
        "FS138": ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", "/root/Test/results/demo_jobs/d9b8786cb2/ledger.json"),
    }
    read_cache: dict = {}
    lv_cache: dict = {}

    for page_id, (img_path, ref_path) in pages.items():
        img = Image.open(img_path).convert("RGB")
        ref = json.loads(Path(ref_path).read_text(encoding="utf-8"))
        gt_by_cell = {}
        ref_vis = {}
        for c in ref["cells"]:
            a = c.get("alignment") or {}
            gt_by_cell[c["cell_id"]] = a.get("source_character") or a.get("character") or ""
            ref_vis[c["cell_id"]] = c.get("visual_char") or ""

        for grid_name, grid_kwargs in [
            ("elastic", dict(elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)),
            ("rigid", dict(elastic_x=False, elastic_y_strip=False, refine_col_tilt=False)),
        ]:
            t0 = time.perf_counter()
            grid = locate_grid_v8(img_path, **grid_kwargs)
            base_cells = read_columns_q27h(img, grid["cells"], read_cache, f"{page_id}:{grid_name}")
            read_s = round(time.perf_counter() - t0, 2)
            print(f"{page_id} grid={grid_name} cells={len(base_cells)} reads_s={read_s}", flush=True)

            # Alignment snapshot (shared by downstream arms on this grid)
            aligned_cells = copy.deepcopy(base_cells)
            update_visual_consensus(aligned_cells)
            align_res = retrieve_and_align(aligned_cells, retriever, extrapolate_boundaries=True)
            best = align_res.get("best")
            doc_text = doc_window_text(retriever.docs, best, aligned_cells) if best else ""
            print(f"{page_id}/{grid_name} align best={getattr(best,'doc_id',None)} score={getattr(best,'score',None)} docwin={len(doc_text)}", flush=True)

            def run_arm(arm_name, do_align, do_bridge, do_cross, do_local):
                if do_align:
                    cells_arm = copy.deepcopy(aligned_cells)
                    if do_bridge and doc_text:
                        bridge_anchored_gaps_v9(cells_arm, doc_text, doc_id=best.doc_id, max_gap=12)
                    if do_cross and doc_text:
                        bridge_cross_col_tails_v9(cells_arm, doc_text, doc_id=best.doc_id, max_gap=10)
                else:
                    cells_arm = copy.deepcopy(base_cells)
                if do_local:
                    local_verify(img, cells_arm, lv_cache, f"{page_id}:{grid_name}")
                sc = score_page(cells_arm, gt_by_cell, ref_vis)
                vis_correct = sum(1 for c in cells_arm
                                  if 2 <= int(c["column"]) <= 28 and gt_by_cell.get(c["cell_id"])
                                  and (c.get("visual_char") or "") == gt_by_cell[c["cell_id"]])
                rec.add({"task": "ablation", "page": page_id, "grid": grid_name, "arm": arm_name,
                         "reads_s": read_s, **sc, "vis_correct": vis_correct})

            if grid_name == "elastic":
                run_arm("FULL", True, True, True, True)
                run_arm("-ALIGN", False, False, False, True)
                run_arm("-BRIDGE(cross too)", True, False, False, True)
                run_arm("-CROSSCOL", True, True, False, True)
                run_arm("-LOCALVER", True, True, True, False)
            else:
                run_arm("FULL_rigid", True, True, True, True)
                run_arm("-ALIGN_rigid", False, False, False, True)

    print("DONE ablation ->", out_dir / "results.jsonl", flush=True)


if __name__ == "__main__":
    main()
