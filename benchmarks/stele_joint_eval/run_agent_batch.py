"""Persistent retriever + large-scale upstream Agent rollout runner for P2 (U1-U4).

Loads JointRetriever once, runs cached column reads + varied decision strategies
(DGL-guided, Retrieval-guided, Residual verification, Selective correction,
Adaptive stopping) across real rubbings and synthetic steles, and runs 100+
offline gate replays without extra VLM calls.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.agent_v5_core import (  # noqa: E402
    GATE_MODES,
    _needs_s2t_verification,
    attach_dgl_draft,
    finalize_ledger,
    locate_grid,
    retrieve_and_align,
    select_disputed,
    update_visual_consensus,
    _sim,
)
from benchmarks.stele_joint_eval.chinese_variants import (  # noqa: E402
    is_same_char_cs,
    is_simplified_only,
    prefer_traditional_glyph,
)
from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever  # noqa: E402
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import (  # noqa: E402
    _add_observation,
    _eval_manual,
    _eval_vs_reference,
    _read_cell,
    _read_column_half,
    _verify_cell_with_candidates,
)


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union


def _parse_hsr_boxes(text_path: str, image_size: tuple[int, int]) -> list[dict]:
    import re
    text = Path(text_path).read_text(encoding="utf-8")
    final_idx = text.rfind("这张古籍图像")
    if final_idx >= 0:
        text = text[final_idx:]
    w, h = image_size
    boxes = []
    for m in re.finditer(r"<\|box_start\|>(\d+),(\d+),(\d+),(\d+),([^<]+)<\|box_end\|>", text):
        x1, y1, x2, y2 = (int(m.group(i)) for i in range(1, 5))
        ch = m.group(5).strip()
        if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000 and len(ch) == 1):
            continue
        boxes.append({
            "bbox": [int(x1 * w / 1000), int(y1 * h / 1000), int(x2 * w / 1000), int(y2 * h / 1000)],
            "char": ch,
        })
    return boxes


def _attach_hsr(cells: list[dict], hsr_boxes: list[dict], min_iou: float = 0.25) -> int:
    matched = 0
    for c in cells:
        c["hsr"] = None
    for hb in hsr_boxes:
        best = max(cells, key=lambda c: _iou(hb["bbox"], c["bbox_px"]))
        v = _iou(hb["bbox"], best["bbox_px"])
        if v >= min_iou:
            best["hsr"] = {"bbox": hb["bbox"], "char": hb["char"], "iou": round(v, 3)}
            matched += 1
    return matched


def _cells_from_public_meta(meta_path: str, image_size: tuple[int, int]) -> tuple[list[dict], dict]:
    """Build physical cells from public stele meta.json (no GT text or damage labels)."""
    data = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    slot_boxes = data.get("slot_boxes") or {}
    rows = int(data.get("rows", 0))
    cols = int(data.get("cols", 0))
    cells = []
    if isinstance(slot_boxes, dict):
        items = sorted(slot_boxes.items())
        for key, box in items:
            # Support keys like "C01_R01" or "r,c"
            if key.startswith("C") and "_R" in key:
                c_part, r_part = key.split("_R", 1)
                col_i, row_i = int(c_part[1:]), int(r_part)
                cid = key
            else:
                parts = key.replace("(", "").replace(")", "").split(",")
                row_i, col_i = int(parts[0]), int(parts[1])
                cid = f"C{col_i:02d}_R{row_i:02d}"
            x0, y0, x1, y1 = [int(round(v)) for v in box[:4]]
            cells.append({
                "cell_id": cid, "column": col_i, "row": row_i, "bbox_px": [x0, y0, x1, y1],
                "geometry_version": 1, "occupancy": "expected_glyph", "observations": [],
                "text_hypotheses": [], "alignment": None, "disposition": "unresolved",
            })
    elif isinstance(slot_boxes, list):
        # Cluster x-centers into RTL columns and y-centers into rows top-to-bottom.
        parsed = []
        for idx, s in enumerate(slot_boxes):
            if not isinstance(s, dict):
                continue
            box = s.get("bbox_px") or s.get("bbox")
            if not box or len(box) < 4:
                continue
            x0, y0, x1, y1 = [int(round(v)) for v in box[:4]]
            parsed.append((idx, s.get("slot_id", idx), [x0, y0, x1, y1], (x0 + x1) / 2.0, (y0 + y1) / 2.0))
        # Group into columns using horizontal tolerance = 0.45 * median width.
        widths = [p[2][2] - p[2][0] for p in parsed]
        tol_x = max(12.0, 0.45 * float(np.median(widths))) if widths else 20.0
        col_centers: list[float] = []
        for p in sorted(parsed, key=lambda t: -t[3]):  # RTL
            if not col_centers or abs(p[3] - col_centers[-1]) > tol_x:
                col_centers.append(p[3])
            else:
                col_centers[-1] = (col_centers[-1] + p[3]) / 2.0
        by_col: dict[int, list] = {}
        for p in parsed:
            col_i = min(range(len(col_centers)), key=lambda i: abs(p[3] - col_centers[i])) + 1
            by_col.setdefault(col_i, []).append(p)
        for col_i, items in sorted(by_col.items()):
            items.sort(key=lambda t: t[4])  # top-to-bottom
            for row_i, (_, sid, box, _, _) in enumerate(items, start=1):
                cid = f"C{col_i:02d}_R{row_i:02d}"
                cells.append({
                    "cell_id": cid, "slot_id": sid, "column": col_i, "row": row_i, "bbox_px": box,
                    "geometry_version": 1, "occupancy": "expected_glyph", "observations": [],
                    "text_hypotheses": [], "alignment": None, "disposition": "unresolved",
                })
        cols = cols or len(col_centers)
        rows = rows or max((len(v) for v in by_col.values()), default=0)
    cells.sort(key=lambda c: (c["column"], c["row"]))
    meta = {"image_size": list(image_size), "n_columns": cols, "n_rows": rows, "source": "public_meta_slot_boxes"}
    return cells, meta


def _prepare_base_cells(image_path: str, dgl_path: str | None, hsr_path: str | None, cache_col_path: str | None, endpoint: str, model: str, workers: int, column_tool: str = "edge", meta_path: str | None = None) -> tuple[Image.Image, list[dict], dict, int]:
    img = Image.open(image_path).convert("RGB")
    if meta_path and Path(meta_path).exists():
        cells, meta = _cells_from_public_meta(meta_path, img.size)
    else:
        grid = locate_grid(image_path)
        cells = grid["cells"]
        meta = grid["meta"]
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    med, bright = float(np.median(gray)), float(np.percentile(gray, 99.5))
    ink_th = med + 0.45 * max(1.0, bright - med)
    for c in cells:
        x0, y0, x1, y1 = c["bbox_px"]
        c["ink_fraction"] = round(float((gray[y0:y1, x0:x1] >= ink_th).mean()), 4)

    if dgl_path and Path(dgl_path).exists():
        dimg = Image.open(dgl_path)
        if dimg.mode != "L":
            drgb = dimg.convert("RGB")
            arr = np.asarray(drgb, dtype=np.int16)
            blue_px = int(((arr[:, :, 2] - np.maximum(arr[:, :, 0], arr[:, :, 1])) > 20).sum())
            amber_px = int(((np.minimum(arr[:, :, 0], arr[:, :, 1]) - arr[:, :, 2]) > 20).sum())
            dimg = Image.fromarray((255 - arr).astype(np.uint8)) if amber_px > blue_px * 2 else drgb
        internal_src = Image.fromarray(255 - np.asarray(img))
        meta["dgl_draft"] = attach_dgl_draft(cells, dimg, source_internal_img=internal_src, image_size=img.size)

    if hsr_path and Path(hsr_path).exists():
        meta["hsr_matched"] = _attach_hsr(cells, _parse_hsr_boxes(hsr_path, img.size))

    col_calls = 0
    if cache_col_path and Path(cache_col_path).exists():
        prev = json.loads(Path(cache_col_path).read_text(encoding="utf-8"))
        prev_by_id = {c["cell_id"]: c for c in prev["cells"]}
        for c in cells:
            if c["cell_id"] in prev_by_id:
                c["observations"] = [
                    copy.deepcopy(o) for o in prev_by_id[c["cell_id"]].get("observations", [])
                    if o.get("source") == "column_read"
                ]
    else:
        columns: dict[int, list[dict]] = {}
        for c in cells:
            columns.setdefault(c["column"], []).append(c)
        jobs = []
        for col, ccs in columns.items():
            ccs.sort(key=lambda c: c["row"])
            mid = (len(ccs) + 1) // 2
            jobs.append((col, 1, mid))
            if mid + 1 <= len(ccs):
                jobs.append((col, mid + 1, len(ccs)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_read_column_half, endpoint, model, img, columns[col], rs, re, column_tool): (col, rs, re) for col, rs, re in jobs}
            for fut in as_completed(futs):
                col, _, _ = futs[fut]
                for item in fut.result():
                    row = int(item["row"])
                    cell = next(c for c in columns[col] if c["row"] == row)
                    _add_observation(cell, f"col{col:02d}_r{row:02d}", "column_read", item)
        col_calls = len(jobs)
    update_visual_consensus(cells)
    return img, cells, meta, col_calls


def _build_u1_ledger(cells: list[dict], image_size: tuple[int, int], *, selective: bool = True) -> dict:
    """U1: Keep native HSR damage boxes/coverage; selectively override HSR chars only with strong evidence."""
    slots = []
    overrides = 0
    for c in cells:
        hsr = c.get("hsr")
        if not hsr:
            c["disposition"] = "intact"
            c["recovered_character"] = None
            continue
        hsr_ch = hsr["char"]
        align = c.get("alignment") or {}
        src_ch = align.get("source_character") or align.get("character")
        vis_ch = c.get("visual_char")
        hyps = c.get("text_hypotheses") or []
        alt_chars = {_sim(h["character"]) for h in hyps if h.get("character")}
        unique_ok = bool(src_ch) and (len(alt_chars) <= 1 or all(_sim(x) == _sim(src_ch) for x in alt_chars))

        chosen = hsr_ch
        decision = "native_hsr_keep"
        if unique_ok and not is_same_char_cs(hsr_ch, src_ch):
            if not selective:
                chosen = prefer_traditional_glyph([src_ch], allow_unambiguous_s2t=True) or hsr_ch
                decision = "agent_retrieval_override"
                overrides += 1
            else:
                # Selective correction: override HSR if alignment is unique AND either
                # visual agrees with retrieval OR HSR char doesn't match visual OR cell is aligned high-score.
                vis_agrees_ret = vis_ch is not None and is_same_char_cs(vis_ch, src_ch)
                vis_agrees_hsr = vis_ch is not None and is_same_char_cs(vis_ch, hsr_ch)
                score = float(align.get("alignment_score", 0.0))
                if vis_agrees_ret or (not vis_agrees_hsr and score >= 120.0):
                    chosen = prefer_traditional_glyph([src_ch, vis_ch] if vis_agrees_ret else [src_ch], allow_unambiguous_s2t=True) or hsr_ch
                    decision = "selective_override_visual_retrieval" if vis_agrees_ret else "selective_override_retrieval"
                    overrides += 1
        elif is_same_char_cs(hsr_ch, src_ch):
            # Harmonize simplified HSR char to Traditional source glyph if any.
            cand = prefer_traditional_glyph([hsr_ch, src_ch], allow_unambiguous_s2t=True)
            if cand and cand != hsr_ch and not is_simplified_only(cand):
                chosen = cand
                decision = "native_hsr_trad_norm"
        elif is_simplified_only(hsr_ch):
            # Normalize unambiguous simplified-only HSR glyph even without matching alignment.
            vis_same = [vis_ch] if (vis_ch and is_same_char_cs(vis_ch, hsr_ch)) else []
            cand = prefer_traditional_glyph([hsr_ch, *vis_same], allow_unambiguous_s2t=True)
            if cand and cand != hsr_ch and not is_simplified_only(cand):
                chosen = cand
                decision = "native_hsr_trad_norm"

        # Always keep exact HSR bbox when present (tighter than uniform lattice cell).
        gx0, gy0, gx1, gy1 = hsr["bbox"]
        bx0, by0, bx1, by1 = c["bbox_px"]
        cell_bbox = [min(bx0, gx0), min(by0, gy0), max(bx1, gx1), max(by1, gy1)]
        c["disposition"] = "submit"
        c["recovered_character"] = chosen
        c["evidence_type"] = decision
        slots.append({
            "cell_id": c["cell_id"],
            "bbox": cell_bbox,
            "cell_bbox": cell_bbox,
            "glyph_bbox": [gx0, gy0, gx1, gy1],
            "damage_type": "partial" if c.get("visual_char") else "erased",
            "hsr_character": hsr_ch,
            "observed_character": vis_ch,
            "recovered_character": chosen,
            "disposition": "submit",
            "evidence_type": decision,
            "confidence": float(c.get("visual_conf", 0.8)),
            "document_id": align.get("document_id"),
            "alignment_id": align.get("alignment_id"),
            "observations": c.get("observations") or [],
            "dgl_draft": c.get("dgl_draft"),
        })
    return {"slots": slots, "cells": cells, "submit_count": len(slots), "overrides": overrides}


def _build_u3_joint_ledger(cells: list[dict], image_size: tuple[int, int]) -> dict:
    """U3: Joint DGL + HSR + Agent localization: keep DGL/HSR consensus, add missed high-conf Agent, drop clean FP."""
    out = finalize_ledger(cells, gate_mode="dgl_assisted", image_size=image_size)
    # Also retain any HSR box with unique alignment that DGL didn't mark only if visual says damaged.
    slot_ids = {s["cell_id"] for s in out["slots"]}
    for c in cells:
        if c["cell_id"] in slot_ids:
            continue
        hsr = c.get("hsr")
        align = c.get("alignment") or {}
        if hsr and align.get("character") and c.get("visual_status") in ("partial", "erased", "obscured"):
            ch = prefer_traditional_glyph([align.get("source_character"), align.get("character")], allow_unambiguous_s2t=True)
            if ch:
                c["disposition"] = "submit"
                c["recovered_character"] = ch
                c["evidence_type"] = "u3_hsr_visual_rescue"
                gx0, gy0, gx1, gy1 = hsr["bbox"]
                bx0, by0, bx1, by1 = c["bbox_px"]
                cb = [min(bx0, gx0), min(by0, gy0), max(bx1, gx1), max(by1, gy1)]
                out["slots"].append({
                    "cell_id": c["cell_id"], "bbox": cb, "cell_bbox": cb, "glyph_bbox": [gx0, gy0, gx1, gy1],
                    "damage_type": "partial", "hsr_character": hsr["char"], "observed_character": c.get("visual_char"),
                    "recovered_character": ch, "disposition": "submit", "evidence_type": "u3_hsr_visual_rescue",
                    "confidence": float(c.get("visual_conf", 0.8)), "document_id": align.get("document_id"),
                    "alignment_id": align.get("alignment_id"), "observations": c.get("observations") or [],
                    "dgl_draft": c.get("dgl_draft"),
                })
    # Use tighter HSR glyph box when overlapping and contained in cell bbox.
    for s in out["slots"]:
        if s["disposition"] != "submit":
            continue
        cid = s["cell_id"]
        c = next((x for x in cells if x["cell_id"] == cid), None)
        if c and c.get("hsr"):
            gx0, gy0, gx1, gy1 = c["hsr"]["bbox"]
            bx0, by0, bx1, by1 = s["cell_bbox"]
            if bx0 <= gx0 and by0 <= gy0 and gx1 <= bx1 and gy1 <= by1:
                s["glyph_bbox"] = [gx0, gy0, gx1, gy1]
    out["submit_count"] = sum(1 for s in out["slots"] if s["disposition"] == "submit")
    return out


def _run_one_rollout(retriever: JointRetriever, img: Image.Image, base_cells: list[dict], cfg: dict, endpoint: str, model: str, workers: int, out_dir: Path, manual_gt: str = "", ref_path: str = "") -> dict:
    t0 = time.perf_counter()
    cells = copy.deepcopy(base_cells)
    out_dir.mkdir(parents=True, exist_ok=True)
    strategy = cfg["strategy"]
    rounds = int(cfg.get("rounds", 3))
    max_local = int(cfg.get("max_local", 45))
    tools = cfg.get("tools", ["adaptive", "edge", "unsharp"])
    pad = float(cfg.get("pad", 0.12))
    use_dgl = bool(cfg.get("dgl_guided", True))
    use_ret = bool(cfg.get("retrieval_guided", True))
    use_verify = bool(cfg.get("residual_verify", True))
    adaptive_stop = bool(cfg.get("adaptive_stop", True))
    recheck = bool(cfg.get("recheck", True))

    if not use_dgl:
        for c in cells:
            c.pop("dgl_draft", None)

    update_visual_consensus(cells)
    align_res = retrieve_and_align(cells, retriever) if use_ret else {"best": None}
    best = align_res.get("best")
    prev_score = best.score if best else 0.0
    prev_vis = {c["cell_id"]: c.get("visual_char") for c in cells}

    observed_local: set[str] = set()
    vlm_calls = 0
    rounds_run = 0
    no_gain = 0

    for rnd in range(1, rounds + 1):
        tool = tools[(rnd - 1) % len(tools)]
        disputed = select_disputed(cells, observed_local, max_local, allow_recheck=recheck)
        if not disputed:
            break
        rounds_run = rnd

        def _do(cell):
            vis = cell.get("visual_char")
            hyp = (cell.get("alignment") or {}).get("character")
            has_loc = cell["cell_id"] in observed_local
            conflict = bool(vis is not None and hyp is not None and _sim(vis) != _sim(hyp))
            dgl_flag = bool((cell.get("dgl_draft") or {}).get("damaged"))
            do_ver = use_verify and (has_loc or conflict or _needs_s2t_verification(cell) or (dgl_flag and hyp is not None))
            if do_ver:
                raw = _verify_cell_with_candidates(endpoint, model, img, cell, tool, "", pad)
                raw["_source"] = "verify_recheck"
            else:
                raw = _read_cell(endpoint, model, img, cell, tool, "", pad)
                raw["_source"] = "local_crop"
            return raw

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_do, c): c for c in disputed}
            for fut in as_completed(futs):
                c = futs[fut]
                raw = fut.result()
                src = raw.pop("_source", "local_crop")
                raw["_tool"] = tool
                _add_observation(c, f"{src}_{c['cell_id']}_r{rnd}_{tool}", src, raw)
                observed_local.add(c["cell_id"])
        vlm_calls += len(disputed)
        update_visual_consensus(cells)
        if use_ret:
            align_res = retrieve_and_align(cells, retriever)
            best = align_res.get("best")
        curr_score = best.score if best else 0.0
        curr_vis = {c["cell_id"]: c.get("visual_char") for c in cells}
        changed = sum(1 for k in curr_vis if curr_vis[k] != prev_vis.get(k))
        if adaptive_stop and changed == 0 and curr_score <= prev_score + 0.5:
            no_gain += 1
            if no_gain >= 1:
                break
        else:
            no_gain = 0
        prev_score = curr_score
        prev_vis = curr_vis

    if strategy == "U1_selective":
        ledger = _build_u1_ledger(cells, img.size, selective=True)
    elif strategy == "U1_full_override":
        ledger = _build_u1_ledger(cells, img.size, selective=False)
    elif strategy == "U3_joint":
        ledger = _build_u3_joint_ledger(cells, img.size)
    elif strategy == "U2_dgl_agent":
        ledger = finalize_ledger(cells, gate_mode="dgl_assisted", image_size=img.size)
    elif strategy == "U4_agent_only":
        ledger = finalize_ledger(cells, gate_mode=cfg.get("gate_mode", "col_or_local_erased"), image_size=img.size)
    else:
        ledger = finalize_ledger(cells, gate_mode=cfg.get("gate_mode", "dgl_assisted"), image_size=img.size)

    subs = [s for s in ledger["slots"] if s["disposition"] == "submit"]
    simp = [s["recovered_character"] for s in subs if is_simplified_only(s["recovered_character"])]
    summary = {
        "name": cfg["name"],
        "strategy": strategy,
        "config": cfg,
        "rounds_run": rounds_run,
        "vlm_calls": vlm_calls,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "alignment_score": round(best.score, 2) if best else 0.0,
        "alignment_doc": best.doc_id if best else None,
        "submit_count": len(subs),
        "simplified_only_count": len(simp),
        "overrides": ledger.get("overrides", 0),
    }
    if manual_gt and Path(manual_gt).exists():
        summary["manual_eval"] = _eval_manual(ledger["cells"], ledger, manual_gt)
    if ref_path and Path(ref_path).exists():
        summary["hsr_eval"] = _eval_vs_reference(ledger["cells"], ledger, ref_path)

    (out_dir / "ledger.json").write_text(json.dumps({"cells": ledger["cells"], "slots": ledger["slots"], "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8004/v1")
    ap.add_argument("--model", default="/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--manifest", required=True, help="JSON config describing target images and rollout arms")
    args = ap.parse_args()

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    t_ret = time.perf_counter()
    retriever = JointRetriever(Path(args.chunks))
    print(f"[batch] retriever loaded docs={retriever.num_docs} in {time.perf_counter()-t_ret:.1f}s", flush=True)

    all_summaries = []
    gate_replays = []
    base_cache = {}
    for target in spec["targets"]:
        tid = target["id"]
        print(f"[batch] preparing target {tid}", flush=True)
        img, base_cells, meta, col_calls = _prepare_base_cells(
            target["image"], target.get("dgl_path"), target.get("hsr_path"),
            target.get("cache_columns_from"), args.endpoint, args.model, args.workers,
            column_tool=target.get("column_tool", "edge"),
            meta_path=target.get("meta_path"),
        )
        base_cache[tid] = (img, base_cells, meta, col_calls, target)
        # Save fresh column cache for reuse
        cache_dir = out_root / "_caches"
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / f"{tid}_columns.json").write_text(
            json.dumps({"cells": base_cells, "meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    for arm in spec["arms"]:
        tid = arm["target"]
        img, base_cells, meta, col_calls, target = base_cache[tid]
        out_dir = out_root / arm["name"]
        if (out_dir / "summary.json").exists() and spec.get("resume", True):
            s = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            all_summaries.append(s)
            print(f"[batch] SKIP {arm['name']} (cached)", flush=True)
            led_path = out_dir / "ledger.json"
            if led_path.exists():
                led = json.loads(led_path.read_text(encoding="utf-8"))
                for gm in GATE_MODES:
                    re_out = finalize_ledger(copy.deepcopy(led["cells"]), gate_mode=gm, image_size=img.size)
                    subs = [x for x in re_out["slots"] if x["disposition"] == "submit"]
                    row = {
                        "rollout": arm["name"],
                        "target": tid,
                        "strategy": arm["strategy"],
                        "gate_mode": gm,
                        "submit_count": len(subs),
                        "simp_only": sum(1 for x in subs if is_simplified_only(x["recovered_character"])),
                    }
                    if target.get("manual_gt") and Path(target["manual_gt"]).exists():
                        me = _eval_manual(re_out["cells"], re_out, target["manual_gt"])
                        row.update({
                            "man_prec": me["manual_submit_precision"],
                            "man_cov": me["manual_damage_coverage"],
                            "man_ch_acc": me["manual_char_accuracy_of_submitted"],
                        })
                    if target.get("reference") and Path(target["reference"]).exists():
                        re_ref = _eval_vs_reference(re_out["cells"], re_out, target["reference"])
                        row.update({
                            "hsr_ok": re_ref["submitted_correct"],
                            "hsr_prec": re_ref["submit_precision"],
                            "hsr_cov": re_ref["correct_submit_coverage"],
                        })
                    gate_replays.append(row)
            continue
        print(f"[batch] START {arm['name']} target={tid} strategy={arm['strategy']}", flush=True)
        s = _run_one_rollout(
            retriever, img, base_cells, arm, args.endpoint, args.model, args.workers, out_dir,
            manual_gt=target.get("manual_gt", ""), ref_path=target.get("reference", ""),
        )
        all_summaries.append(s)
        print(f"[batch] DONE {arm['name']} sub={s['submit_count']} simp={s['simplified_only_count']} calls={s['vlm_calls']} wall={s['wall_seconds']}s man={s.get('manual_eval', {}).get('manual_submit_precision')}/{s.get('manual_eval', {}).get('manual_damage_coverage')}", flush=True)

        # Offline gate replays (zero extra VLM calls!)
        led = json.loads((out_dir / "ledger.json").read_text(encoding="utf-8"))
        for gm in GATE_MODES:
            re_out = finalize_ledger(copy.deepcopy(led["cells"]), gate_mode=gm, image_size=img.size)
            subs = [x for x in re_out["slots"] if x["disposition"] == "submit"]
            row = {
                "rollout": arm["name"],
                "target": tid,
                "strategy": arm["strategy"],
                "gate_mode": gm,
                "submit_count": len(subs),
                "simp_only": sum(1 for x in subs if is_simplified_only(x["recovered_character"])),
            }
            if target.get("manual_gt") and Path(target["manual_gt"]).exists():
                me = _eval_manual(re_out["cells"], re_out, target["manual_gt"])
                row.update({
                    "man_prec": me["manual_submit_precision"],
                    "man_cov": me["manual_damage_coverage"],
                    "man_ch_acc": me["manual_char_accuracy_of_submitted"],
                })
            if target.get("reference") and Path(target["reference"]).exists():
                re = _eval_vs_reference(re_out["cells"], re_out, target["reference"])
                row.update({
                    "hsr_ok": re["submitted_correct"],
                    "hsr_prec": re["submit_precision"],
                    "hsr_cov": re["correct_submit_coverage"],
                })
            gate_replays.append(row)

    (out_root / "rollouts_summary.json").write_text(json.dumps(all_summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "gate_replays.json").write_text(json.dumps(gate_replays, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[batch] ALL DONE rollouts={len(all_summaries)} gate_replays={len(gate_replays)}", flush=True)


if __name__ == "__main__":
    main()
