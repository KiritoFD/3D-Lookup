"""Apply boundary extrapolation + outside-span visual-only fallback on an Agent v5 ledger.

Workflow:
  1. Reuse the matched corpus body span (middle) strictly anchored to retrieved literature.
  2. Extrapolate immediately adjacent same-column damaged head/tail cells (e.g. C28_R17 '三')
     from the continuation of the matched document ('boundary_extrapolation').
  3. For cells strictly outside the matched body span (leading/trailing columns such as title
     C01 or colophon C29), run blind visual-only VLM recognition (numbered full-column strip
     + per-cell close-ups for damaged cells), with ZERO corpus text injected.
  4. Finalize the ledger with `allow_ooc_visual=True` so high-confidence readable outside-span
     damaged cells are submitted with distinct provenance `submit_ooc_visual_only`, while blank
     stone / illegible noise / low-confidence guesses remain `hold`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.agent_v5_core import (  # noqa: E402
    AlignResult,
    compact,
    extrapolate_alignment_boundaries,
    finalize_ledger,
    matched_body_span,
    reconstruct_documents,
    to_simplified,
    update_visual_consensus,
)
from benchmarks.stele_joint_eval.chinese_variants import is_simplified_only  # noqa: E402
from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever  # noqa: E402
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import chat_json  # noqa: E402


def _render_numbered_column_strip(img: Image.Image, col_cells: list[dict], pad_x: int = 18) -> Image.Image:
    """Crop a vertical column strip and draw small row indices in a left gutter (outside glyphs)."""
    w, h = img.size
    x0 = max(0, min(c["bbox_px"][0] for c in col_cells) - pad_x)
    x1 = min(w, max(c["bbox_px"][2] for c in col_cells) + pad_x)
    y0 = max(0, min(c["bbox_px"][1] for c in col_cells) - 10)
    y1 = min(h, max(c["bbox_px"][3] for c in col_cells) + 10)
    raw_strip = img.crop((x0, y0, x1, y1))
    enh_strip = ImageOps.autocontrast(raw_strip.convert("L"), cutoff=1).convert("RGB")
    gutter = 42
    sw, sh = raw_strip.size
    # Place raw on left, autocontrast on right, row labels in gutter for crisp reading.
    canvas = Image.new("RGB", (gutter + sw * 2 + 12, sh), (24, 24, 24))
    canvas.paste(raw_strip, (gutter, 0))
    canvas.paste(enh_strip, (gutter + sw + 12, 0))
    draw = ImageDraw.Draw(canvas)
    for c in col_cells:
        cy = (c["bbox_px"][1] + c["bbox_px"][3]) // 2 - y0
        r = int(c["row"])
        draw.text((4, max(0, cy - 6)), f"R{r:02d}", fill=(255, 220, 100))
        by0 = c["bbox_px"][1] - y0
        draw.line([(gutter - 4, by0), (gutter, by0)], fill=(120, 200, 255), width=1)
    # Upscale 2x for small/faded stele title & colophon glyphs.
    return canvas.resize((canvas.width * 2, canvas.height * 2), Image.Resampling.LANCZOS)


def _render_ooc_cell_crop(img: Image.Image, cell: dict, pad_ratio: float = 0.20) -> Image.Image:
    w, h = img.size
    x0, y0, x1, y1 = cell["bbox_px"]
    px = int((x1 - x0) * pad_ratio)
    py = int((y1 - y0) * pad_ratio)
    cx0, cy0 = max(0, x0 - px), max(0, y0 - py)
    cx1, cy1 = min(w, x1 + px), min(h, y1 + py)
    raw = img.crop((cx0, cy0, cx1, cy1))
    enh = ImageOps.autocontrast(raw.convert("L"), cutoff=1).convert("RGB")
    rw, rh = raw.size
    canvas = Image.new("RGB", (rw * 2 + 8, rh), (20, 20, 20))
    canvas.paste(raw, (0, 0))
    canvas.paste(enh, (rw + 8, 0))
    return canvas.resize((canvas.width * 3, canvas.height * 3), Image.Resampling.LANCZOS)


def _ooc_read_column(endpoint: str, model: str, img: Image.Image, col_cells: list[dict]) -> dict[str, dict[str, Any]]:
    strip = _render_numbered_column_strip(img, col_cells)
    n_rows = len(col_cells)
    prompt = (
        "这是一张古籍碑刻拓片最边缘的单列竖排图（左为原图，右为增强图），"
        f"左侧标有行号 R01–R{n_rows:02d}（从上到下）。该列可能是卷题、页码、施主落款或空白边栏。\n"
        "请**严格只依据图中真实可见的笔画或残笔**逐格识读：\n"
        "1. 若该格为空白石面、无刻字或纯噪点，设 char=null, is_blank=true, status=\"blank\"。\n"
        "2. 若有明显残损但仍能从上下文和残笔合理辨认（如常见卷题字、落款常见字），输出繁体字并如实给出 conf(0~1)。\n"
        "3. 若完全磨灭无法辨认，设 char=null, is_blank=false, status=\"erased\", conf=0.0，**严禁凭空编造人名、地名或页码**。\n"
        '严格只输出单个JSON对象：{"rows":[{"row":1,"char":"繁体单字或null","is_blank":false,"status":"intact|partial|erased|blank","conf":0.0}]}'
    )
    res = chat_json(endpoint, model, prompt, strip, max_tokens=1200)
    out: dict[str, dict[str, Any]] = {}
    rows = res.get("rows") if isinstance(res, dict) else None
    if isinstance(rows, list):
        by_row = {int(c["row"]): c["cell_id"] for c in col_cells}
        for item in rows:
            if not isinstance(item, dict):
                continue
            try:
                r = int(item.get("row", -1))
            except (TypeError, ValueError):
                continue
            cid = by_row.get(r)
            if not cid:
                continue
            ch = item.get("char")
            ch = ch.strip() if isinstance(ch, str) and ch.strip() and ch.strip().lower() != "null" else None
            if ch and len(ch) != 1:
                ch = None
            out[cid] = {
                "view_id": f"ooc_col_{cid}",
                "source": "ooc_column_read",
                "observed_character": ch,
                "is_blank": bool(item.get("is_blank", False)),
                "status": str(item.get("status", "unknown")),
                "conf": float(item.get("conf", 0.0) or 0.0),
            }
    return out


def _ooc_read_cell(endpoint: str, model: str, img: Image.Image, cell: dict) -> dict[str, Any]:
    crop = _render_ooc_cell_crop(img, cell)
    prompt = (
        "这是碑刻边缘单个字格的盲识裁剪（左原图，右增强图）。\n"
        "请严格依据可见笔画判断该格：\n"
        "- 空白石面/纯噪点：char=null, is_blank=true, status=\"blank\"\n"
        "- 残损严重无法辨认：char=null, is_blank=false, status=\"erased\"\n"
        "- 可辨认单字（优先繁体）：输出该字、status(intact/partial) 及 conf(0~1)。\n"
        "**严禁猜测或编造。**\n"
        '严格只输出单个JSON对象：{"char":"繁体单字或null","is_blank":false,"status":"intact|partial|erased|blank","conf":0.0}'
    )
    res = chat_json(endpoint, model, prompt, crop, max_tokens=200)
    if not isinstance(res, dict):
        res = {}
    ch = res.get("char")
    ch = ch.strip() if isinstance(ch, str) and ch.strip() and ch.strip().lower() != "null" else None
    if ch and len(ch) != 1:
        ch = None
    return {
        "view_id": f"ooc_cell_{cell['cell_id']}",
        "source": "ooc_cell_read",
        "observed_character": ch,
        "is_blank": bool(res.get("is_blank", False)),
        "status": str(res.get("status", "unknown")),
        "conf": float(res.get("conf", 0.0) or 0.0),
    }


def _reconstruct_single_doc(chunks_path: Path, doc_id: str) -> dict[str, str]:
    chunks = []
    with chunks_path.open(encoding="utf-8") as f:
        for line in f:
            if f'"doc_id": "{doc_id}"' not in line and f'"doc_id":"{doc_id}"' not in line:
                continue
            d = json.loads(line)
            if d.get("doc_id") == doc_id:
                chunks.append(d)
    chunks.sort(key=lambda d: int(d["chunk_id"].rsplit("_c", 1)[1]) if "_c" in d["chunk_id"] else 0)
    raw = ""
    for d in chunks:
        piece = d.get("text") or ""
        if not piece:
            continue
        if not raw:
            raw = piece
            continue
        max_ov = min(len(raw), len(piece), 400)
        ov = 0
        for k in range(max_ov, 19, -1):
            if raw[-k:] == piece[:k]:
                ov = k
                break
        raw += piece[ov:]
    raw_compact = compact(raw)
    norm = to_simplified(raw_compact)
    src = raw_compact if len(raw_compact) == len(norm) else ""
    return {"doc_id": doc_id, "norm_text": norm, "source_text": src}


def _extrapolate_from_existing_alignment(cells: list[dict], chunks_path: Path) -> list[str]:
    span = matched_body_span(cells)
    if span is None:
        return []
    first_i, last_i = span
    first_al = cells[first_i].get("alignment") or {}
    last_al = cells[last_i].get("alignment") or {}
    doc_id = last_al.get("document_id") or first_al.get("document_id")
    if not doc_id:
        return []
    doc = _reconstruct_single_doc(chunks_path, doc_id)
    norm = doc["norm_text"]
    src = doc["source_text"]
    # Recover pairs with global document offsets from text_hypotheses rank=0 / matching alignment_id.
    pairs: list[tuple[int, int]] = []
    align_id = last_al.get("alignment_id") or ""
    for ci in range(first_i, last_i + 1):
        al = cells[ci].get("alignment") or {}
        if not al.get("character"):
            continue
        hyps = [h for h in (cells[ci].get("text_hypotheses") or []) if h.get("document_id") == doc_id and h.get("rank", 0) == 0]
        if hyps and int(hyps[0].get("document_offset", -1)) >= 0:
            pairs.append((ci, int(hyps[0]["document_offset"])))
    if not pairs:
        return []
    text_offset = 0
    best = AlignResult(
        score=float(last_al.get("alignment_score", 0.0)),
        pairs=pairs,
        text_offset=text_offset,
        doc_id=doc_id,
    )
    ext_idxs = extrapolate_alignment_boundaries(cells, best, norm, source_text=src or None, max_steps=2)
    return [cells[i]["cell_id"] for i in ext_idxs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--ledger", required=True, help="Existing Agent v5 ledger.json")
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8004/v1")
    ap.add_argument("--model", default="/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf")
    ap.add_argument("--gate-mode", default="dgl_assisted")
    ap.add_argument("--ooc-min-conf", type=float, default=0.72)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(args.image).convert("RGB")
    data = json.loads(Path(args.ledger).read_text(encoding="utf-8"))
    cells = copy.deepcopy(data["cells"])

    # Step 1: Boundary extrapolation inside the matched body document (same column only).
    t_ext = time.perf_counter()
    extrapolated_ids = _extrapolate_from_existing_alignment(cells, Path(args.chunks))
    t_ext_s = round(time.perf_counter() - t_ext, 2)
    print(f"[ooc] boundary extrapolated ({t_ext_s}s): {extrapolated_ids}", flush=True)
    for cid in extrapolated_ids:
        c = next(x for x in cells if x["cell_id"] == cid)
        print(f"      -> {cid}: align={(c.get('alignment') or {}).get('source_character')} vis={c.get('visual_char')} dgl={(c.get('dgl_draft') or {}).get('damaged')}", flush=True)

    # Step 2: Identify cells strictly outside the matched body span.
    span = matched_body_span(cells)
    ooc_cells: list[dict] = []
    if span is not None:
        ooc_cells = [c for i, c in enumerate(cells) if i < span[0] or i > span[1]]
    print(f"[ooc] body span={span} ({cells[span[0]]['cell_id']}..{cells[span[1]]['cell_id']}), outside cells={len(ooc_cells)}", flush=True)

    # Group outside cells by column and run blind OOC column reads.
    t_vlm = time.perf_counter()
    vlm_calls = 0
    by_col: dict[int, list[dict]] = {}
    for c in ooc_cells:
        by_col.setdefault(int(c["column"]), []).append(c)
    for col, c_list in sorted(by_col.items()):
        c_list.sort(key=lambda x: int(x["row"]))
        print(f"[ooc] column_read C{col:02d} ({len(c_list)} rows)", flush=True)
        col_obs = _ooc_read_column(args.endpoint, args.model, img, c_list)
        vlm_calls += 1
        for c in c_list:
            if c["cell_id"] in col_obs:
                c.setdefault("observations", []).append(col_obs[c["cell_id"]])
                o = col_obs[c["cell_id"]]
                print(f"      {c['cell_id']}: char={o['observed_character']} blank={o['is_blank']} st={o['status']} conf={o['conf']:.2f}", flush=True)

    # Run blind per-cell confirmation on damaged / DGL-flagged outside-span cells.
    targets = [
        c for c in ooc_cells
        if bool((c.get("dgl_draft") or {}).get("damaged"))
        or any(
            o.get("source") == "ooc_column_read" and o.get("status") in ("partial", "erased")
            for o in (c.get("observations") or [])
        )
    ]
    print(f"[ooc] cell_read targets={len(targets)}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_ooc_read_cell, args.endpoint, args.model, img, c): c for c in targets}
        for fut in as_completed(futs):
            c = futs[fut]
            obs = fut.result()
            c.setdefault("observations", []).append(obs)
            vlm_calls += 1
    t_vlm_s = round(time.perf_counter() - t_vlm, 2)

    # Step 3: Finalize ledger (middle strictly corpus-aligned, outside allowed visual-only!).
    update_visual_consensus(cells)
    ledger = finalize_ledger(
        cells,
        gate_mode=args.gate_mode,
        image_size=img.size,
        allow_ooc_visual=True,
        ooc_min_conf=args.ooc_min_conf,
    )
    subs = [s for s in ledger["slots"] if s["disposition"] == "submit"]
    ev_counts: dict[str, int] = {}
    for s in subs:
        ev = s.get("evidence_type", "unknown")
        ev_counts[ev] = ev_counts.get(ev, 0) + 1
    simp = [s["recovered_character"] for s in subs if is_simplified_only(s["recovered_character"])]

    ooc_report = []
    for c in ooc_cells:
        obs_c = [o for o in (c.get("observations") or []) if o.get("source") == "ooc_column_read"]
        obs_p = [o for o in (c.get("observations") or []) if o.get("source") == "ooc_cell_read"]
        ooc_report.append({
            "cell_id": c["cell_id"],
            "dgl_damaged": bool((c.get("dgl_draft") or {}).get("damaged")),
            "ooc_col": obs_c[-1] if obs_c else None,
            "ooc_cell": obs_p[-1] if obs_p else None,
            "disposition": c.get("disposition"),
            "recovered_character": c.get("recovered_character"),
            "evidence_type": c.get("evidence_type"),
            "ooc_decision_reason": c.get("ooc_decision_reason"),
        })

    summary = {
        "gate_mode": args.gate_mode,
        "ooc_min_conf": args.ooc_min_conf,
        "body_span_ids": [cells[span[0]]["cell_id"], cells[span[1]]["cell_id"]] if span else None,
        "extrapolated_ids": extrapolated_ids,
        "ooc_vlm_calls": vlm_calls,
        "extrapolate_seconds": t_ext_s,
        "ooc_vlm_seconds": t_vlm_s,
        "total_seconds": round(time.perf_counter() - t0, 2),
        "submit_count": len(subs),
        "evidence_counts": ev_counts,
        "simplified_only_count": len(simp),
        "simplified_chars": simp,
        "ooc_report": ooc_report,
    }
    (out_dir / "ledger.json").write_text(
        json.dumps({"cells": ledger["cells"], "slots": ledger["slots"], "summary": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ooc] DONE submit={len(subs)} ev={ev_counts} simp={len(simp)} vlm_calls={vlm_calls} total={summary['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
