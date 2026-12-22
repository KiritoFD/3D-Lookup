"""Agent v5 runner: fixed physical cells -> column read -> retrieval/DP -> blind local loop."""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from benchmarks.stele_joint_eval.agent_v5_core import (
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
from benchmarks.stele_joint_eval.chinese_variants import prefer_traditional_glyph, s2t_candidates
from benchmarks.stele_joint_eval.image_tools import TOOLS, enhance
from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever
from benchmarks.text_recovery.corpus_builder import to_simplified
from stele3d.retrieval import compact


def _data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def chat_json(endpoint: str, model: str, prompt: str, img: Image.Image, max_tokens: int = 1500, api_key: str = "") -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": _data_uri(img)}},
        ]}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    message = data["choices"][0]["message"]
    content = message.get("content") or message.get("reasoning_content") or ""
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"VLM reply has no JSON: {content[:300]!r}")
    return json.loads(content[start:end + 1])


def _font(size: int = 18):
    try:
        return ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _column_half_image(img: Image.Image, col_cells: list[dict], row_start: int, row_end: int, tool: str = "autocontrast") -> Image.Image:
    """Column half crop with red row-number margin; row numbers are not text."""
    subset = [c for c in col_cells if row_start <= c["row"] <= row_end]
    x0 = min(c["bbox_px"][0] for c in subset)
    x1 = max(c["bbox_px"][2] for c in subset)
    y0 = min(c["bbox_px"][1] for c in subset)
    y1 = max(c["bbox_px"][3] for c in subset)
    pad = 12
    crop = img.crop((max(0, x0 - pad), max(0, y0 - pad), min(img.width, x1 + pad), min(img.height, y1 + pad)))
    crop = enhance(crop, tool)
    scale = max(1.0, 150 / max(1, crop.width))
    crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.Resampling.LANCZOS)
    margin = 64
    canvas = Image.new("RGB", (crop.width + margin, crop.height), (255, 255, 255))
    canvas.paste(crop, (margin, 0))
    d = ImageDraw.Draw(canvas)
    font = _font(22)
    for c in subset:
        cy = int((((c["bbox_px"][1] + c["bbox_px"][3]) / 2 - max(0, y0 - pad))) * scale + 2)
        d.text((8, max(0, cy - 12)), str(c["row"]), fill=(190, 0, 0), font=font)
        d.line([(margin - 6, cy), (margin, cy)], fill=(190, 0, 0), width=2)
    return canvas


def _cell_crop(img: Image.Image, cell: dict, tool: str = "autocontrast", pad_ratio: float = 0.35) -> Image.Image:
    x0, y0, x1, y1 = cell["bbox_px"]
    bw, bh = x1 - x0, y1 - y0
    box = (max(0, int(x0 - bw * pad_ratio)), max(0, int(y0 - bh * pad_ratio)),
           min(img.width, int(x1 + bw * pad_ratio)), min(img.height, int(y1 + bh * pad_ratio)))
    crop = img.crop(box)
    crop = enhance(crop, tool)
    scale = max(1.0, 238 / max(1, min(crop.size)))
    if scale > 1.0:
        crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.Resampling.LANCZOS)
    return crop


LOSS_GUIDE = (
    "每格同时估计 loss_pct，表示缺失、磨蚀或被白斑遮挡而无法分辨的笔画占完整字的百分比，"
    "取0到100的整数。正常白色笔画不算损坏。完整为0，约半数字形丢失为50，全毁为100，空白或无法判断填null。"
    "能认出字也可能严重受损，识读置信度conf和损伤比例分别判断。"
)


def valid_joint_rows(rows, expected):
    """Row identity is mandatory. A missing loss can fall back independently."""
    return (
        isinstance(rows, list)
        and all(isinstance(r, dict) and type(r.get("row")) is int
                and (r.get("char") is None or isinstance(r["char"], str))
                and r.get("status") in ("intact", "partial", "erased")
                and type(r.get("conf")) in (float, int) and 0 <= r["conf"] <= 1 for r in rows)
        and sorted(r["row"] for r in rows) == list(expected)
    )


def _read_column_half(endpoint: str, model: str, img: Image.Image, col_cells: list[dict], rs: int, re: int, tool: str = "autocontrast", api_key: str = "", *, joint: bool = False) -> list[dict]:
    canvas = _column_half_image(img, col_cells, rs, re, tool)
    n = re - rs + 1
    rows_desc = ",".join(str(r) for r in range(rs, re + 1))
    prompt = (
        f"这是竖排碑帖拓片一列的上/下半段。左侧白边红色数字是固定行号（{rows_desc}），不是碑文；每个行号对齐右侧一个物理字格。\n"
        f"请按行号从上到下识读这{n}个字格；请尽量保留碑面原繁体/异体字形（如 說/釋/於/衆/爾/臺/蓮，勿自动转为简体）；完好字填字形，残损/空白填 null。严格只输出一个JSON对象，不要解释：\n"
        '{"rows":[{"row":%d,"char":"单个汉字或null","status":"intact|partial|erased","conf":0到1}]}'
        % rs
        + f"\nrows 数组必须恰好包含 {n} 项，行号依次为 {rows_desc}。"
    )
    if joint:
        prompt = (
            f"这是碑刻拓片的一列，红色行号依次为 {rows_desc}。逐行识读可见繁体单字，保留异体字。"
            "残损但能认出也要填字，无法识读填null，不按上下文猜字。"
            "status为intact（完整）、partial（残损）、erased（全毁或空白）。"
            + LOSS_GUIDE + f"只返回JSON，rows严格按行号共{n}项。"
            + '{"rows":[{"row":行号,"char":"字或null","status":"状态","conf":0到1,"loss_pct":整数或null}]}'
        )
    obj = chat_json(endpoint, model, prompt, canvas, max_tokens=900, api_key=api_key)
    rows = obj.get("rows")
    if not isinstance(rows, list) or len(rows) != n:
        raise ValueError(f"column rows length wrong: {len(rows) if isinstance(rows, list) else rows!r}")
    if joint and not valid_joint_rows(rows, range(rs, re + 1)):
        raise ValueError("invalid joint OCR row IDs or fields")
    return rows


def _read_cell(endpoint: str, model: str, img: Image.Image, cell: dict, tool: str = "autocontrast", api_key: str = "", pad_ratio: float = 0.35, *, joint: bool = False) -> dict:
    crop = _cell_crop(img, cell, tool, pad_ratio)
    prompt = (
        "这是单个碑帖字格的高清裁剪（已增强对比度），目标字位于中央。请只根据图像中实际可见的笔画判断中央字格，不要根据上下文补字，不要猜测缺失笔画。\n"
        "char 只填你能从可见笔画直接认出的字，并尽量保留碑面原繁体/异体字形（如 說/釋/於/衆/爾/臺/蓮，勿转为简体）；完全无可见笔画或有墨迹遮挡但无字可读时填 null。"
        "status: intact=笔画完整清晰；partial=笔画有磨损/缺笔但仍可辨认；erased=无可见字形。严格只输出单个JSON对象，不要解释：\n"
        '{"char":"可见字或null","status":"intact|partial|erased","conf":0到1}'
    )
    if joint:
        prompt = LOSS_GUIDE + prompt[:-1] + ',"loss_pct":整数或null}'
    return chat_json(endpoint, model, prompt, crop, max_tokens=400, api_key=api_key)


def _verification_candidates(cell: dict) -> list[str]:
    """Collect distinct Traditional/variant character candidates for neutral visual verification."""
    raw: list[str] = []
    align = cell.get("alignment") or {}
    for item in (
        align.get("source_character"),
        align.get("character"),
        cell.get("visual_char"),
        *(o.get("observed_character") for o in (cell.get("observations") or [])),
    ):
        if isinstance(item, str):
            ch = item.strip()[:1]
            if ch and ch != "□" and ch not in raw:
                raw.append(ch)
    expanded: list[str] = []
    for ch in raw:
        for cand in s2t_candidates(ch):
            if cand not in expanded:
                expanded.append(cand)
        if ch not in expanded:
            expanded.append(ch)
    # Prefer Traditional forms first, keeping order deterministic.
    ordered: list[str] = []
    for pass_trad in (True, False):
        for ch in expanded:
            pref = prefer_traditional_glyph([ch], allow_unambiguous_s2t=False)
            is_trad = pref == ch and any(c != ch for c in s2t_candidates(ch))
            if (pass_trad and is_trad) or (not pass_trad and ch not in ordered):
                if ch not in ordered:
                    ordered.append(ch)
    return ordered[:6]


def _verify_cell_with_candidates(
    endpoint: str,
    model: str,
    img: Image.Image,
    cell: dict,
    tool: str = "unsharp",
    api_key: str = "",
    pad_ratio: float = 0.35,
    *, joint: bool = False,
) -> dict:
    """Neutral stroke-grounded recheck verifying Traditional/Simplified variants and physical damage."""
    crop = _cell_crop(img, cell, tool, pad_ratio)
    cands = _verification_candidates(cell)
    cand_text = "、".join(f"「{c}」" for c in cands) if cands else "无"
    prompt = (
        "这是单个碑帖字格的复核高清裁剪（已增强对比度），目标字位于中央。请对先前识读结果进行独立回看验证。\n"
        f"参考候选字形（可能均不正确，或笔画已完全擦除）：{cand_text}。\n"
        "请严格依据中央字格实际可见笔画作答，禁止根据上下文脑补：\n"
        "1. 若某个候选字形与可见笔画一致，选出最贴近碑面雕刻的原繁体/异体字形（注意区分 於/于、後/后、臺/台、復/複、說/说 等简繁笔画差异）；\n"
        "2. 若可见笔画明显是另一个字，直接填写你看到的实际汉字；若完全无可见字形或被损毁遮挡不可辨，必须填 null；\n"
        "3. 同时独立判断该字格是否存在物理破损（intact=笔画清晰完整无需修复；partial=有缺笔/剥落/模糊但可辨；erased=无字形或完全损毁）。\n"
        "严格只输出单个JSON对象，不要解释：\n"
        '{"char":"可见原字或null","status":"intact|partial|erased","matches_candidate":true或false,"conf":0到1}'
    )
    if joint:
        prompt = LOSS_GUIDE + prompt[:-1] + ',"loss_pct":整数或null}'
    return chat_json(endpoint, model, prompt, crop, max_tokens=400, api_key=api_key)


def _add_observation(cell: dict, view_id: str, source: str, raw: dict) -> None:
    ch = raw.get("char")
    if not isinstance(ch, str) or len(ch.strip()) != 1 or ch.strip() in ("?", "？", "□"):
        ch = None
    else:
        ch = ch.strip()
    cell["observations"].append({
        "view_id": view_id,
        "source": source,
        "tool": raw.get("_tool"),
        "observed_character": ch,
        **({"loss_pct": raw["loss_pct"]} if type(raw.get("loss_pct")) is int and 0 <= raw["loss_pct"] <= 100 else {}),
        "status": raw.get("status") or ("erased" if ch is None else "intact"),
        "conf": float(raw.get("conf", 0.5)),
    })


def _eval_vs_reference(cells: list[dict], ledger: dict, ref_path: str | None) -> dict:
    out = {}
    if not ref_path:
        return out
    ref = json.loads(Path(ref_path).read_text(encoding="utf-8"))["boxes"]

    def iou(a, b):
        x0, y0 = max(a[0], b[0]), max(a[1], b[1])
        x1, y1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, x1 - x0) * max(0, y1 - y0)
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / max(1, union)

    cell_by_id = {c["cell_id"]: c for c in cells}
    ref_covered = 0
    ref_char_ok = 0
    for r in ref:
        best = max(cells, key=lambda c: iou(r["bbox"], c["bbox_px"]))
        v = iou(r["bbox"], best["bbox_px"])
        if v >= 0.25:
            ref_covered += 1
            final = (best.get("alignment") or {}).get("character") or best.get("visual_char")
            if final and _sim(final) == _sim(r["char"]):
                ref_char_ok += 1
    submits = [s for s in ledger["slots"] if s["disposition"] == "submit"]
    sub_correct = 0
    sub_harm = 0
    for s in submits:
        best_r = max(ref, key=lambda r: iou(s["bbox"], r["bbox"]))
        v = iou(s["bbox"], best_r["bbox"])
        if v >= 0.25 and _sim(s.get("recovered_character")) == _sim(best_r["char"]):
            sub_correct += 1
        else:
            sub_harm += 1
    out = {
        "reference_boxes": len(ref),
        "grid_cells": len(cells),
        "reference_box_localized": ref_covered,
        "reference_localized_recall": round(ref_covered / len(ref), 4),
        "reference_char_accuracy_on_localized": round(ref_char_ok / max(1, ref_covered), 4),
        "submitted": len(submits),
        "submitted_correct": sub_correct,
        "submitted_harm": sub_harm,
        "submit_precision": round(sub_correct / max(1, len(submits)), 4) if submits else None,
        "correct_submit_coverage": round(sub_correct / len(ref), 4),
    }
    return out


def _eval_manual(cells: list[dict], ledger: dict, manual_path: str | None) -> dict:
    if not manual_path:
        return {}
    gt = json.loads(Path(manual_path).read_text(encoding="utf-8"))
    gt_cells = {c["cell_id"]: c for c in gt["cells"]}
    cell_by_id = {c["cell_id"]: c for c in cells}
    slot_by_id = {s["cell_id"]: s for s in ledger["slots"]}
    subs = [(cid, slot_by_id[cid]) for cid in gt_cells if cid in slot_by_id and slot_by_id[cid]["disposition"] == "submit"]
    correct = 0
    char_correct = 0
    damaged_annotated = [cid for cid, g in gt_cells.items() if g["damage"]]
    damaged_submitted_correct = 0
    for cid, s in subs:
        g = gt_cells[cid]
        ch_ok = _sim(s.get("recovered_character")) == _sim(g["char"])
        if ch_ok:
            char_correct += 1
        if g["damage"] and ch_ok:
            correct += 1
            damaged_submitted_correct += 1
    # annotated damage recall (for all annotated damaged cells, did we submit right char?)
    eval_cols = [cid for cid, g in gt_cells.items() if g.get("scope") == "full_column"]
    damage_cols = [cid for cid in eval_cols if gt_cells[cid]["damage"]]
    cols_sub = [(cid, slot_by_id[cid]) for cid in eval_cols if cid in slot_by_id and slot_by_id[cid]["disposition"] == "submit"]
    cols_correct = sum(1 for cid, s in cols_sub if gt_cells[cid]["damage"] and _sim(s.get("recovered_character")) == _sim(gt_cells[cid]["char"]))
    # reference char agreement over annotated damaged cells (using final hyp or visual)
    return {
        "manual_gt_cells": len(gt_cells),
        "manual_damaged_cells": len(damaged_annotated),
        "manual_submitted": len(subs),
        "manual_submit_correct": correct,
        "manual_submit_harm": len(subs) - correct,
        "manual_submit_precision": round(correct / max(1, len(subs)), 4) if subs else None,
        "manual_char_correct_of_submitted": char_correct,
        "manual_char_accuracy_of_submitted": round(char_correct / max(1, len(subs)), 4) if subs else None,
        "manual_damage_coverage": round(correct / max(1, len(damaged_annotated)), 4),
        "manual_full_column_cells": len(eval_cols),
        "manual_full_column_damaged": len(damage_cols),
        "manual_full_column_submitted": len(cols_sub),
        "manual_full_column_submit_correct": cols_correct,
        "manual_full_column_submit_precision": round(cols_correct / max(1, len(cols_sub)), 4) if cols_sub else None,
        "manual_full_column_damage_coverage": round(cols_correct / max(1, len(damage_cols)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8002/v1")
    ap.add_argument("--model", default="/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--reference", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-local-per-round", type=int, default=55)
    ap.add_argument("--gate-mode", default="balanced", choices=list(GATE_MODES))
    ap.add_argument("--local-tool", default="autocontrast", choices=sorted(TOOLS))
    ap.add_argument("--local-tools", default="", help="comma-separated per-round local tools, e.g. autocontrast,unsharp,panel")
    ap.add_argument("--local-pad", type=float, default=0.35, help="crop padding ratio around physical cell")
    ap.add_argument("--recheck", action="store_true", help="allow a second local crop on conflicted cells in later rounds")
    ap.add_argument("--force-all-local", action="store_true", help="blind-crop every physical cell (dense long rollout)")
    ap.add_argument("--column-tool", default="autocontrast", choices=sorted(TOOLS))
    ap.add_argument("--manual-gt", default="")
    ap.add_argument("--skip-column-read", action="store_true", help="debug: reuse cached initial observations")
    ap.add_argument("--reuse-columns-from", default="", help="reuse column_read observations from prior ledger.json")
    ap.add_argument("--dgl-draft", default="", help="optional UniHIR Stage-1 DGL draft image or L mask PNG")
    ap.add_argument("--dgl-blue-threshold", type=float, default=18.0)
    ap.add_argument("--dgl-min-overlap", type=float, default=0.06)
    ap.add_argument("--verify-recheck", action="store_true", help="enable script/candidate-aware stroke verification during recheck")
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    img = Image.open(args.image).convert("RGB")
    grid = locate_grid(args.image)
    cells = grid["cells"]
    meta = grid["meta"]
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    med, bright = float(np.median(gray)), float(np.percentile(gray, 99.5))
    ink_threshold = med + 0.45 * max(1.0, bright - med)
    for c in cells:
        x0, y0, x1, y1 = c["bbox_px"]
        c["ink_fraction"] = round(float((gray[y0:y1, x0:x1] >= ink_threshold).mean()), 4)
    print(f"[v5] grid {meta['n_columns']}x{meta['n_rows']}={len(cells)} cells pitch=({meta['pitch_x']},{meta['pitch_y']})", flush=True)
    (out / "grid.json").write_text(json.dumps(grid, ensure_ascii=False, indent=2), encoding="utf-8")
    trajectory = []

    def log(event, **kw):
        row = {"t": round(time.time() - t0, 2), "event": event, **kw}
        trajectory.append(row)
        print("[v5]", json.dumps(row, ensure_ascii=False), flush=True)

    log("grid_ready", cells=len(cells), meta=meta)

    dgl_summary = None
    if args.dgl_draft:
        draft_img = Image.open(args.dgl_draft)
        if draft_img.mode != "L":
            draft_rgb = draft_img.convert("RGB")
            arr = np.asarray(draft_rgb, dtype=np.int16)
            # Internal DGL draft marks damage in blue (B > max(R, G)); external inverted draft.png
            # turns that highlight amber/orange (min(R, G) > B). Only invert if clearly inverted.
            blue_px = int(((arr[:, :, 2] - np.maximum(arr[:, :, 0], arr[:, :, 1])) > 20).sum())
            amber_px = int(((np.minimum(arr[:, :, 0], arr[:, :, 1]) - arr[:, :, 2]) > 20).sum())
            if amber_px > blue_px * 2:
                draft_img = Image.fromarray((255 - arr).astype(np.uint8))
            else:
                draft_img = draft_rgb
        internal_src = Image.fromarray(255 - np.asarray(img))
        dgl_summary = attach_dgl_draft(
            cells,
            draft_img,
            source_internal_img=internal_src,
            image_size=img.size,
            blue_threshold=args.dgl_blue_threshold,
            min_overlap=args.dgl_min_overlap,
        )
        log("dgl_draft_attached", **dgl_summary)

    # ---- Phase 1: global column-wise visual read (no retrieval candidate) ----
    columns: dict[int, list[dict]] = {}
    for c in cells:
        columns.setdefault(c["column"], []).append(c)
    jobs = []
    for col, col_cells in columns.items():
        col_cells.sort(key=lambda c: c["row"])
        n_rows = len(col_cells)
        mid = (n_rows + 1) // 2
        jobs.append((col, 1, mid))
        jobs.append((col, mid + 1, n_rows))
    if args.reuse_columns_from:
        prev = json.loads(Path(args.reuse_columns_from).read_text(encoding="utf-8"))
        prev_cells = {c["cell_id"]: c for c in prev["cells"]}
        for c in cells:
            c["observations"] = [o for o in prev_cells[c["cell_id"]].get("observations", [])
                                 if o.get("source") == "column_read"]
        jobs = []
        log("column_read_reused", source=args.reuse_columns_from, cells=len(cells))
    if not args.skip_column_read and jobs:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_read_column_half, args.endpoint, args.model, img, columns[col], rs, re, args.column_tool, args.api_key): (col, rs, re)
                    for col, rs, re in jobs}
            for fut in as_completed(futs):
                col, rs, re = futs[fut]
                raw_rows = fut.result()
                for item in raw_rows:
                    row = int(item["row"])
                    cell = next(c for c in columns[col] if c["row"] == row)
                    _add_observation(cell, f"col{col:02d}_r{row:02d}", "column_read", item)
        log("column_read_done", calls=len(jobs), wall=round(time.time() - t0, 1))
    update_visual_consensus(cells)
    # snapshot initial visual accuracy evidence (before retrieval/loop)
    initial_visual = {c["cell_id"]: c.get("visual_char") for c in cells}
    initial_status = {c["cell_id"]: c.get("visual_status") for c in cells}

    retriever = JointRetriever(Path(args.chunks))
    log("retriever_ready", docs=retriever.num_docs)
    calls = len(jobs) if not args.skip_column_read else 0
    observed_local: set[str] = set()

    def run_align(tag: str):
        res = retrieve_and_align(cells, retriever)
        best = res.get("best")
        mapped = len(best.cell_to_text) if best else 0
        log("align_done", tag=tag, score=round(best.score, 1) if best else 0,
            doc=best.doc_id if best else None, mapped_cells=mapped, n_hypotheses=len(res.get("alignments", [])))
        return res

    align_res = run_align("initial")

    # ---- Phase 2/3: retrieval <-> blind local confirmation / verification loop
    local_tools = [t for t in args.local_tools.split(",") if t] or [args.local_tool]
    for rnd in range(1, args.rounds + 1):
        tool = local_tools[(rnd - 1) % len(local_tools)]
        disputed = select_disputed(cells, observed_local, args.max_local_per_round,
                                   allow_recheck=args.recheck, force_all=args.force_all_local)
        log("loop_round", round=rnd, disputed_selected=len(disputed), seen_local=len(observed_local), tool=tool)
        if not disputed:
            break

        def _should_verify(cell: dict) -> bool:
            if not args.verify_recheck:
                return False
            vis = cell.get("visual_char")
            hyp = (cell.get("alignment") or {}).get("character")
            has_local = cell["cell_id"] in observed_local
            conflict = bool(vis is not None and hyp is not None and _sim(vis) != _sim(hyp))
            dgl_flag = bool((cell.get("dgl_draft") or {}).get("damaged"))
            return has_local or conflict or _needs_s2t_verification(cell) or (dgl_flag and hyp is not None)

        def _run_one(cell: dict):
            if _should_verify(cell):
                raw = _verify_cell_with_candidates(args.endpoint, args.model, img, cell, tool, args.api_key, args.local_pad)
                raw["_source"] = "verify_recheck"
            else:
                raw = _read_cell(args.endpoint, args.model, img, cell, tool, args.api_key, args.local_pad)
                raw["_source"] = "local_crop"
            return raw

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_run_one, c): c for c in disputed}
            for fut in as_completed(futs):
                c = futs[fut]
                raw = fut.result()
                src = raw.pop("_source", "local_crop")
                raw["_tool"] = tool
                _add_observation(c, f"{src}_{c['cell_id']}_r{rnd}_{tool}", src, raw)
                observed_local.add(c["cell_id"])
        calls += len(disputed)
        update_visual_consensus(cells)
        align_res = run_align(f"round_{rnd}")

    update_visual_consensus(cells)
    ledger = finalize_ledger(cells, gate_mode=args.gate_mode, image_size=img.size)
    log("ledger_ready", submit=ledger["submit_count"], slots=len(ledger["slots"]))

    # ---- Metrics vs aligned source text / HSR proxy --------------------------
    best = align_res.get("best")
    mapped = {}
    if best:
        mapped = {ci: ch for ci, ch in best.cell_to_text.items()}
    def visual_acc(snapshot: dict[str, str | None]) -> dict:
        known = correct = 0
        for ci, expected in mapped.items():
            vis = snapshot.get(cells[ci]["cell_id"])
            if vis:
                known += 1
                correct += int(_sim(vis) == _sim(expected))
        return {"cells_with_visual_char": known, "correct_of_known": correct,
                "accuracy_of_known": round(correct / max(1, known), 4)}
    hist = {}
    for ci, ch in mapped.items():
        cell = cells[ci]
        for h in cell.get("text_hypotheses", []):
            hist[h["character"]] = hist.get(h["character"], 0) + 1
    final_chars = []
    for c in cells:
        ch = (c.get("alignment") or {}).get("character") or c.get("visual_char")
        final_chars.append(ch or "□")
    (out / "recognized_sequence.txt").write_text("".join(final_chars), encoding="utf-8")
    summary = {
        "image": args.image,
        "grid": meta,
        "vlm_calls": calls,
        "wall_seconds": round(time.time() - t0, 1),
        "alignment_score": round(best.score, 2) if best else 0,
        "alignment_doc": best.doc_id if best else None,
        "alignment_mapped_cells": len(mapped),
        "alignment_coverage": round(len(mapped) / len(cells), 4),
        "initial_visual_accuracy": visual_acc(initial_visual),
        "final_visual_accuracy": visual_acc({c["cell_id"]: c.get("visual_char") for c in cells}),
        "local_crops_done": len(observed_local),
        "local_tool": args.local_tool,
        "local_tools": local_tools,
        "column_tool": args.column_tool,
        "local_pad": args.local_pad,
        "recheck": args.recheck,
        "force_all_local": args.force_all_local,
        "ledger_submit": ledger["submit_count"],
        "ledger_hold": sum(1 for s in ledger["slots"] if s["disposition"] == "hold"),
        "recognized_text_sample": "".join(final_chars)[:180],
    }
    summary["manual_eval"] = _eval_manual(cells, ledger, args.manual_gt or None)
    summary["reference_eval_hsr_proxy"] = _eval_vs_reference(cells, ledger, args.reference or None)
    summary["gate_mode"] = args.gate_mode
    if dgl_summary is not None:
        summary["dgl_draft"] = dgl_summary
    (out / "ledger.json").write_text(json.dumps({
        "cells": cells, "slots": ledger["slots"], "summary": summary,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "trajectory.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in trajectory) + "\n", encoding="utf-8")
    # overlay for inspection (reference only eval drawn green)
    ov = img.copy()
    od = ImageDraw.Draw(ov)
    if args.reference:
        ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))["boxes"]
        for r in ref:
            od.rectangle(r["bbox"], outline=(0, 200, 0), width=2)
    colors = {"submit": (255, 0, 0), "hold": (255, 165, 0), "intact": (80, 160, 255)}
    for c in cells:
        col = colors.get(c.get("disposition"), (180, 180, 180))
        od.rectangle(c["bbox_px"], outline=col, width=1)
    ov.save(out / "overlay.png")
    print("[v5] SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
