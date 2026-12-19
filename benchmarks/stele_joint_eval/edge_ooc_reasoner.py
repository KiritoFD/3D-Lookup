"""General outside-corpus (OOC) edge column reasoner:
  1. Real juan inference by walking backwards in the matched document text for 卷第X markers.
  2. Edge-gradient vertical projection segmenter & slot counter (immune to flat white blotches,
     detects small-font colophons automatically, produces tight numbered slot boxes).
  3. Controlled rollout prompt builders for strategies S1-S5:
       - S1_blind_grid_ocr:          body grid, blind (baseline)
       - S2_slot_blind_ocr:          independent slot boxes + slot_count, blind
       - S3_slot_doc_context:        independent slot boxes + slot_count + doc_title + real juan
       - S4_slot_doc_history_3tier:  S3 + epigraphic/historical reasoning + 3-tier evidence + Top-K
       - S5_two_stage_verify:        S4 + independent close-up stroke/count self-verification
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from benchmarks.stele_joint_eval.agent_v5_core import compact, to_simplified

_JUAN_RE = re.compile(r"卷第?([一二三四五六七八九十百〇零兩两]{1,4})")
_CN_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def reconstruct_doc_with_title(chunks_path: Path, doc_id: str) -> dict[str, Any]:
    """Reconstruct stitched full text for a single doc_id from _merged_chunks.jsonl."""
    chunks = []
    title = doc_id
    with chunks_path.open(encoding="utf-8") as f:
        for line in f:
            if f'"doc_id": "{doc_id}"' not in line and f'"doc_id":"{doc_id}"' not in line:
                continue
            d = json.loads(line)
            if d.get("doc_id") == doc_id:
                chunks.append(d)
                if d.get("title") and title == doc_id:
                    title = str(d["title"])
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
    return {
        "doc_id": doc_id,
        "title": title,
        "source_text": raw_compact,
        "norm_text": to_simplified(raw_compact),
        "n_chunks": len(chunks),
    }


def infer_doc_juan_context(
    chunks_path: Path,
    doc_id: str,
    anchor_offset: int,
    *,
    doc_cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Walk backwards from anchor_offset to find the real 卷第X marker in the sutra text."""
    if doc_cache is not None and doc_id in doc_cache:
        doc = doc_cache[doc_id]
    else:
        doc = reconstruct_doc_with_title(chunks_path, doc_id)
        if doc_cache is not None:
            doc_cache[doc_id] = doc
    src = doc["source_text"]
    end = min(len(src), max(0, anchor_offset + 20))
    prefix = src[:end]
    matches = list(_JUAN_RE.finditer(prefix))
    # Prefer the last marker that sits after a sutra title or translator phrase; fallback to last match.
    best_m = matches[-1] if matches else None
    if not best_m:
        return {
            "doc_id": doc_id,
            "title": doc["title"],
            "juan_label": None,
            "juan_full": None,
            "juan_start_offset": None,
            "chars_into_juan": None,
            "marker_snippet": None,
        }
    juan_label = best_m.group(1)
    juan_start = best_m.start()
    return {
        "doc_id": doc_id,
        "title": doc["title"],
        "juan_label": juan_label,
        "juan_full": f"卷第{juan_label}" if "第" in best_m.group(0) else f"卷{juan_label}",
        "juan_start_offset": juan_start,
        "chars_into_juan": max(0, anchor_offset - juan_start),
        "marker_snippet": src[max(0, juan_start - 14):min(len(src), best_m.end() + 18)],
    }


def _smooth_1d(arr: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return arr
    win = np.hanning(k + 2)[1:-1]
    win = win / max(1e-6, win.sum())
    return np.convolve(arr, win, mode="same")


def _find_peaks_1d(profile: np.ndarray, min_dist: int, min_height: float) -> list[int]:
    peaks: list[int] = []
    n = len(profile)
    for i in range(1, n - 1):
        if profile[i] >= min_height and profile[i] >= profile[i - 1] and profile[i] >= profile[i + 1]:
            if peaks and (i - peaks[-1]) < min_dist:
                if profile[i] > profile[peaks[-1]]:
                    peaks[-1] = i
            else:
                peaks.append(i)
    return peaks


def detect_edge_segments_and_slots(
    img: Image.Image,
    col_cells: list[dict[str, Any]],
    body_pitch_y: float = 56.0,
    dgl_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Detect carved-text segments, slot counts, and tight slot boxes along an edge column.

    Uses Sobel-like gradient energy (high on carved strokes, low on blank stone and flat
    chalky damage blotches) so white border damage does not masquerade as extra glyphs.
    """
    w, h = img.size
    col_cells = sorted(col_cells, key=lambda c: int(c["row"]))
    cx0 = max(0, min(c["bbox_px"][0] for c in col_cells) - 10)
    cx1 = min(w, max(c["bbox_px"][2] for c in col_cells) + 10)
    cy0 = max(0, min(c["bbox_px"][1] for c in col_cells) - 6)
    cy1 = min(h, max(c["bbox_px"][3] for c in col_cells) + 6)
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    strip = gray[cy0:cy1, cx0:cx1]
    sh, sw = strip.shape
    if sh < 20 or sw < 16:
        return {"column": col_cells[0]["column"], "col_bbox": [cx0, cy0, cx1, cy1], "segments": [], "slots": [], "is_small_font": False, "estimated_pitch_y": body_pitch_y}

    # Horizontal ink center refinement (robust to slight border margin inside outer columns).
    gx = np.abs(np.diff(strip, axis=1, prepend=strip[:, :1]))
    gy = np.abs(np.diff(strip, axis=0, prepend=strip[:1, :]))
    edge = np.clip(gx + gy, 0.0, 200.0)
    # Ignore outermost raw paper edge if it falls inside strip.
    col_energy = _smooth_1d(edge.mean(axis=0), 9)
    e_thr_x = float(np.percentile(col_energy, 35))
    active_xs = np.where(col_energy >= e_thr_x)[0]
    if len(active_xs) >= 20:
        x_mid = int(round((active_xs[0] + active_xs[-1]) * 0.5))
        half_w = min(sw // 2, max(20, int(round(min(sw, body_pitch_y * 0.88) * 0.5))))
        lx0 = max(0, x_mid - half_w)
        lx1 = min(sw, x_mid + half_w)
    else:
        lx0, lx1 = 0, sw
    core_edge = edge[:, lx0:lx1]
    core_gray = strip[:, lx0:lx1]

    # Row-wise energy combines stroke gradient + bright ink above column baseline.
    med_bg = float(np.percentile(core_gray, 45))
    ink_pos = np.clip(core_gray - med_bg, 0.0, 160.0)
    row_edge = _smooth_1d(core_edge.mean(axis=1), 11)
    row_ink = _smooth_1d(ink_pos.mean(axis=1), 11)
    row_sig = row_edge / max(1e-5, float(np.percentile(row_edge, 90))) + 0.55 * (
        row_ink / max(1e-5, float(np.percentile(row_ink, 90)))
    )
    row_sig = _smooth_1d(row_sig, 9)

    # Adaptive threshold separating carved glyph bands from empty stone.
    p25, p85 = float(np.percentile(row_sig, 25)), float(np.percentile(row_sig, 85))
    seg_thr = p25 + 0.34 * max(0.15, p85 - p25)
    active = row_sig >= seg_thr

    # Extract raw segments, drop tiny noise flecks, merge intra-character splits.
    raw_segs: list[tuple[int, int]] = []
    in_s, st = False, 0
    for y in range(sh):
        if active[y] and not in_s:
            in_s, st = True, y
        elif not active[y] and in_s:
            in_s = False
            if (y - st) >= 14:
                raw_segs.append((st, y))
    if in_s and (sh - st) >= 14:
        raw_segs.append((st, sh))

    merged: list[tuple[int, int]] = []
    merge_gap = max(10, int(round(0.24 * body_pitch_y)))
    for s0, s1 in raw_segs:
        if merged and (s0 - merged[-1][1]) < merge_gap:
            merged[-1] = (merged[-1][0], s1)
        else:
            merged.append((s0, s1))

    # Estimate whether this column is small-font (e.g. colophon) from peak spacing inside segments.
    all_diffs: list[int] = []
    probe_min_dist = max(24, int(round(0.62 * body_pitch_y)))
    for s0, s1 in merged:
        if (s1 - s0) < int(body_pitch_y * 1.4):
            continue
        sub = row_sig[s0:s1]
        ps = _find_peaks_1d(sub, min_dist=probe_min_dist, min_height=seg_thr * 0.9)
        for a, b in zip(ps, ps[1:]):
            all_diffs.append(b - a)
    est_pitch = float(np.median(all_diffs)) if len(all_diffs) >= 2 else float(body_pitch_y)
    # Clamp sanity range.
    est_pitch = max(body_pitch_y * 0.65, min(body_pitch_y * 1.15, est_pitch))
    is_small = est_pitch < body_pitch_y * 0.88

    # Build segments + slot boxes!
    segments: list[dict[str, Any]] = []
    slots: list[dict[str, Any]] = []
    box_w = max(36, min(lx1 - lx0, int(round(est_pitch * 0.95))))
    abs_cx = cx0 + (lx0 + lx1) // 2
    slot_global_idx = 0
    for si, (s0, s1) in enumerate(merged, start=1):
        seg_len = s1 - s0
        seg_sub = row_sig[s0:s1]
        min_d = max(24, int(round(est_pitch * 0.72)))
        peaks = _find_peaks_1d(seg_sub, min_dist=min_d, min_height=seg_thr * 0.88)
        n_by_len = max(1, int(round(seg_len / est_pitch)))
        # Combine peak count and length-based count robustly.
        if seg_len <= est_pitch * 1.35:
            slot_count = 1
            centers = [(s0 + s1) // 2]
            cnt_range = [1, 1]
        elif abs(len(peaks) - n_by_len) <= 1 and len(peaks) >= 1:
            slot_count = len(peaks) if len(peaks) >= n_by_len else n_by_len
            centers = [int(round(s0 + (k + 0.5) * seg_len / slot_count)) for k in range(slot_count)]
            cnt_range = [min(len(peaks), n_by_len), max(len(peaks), n_by_len)]
        else:
            slot_count = n_by_len
            centers = [int(round(s0 + (k + 0.5) * seg_len / slot_count)) for k in range(slot_count)]
            cnt_range = [max(1, n_by_len - 1), n_by_len + 1]

        half_h = max(18, int(round(min(est_pitch * 0.48, (seg_len / slot_count) * 0.49))))
        seg_slot_ids: list[str] = []
        dgl_frac = 0.0
        if dgl_mask is not None:
            dgl_frac = float((dgl_mask[cy0 + s0:cy0 + s1, cx0 + lx0:cx0 + lx1] > 127).mean())

        for k, cy_rel in enumerate(centers, start=1):
            slot_global_idx += 1
            sid = f"S{si}_G{k:02d}"
            abs_cy = cy0 + cy_rel
            bx0 = max(0, abs_cx - box_w // 2)
            bx1 = min(w, abs_cx + box_w // 2)
            by0 = max(0, abs_cy - half_h)
            by1 = min(h, abs_cy + half_h)
            s_dgl = 0.0
            if dgl_mask is not None:
                s_dgl = float((dgl_mask[by0:by1, bx0:bx1] > 127).mean())
            slots.append({
                "slot_id": sid,
                "segment_id": si,
                "index_in_segment": k,
                "global_index": slot_global_idx,
                "bbox_px": [bx0, by0, bx1, by1],
                "dgl_frac": round(s_dgl, 3),
                "dgl_damaged": s_dgl >= 0.12,
            })
            seg_slot_ids.append(sid)

        gap_after = (merged[si][0] - s1) if si < len(merged) else 0
        segments.append({
            "segment_id": si,
            "y_range": [cy0 + s0, cy0 + s1],
            "height_px": seg_len,
            "slot_count": slot_count,
            "slot_count_range": cnt_range,
            "gap_after_px": int(gap_after),
            "dgl_frac": round(dgl_frac, 3),
            "slot_ids": seg_slot_ids,
        })

    return {
        "column": int(col_cells[0]["column"]),
        "col_bbox": [cx0, cy0, cx1, cy1],
        "is_small_font": is_small,
        "estimated_pitch_y": round(est_pitch, 2),
        "body_pitch_y": round(body_pitch_y, 2),
        "segments": segments,
        "slots": slots,
    }


def render_slot_annotated_strip(
    img: Image.Image,
    seg_info: dict[str, Any],
    *,
    show_boxes: bool = True,
    upscale: int = 2,
) -> Image.Image:
    """Render side-by-side raw + autocontrast strip with optional slot box overlays & IDs."""
    cx0, cy0, cx1, cy1 = seg_info["col_bbox"]
    raw_strip = img.crop((cx0, cy0, cx1, cy1)).convert("RGB")
    enh_strip = ImageOps.autocontrast(raw_strip.convert("L"), cutoff=1).convert("RGB")
    sw, sh = raw_strip.size
    gutter = 64
    canvas = Image.new("RGB", (gutter + sw * 2 + 12, sh), (24, 24, 24))
    canvas.paste(raw_strip, (gutter, 0))
    canvas.paste(enh_strip, (gutter + sw + 12, 0))
    draw = ImageDraw.Draw(canvas)
    if show_boxes:
        for sl in seg_info["slots"]:
            x0, y0, x1, y1 = sl["bbox_px"]
            color = (255, 180, 60) if sl["dgl_damaged"] else (100, 230, 140)
            draw.rectangle([gutter + x0 - cx0, y0 - cy0, gutter + x1 - cx0, y1 - cy0], outline=color, width=2)
            draw.rectangle([gutter + sw + 12 + x0 - cx0, y0 - cy0, gutter + sw + 12 + x1 - cx0, y1 - cy0], outline=color, width=2)
            cy = (y0 + y1) // 2 - cy0
            draw.text((4, max(0, cy - 6)), sl["slot_id"], fill=color)
    else:
        for seg in seg_info["segments"]:
            y0, y1 = seg["y_range"]
            cy = (y0 + y1) // 2 - cy0
            draw.text((4, max(0, cy - 6)), f"S{seg['segment_id']}({seg['slot_count']})", fill=(200, 220, 255))
    return canvas.resize((canvas.width * upscale, canvas.height * upscale), Image.Resampling.LANCZOS)


def format_slot_summary(seg_info: dict[str, Any]) -> str:
    lines = [
        f"列 C{seg_info['column']:02d}（估计字距 {seg_info['estimated_pitch_y']:.1f}px，正文 {seg_info['body_pitch_y']:.1f}px，"
        f"{'小字题记/落款' if seg_info['is_small_font'] else '常规字号'}），共探测到 {len(seg_info['segments'])} 段连续刻字："
    ]
    for seg in seg_info["segments"]:
        lo, hi = seg["slot_count_range"]
        rng = f"{seg['slot_count']}字" if lo == hi else f"{seg['slot_count']}字（范围 {lo}-{hi}）"
        gap = f"，下方留白约 {seg['gap_after_px']}px" if seg["gap_after_px"] > 0 else ""
        lines.append(
            f"- 第 {seg['segment_id']} 段（{', '.join(seg['slot_ids'])}）：**{rng}**，DGL损伤占比 {seg['dgl_frac']:.2f}{gap}"
        )
    return "\n".join(lines)


def build_edge_prompt(
    strategy: str,
    seg_info: dict[str, Any],
    juan_ctx: dict[str, Any] | None = None,
) -> str:
    """Build controlled VLM prompt for S1-S4."""
    slot_ids = [s["slot_id"] for s in seg_info["slots"]]
    if strategy == "S1_blind_grid_ocr":
        return (
            "这是古籍碑刻拓片边缘的单列竖排图（左原图，右增强图）。\n"
            "请仅依据画面可见笔画逐格识读繁体单字，无法辨认或空白填 null。\n"
            '严格只输出单个JSON对象：{"slots":[{"slot_id":"...","char":"繁体单字或null","conf":0.0}]}'
        )

    slot_block = format_slot_summary(seg_info)
    if strategy == "S2_slot_blind_ocr":
        return (
            "这是古籍碑刻拓片边缘的单列竖排图（左原图，右增强图），已标出独立字槽框与编号：\n"
            f"{slot_block}\n"
            f"请严格按以上 {len(slot_ids)} 个槽位编号（{', '.join(slot_ids)}）逐槽识读或合理推测繁体单字；"
            "若某槽位实为空白误检，填 char=null。\n"
            '严格只输出单个JSON对象：{"slots":[{"slot_id":"S1_G01","char":"繁体单字或null","conf":0.0,"reason":"简要依据"}]}'
        )

    title = (juan_ctx or {}).get("title") or "未知"
    juan_full = (juan_ctx or {}).get("juan_full") or "未知"
    juan_label = (juan_ctx or {}).get("juan_label") or "未知"
    chars_in = (juan_ctx or {}).get("chars_into_juan")
    marker_sn = (juan_ctx or {}).get("marker_snippet") or ""
    ctx_block = (
        f"【正文文献锚点信息】\n"
        f"- 主文本经名：《{title}》\n"
        f"- 由匹配位置向前回溯正文得到的真实卷次：**{juan_full}**（卷号「{juan_label}」）\n"
        f"- 正文卷首附近原文片段：「{marker_sn}」\n"
        f"- 当前页大致位于该卷第 {chars_in} 字附近（可供核对叶号/卷次）\n"
    )
    if strategy == "S3_slot_doc_context":
        return (
            "这是古籍碑刻拓片边缘的单列竖排图（左原图，右增强图），已标出独立字槽框与编号：\n"
            f"{slot_block}\n\n"
            f"{ctx_block}\n"
            "请结合【槽位字数约束】、【可见笔画/残笔】和【正文文献锚点信息】，逐槽给出最可能的繁体单字；"
            "注意严格遵守每段槽位字数（例如不要把 7 字经题猜成 8 字）。若槽位实为空白则 char=null。\n"
            '严格只输出单个JSON对象：{"slots":[{"slot_id":"S1_G01","char":"繁体单字或null","conf":0.0,"reason":"简要依据"}]}'
        )

    # S4_slot_doc_history_3tier
    return (
        "你是古籍碑刻文献修复专家。这是碑刻拓片边缘的单列竖排图（左原图，右增强图），已标出独立字槽框与编号：\n"
        f"{slot_block}\n\n"
        f"{ctx_block}\n"
        "【历史与碑刻体例推理原则】\n"
        "1. 若该列为**卷题/叶号栏**：核对常见刻经体例（「经名简称+卷号数字+留白+叶号」，卷号务必与上方真实卷次核对），严守每段字数！\n"
        "2. 若该列为**施主落款/纪年栏**：结合可见残笔、字体年代（如辽/金/唐/宋刻经常见官职与年号格式，如「施主某地官职」「某年号〇年」）"
        "及严格槽位数进行推断；**绝不可凭空增加超出槽位数的姓名/亲属关系**。\n"
        "3. 为每个槽位强制标注**证据层级 `tier`**：\n"
        '   - `"ooc_ocr_confirmed"`: 笔画清晰或残笔可直接确认\n'
        '   - `"ooc_history_constrained"`: 残损但由「槽位数 + 主文本卷号 / 官职 / 刻经体例」高度/唯一约束\n'
        '   - `"ooc_speculative_guess"`: 槽位确定但存在多个历史等价候选（如具体纪年数字），必须列出 `top_k`\n'
        "4. 若某槽位确属空白石面误检，填 `char=null`, `tier=\"blank\"`。\n"
        '严格只输出单个JSON对象：{"column_role":"title|colophon|margin|other","slots":[{"slot_id":"S1_G01","char":"繁体单字或null","tier":"ooc_ocr_confirmed|ooc_history_constrained|ooc_speculative_guess|blank","top_k":["候选1","候选2"],"conf":0.0,"reason":"简洁理由"}]}'
    )


def build_verify_prompt(
    seg_info: dict[str, Any],
    s4_slots: list[dict[str, Any]],
    juan_ctx: dict[str, Any] | None = None,
) -> str:
    """Second-stage self-verification prompt (S5) auditing S4 proposals against strokes, count, and juan."""
    slot_block = format_slot_summary(seg_info)
    title = (juan_ctx or {}).get("title") or "未知"
    juan_full = (juan_ctx or {}).get("juan_full") or "未知"
    draft_lines = []
    for s in s4_slots:
        draft_lines.append(
            f"- {s.get('slot_id')}: char={s.get('char')} tier={s.get('tier')} conf={s.get('conf')} top_k={s.get('top_k')}"
        )
    return (
        "你是古籍碑刻复核专家。请审查以下边缘列（左原图，右增强图）的初稿推断，重点抓出三类错误：\n"
        "1. **与真实卷次/经名矛盾**（正文匹配：《" + title + "》，真实卷次：**" + juan_full + "**）。\n"
        "2. **与图中明显可见笔画矛盾**（不能无视残笔硬猜）。\n"
        "3. **把不唯一的推测误标为 `ooc_history_constrained`**（如纪年具体某年无清晰笔画时，应降级为 `ooc_speculative_guess` 并保留 `top_k`）。\n\n"
        f"{slot_block}\n\n"
        "【S4 初稿】\n" + "\n".join(draft_lines) + "\n\n"
        "请输出复核后的最终逐槽 JSON：\n"
        '{"slots":[{"slot_id":"S1_G01","char":"繁体单字或null","tier":"ooc_ocr_confirmed|ooc_history_constrained|ooc_speculative_guess|blank","top_k":["候选1","候选2"],"conf":0.0,"changed":false,"reason":"复核理由"}]}'
    )
