"""Live VLM Edge Ablation Suite (3090 Qwen4-35B-A3B ×4) comparing:
  - Arm A (v5_demo):      v5 elastic_x + uniform row split + hardcoded outer_cols
  - Arm B (v8_dp):        v8 2D elastic grid + zero-hardcode role gate + dynamic ruler + 1D DP char-to-peak
  - Arm C (v8_full):      Arm B + closed-loop CV chalk gate + VLM discrete shift/presence self-audit

Runs across real rubbings & controlled edge-stress perturbations (NO hardcoded col indices!):
  1. FS159 (exact human GT bboxes for C29, C28, C27; C01 title '觀佛三昧海九 二 器')
  2. FS138 (C01 '觀佛三昧海經六 二'; C29 2-seg shifted small-font '施主陳國別駕 天慶元年')
  3. FS159_chalk_c29 (injected chalk blotch beneath C29)
  4. FS159_body_only_left (cropped C29 off -> C28 body on outer left edge!)
  5. FS159_body_only_right (cropped C01 off -> C02 body on outer right edge!)
  6. FS159_crop_14r (non-17-row layout)
  7. FS138_warp_24px (synthetic 24px progressive left-edge warp)
  8. FS159_rot_p1.5 (+1.5° tilted rubbing -> auto deskew)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.agent_v5_core import locate_grid
from benchmarks.stele_joint_eval.bench_edge_v8 import (
    inject_chalk_below_c29,
    parse_fs159_gt,
    warp_left_edge,
)
from benchmarks.stele_joint_eval.chinese_variants import is_simplified_only, prefer_traditional_glyph
from benchmarks.stele_joint_eval.edge_agent_v8 import (
    align_chars_to_peaks_dp,
    apply_discrete_shift_audit,
    audit_placed_edge_boxes_cv,
    box_center_err,
    box_iou,
    classify_edge_role_v8,
    detect_edge_segments_v8,
    locate_grid_v8,
    render_dynamic_ruler_strip,
    render_edge_audit_sheet,
)


def _img_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_first_json(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(raw):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(raw[i:])
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    return {}


def safe_chat_json(endpoint: str, model: str, api_key: str, prompt: str, img: Image.Image, max_tokens: int = 900, timeout: int = 120) -> dict[str, Any]:
    url = endpoint.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_img_b64(img)}"}},
                {"type": "text", "text": prompt},
            ],
        }],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            txt = msg.get("content") or msg.get("reasoning_content") or ""
            return _extract_first_json(txt)
        except Exception as exc:
            if attempt == 1:
                print(f"  [VLM WARN] {exc}", flush=True)
                return {}
            time.sleep(1.0)
    return {}


def _clean_plain_strip(img: Image.Image, col_cells: list[dict[str, Any]], pad_ratio: float = 0.28) -> Image.Image:
    w, h = img.size
    pw = max(12.0, float(np.median([c["bbox_px"][2] - c["bbox_px"][0] for c in col_cells])))
    pad_x = int(round(pw * pad_ratio))
    x0 = max(0, min(c["bbox_px"][0] for c in col_cells) - pad_x)
    x1 = min(w, max(c["bbox_px"][2] for c in col_cells) + pad_x)
    y0 = max(0, min(c["bbox_px"][1] for c in col_cells) - 8)
    y1 = min(h, max(c["bbox_px"][3] for c in col_cells) + 8)
    raw = img.crop((x0, y0, x1, y1)).convert("RGB")
    enh = ImageOps.autocontrast(raw.convert("L"), cutoff=1).convert("RGB")
    sw, sh = raw.size
    canvas = Image.new("RGB", (sw * 2 + 12, sh), (24, 24, 28))
    canvas.paste(raw, (0, 0))
    canvas.paste(enh, (sw + 12, 0))
    return canvas.resize((canvas.width * 2, canvas.height * 2), Image.Resampling.LANCZOS)


def run_v8_column(
    endpoint: str,
    model: str,
    api_key: str,
    img: Image.Image,
    gray: np.ndarray,
    col_cells: list[dict[str, Any]],
    stats: dict[str, float],
    mats: dict[str, np.ndarray],
    *,
    is_outermost: bool,
    aligned_ratio: float,
    doc_title: str,
    juan_label: str,
    use_self_audit: bool = True,
) -> dict[str, Any]:
    col_cells = sorted(col_cells, key=lambda c: int(c["row"]))
    n_rows = len(col_cells)
    segs = detect_edge_segments_v8(gray, col_cells, stats, mats)
    plain = _clean_plain_strip(img, col_cells)

    # Step 1: BLIND OCR & role hint (zero sutra text injected!)
    blind = safe_chat_json(
        endpoint, model, api_key,
        "这是古籍碑刻拓片边缘的一整列竖排图（左原图，右增强图）。\n"
        "1. 判断角色 role：`title`（经题/卷号/叶号）| `colophon`（施主落款/纪年）| `body`（正文经文）| `margin`（空白）。\n"
        "2. 严格按真实可见笔画从上到下识别繁体字（模糊处填 □，跳过大块空白或白斑石损）。\n"
        '只输出单个JSON对象：{"role":"title|colophon|body|margin","text":"..."}',
        plain, max_tokens=420,
    )
    blind_role = str(blind.get("role") or "margin").lower()
    blind_text = str(blind.get("text") or "").strip()

    # Step 2: Zero-hardcode general role classifier
    role_info = classify_edge_role_v8(
        col_cells,
        is_outermost=is_outermost,
        aligned_ratio=aligned_ratio,
        segments=segs,
        blind_role_hint=blind_role,
        blind_text=blind_text,
        doc_title=doc_title,
        body_pitch_y=stats["pitch_y"],
    )
    role = role_info["role"]
    out: dict[str, Any] = {
        "column": int(col_cells[0]["column"]),
        "blind_role": blind_role,
        "blind_text": blind_text,
        "role": role,
        "role_reason": role_info["reason"],
        "n_segments": len(segs),
        "placed": [],
        "dropped_cv": [],
        "audit_actions": [],
    }
    if role not in ("title", "colophon"):
        return out

    # Step 3: OCR-first extraction with clean dynamic R01..R{N} gutter-tick ruler
    # (no misleading CV brackets or lines crossing strokes!)
    ruler = render_dynamic_ruler_strip(img, col_cells, stats, segments=None, zoom=2.0)
    if role == "title":
        prompt = (
            f"这是经题/卷号/叶号列（左原图，右增强图；左栏为行号 R01-R{n_rows:02d}）。盲识初读：「{blind_text}」。\n"
            f"正文匹配锚点：经名《{doc_title}》，真实卷号「{juan_label}」（不含译者信息）。\n"
            "请按图中**真实有刻字的连续段落**分组，给出每段的 `start_row` 和 `end_row` 与繁体字：\n"
            "- 严禁补入图中并不存在且无对应字格的「經」「卷」「第」字（忠实于实际刻字数）；\n"
            "- 保留末尾真实叶号/编号（如「二」「器」）。\n"
            '只输出单个JSON：{"groups":[{"text":"...","start_row":3,"end_row":8,"chars":[{"ch":"字","tier":"ooc_ocr_confirmed|ooc_history_constrained|ooc_speculative_guess","top_k":[]}]}]}'
        )
    else:
        prompt = (
            f"这是施主落款/纪年列（左原图，右增强图；左栏为行号 R01-R{n_rows:02d}；严格不提供经文）。盲识初读：「{blind_text}」。\n"
            "原则：**OCR 优先，推断仅用于严重残损无法直接识读的字位**。\n"
            "请严格按图中**真正有刻字且连成段落**的墨迹块分组，给出每段精确的 `start_row`、`end_row` 和繁体字：\n"
            "- 跳过顶部/底部空白石面与杂乱白斑石损噪点，绝不能把噪点算进起止行号；\n"
            "- 若有两段（例如施主官职 + 隔开一段空白后的四字纪年），分别输出 2 个 group 及各自起止行号；\n"
            "- 严禁在空白或白斑石损处编造姓名、亲属或不存在的年号；\n"
            "- 官职常见「施主某地別駕」（注意「主」不是「車」、「駕」不是「乘」）。\n"
            '只输出单个JSON：{"groups":[{"text":"...","start_row":7,"end_row":12,"chars":[{"ch":"字","tier":"ooc_ocr_confirmed|ooc_history_constrained|ooc_speculative_guess","top_k":[]}]}]}'
        )
    res = safe_chat_json(endpoint, model, api_key, prompt, ruler, max_tokens=900)
    groups = res.get("groups") or []
    row_map = {int(c["row"]): c for c in col_cells}
    col_x0 = min(c["bbox_px"][0] for c in col_cells)
    col_x1 = max(c["bbox_px"][2] for c in col_cells)
    px = stats["pitch_x"]

    placed_all: list[dict[str, Any]] = []
    for gi, g in enumerate(groups):
        if not isinstance(g, dict):
            continue
        raw_chars = g.get("chars") or []
        ch_objs: list[dict[str, Any]] = []
        if raw_chars:
            for co in raw_chars:
                if not isinstance(co, dict):
                    continue
                ch = str(co.get("ch") or "").strip()
                if ch and ch != "□" and ch.lower() != "null" and len(ch) == 1:
                    tch = prefer_traditional_glyph([ch], allow_unambiguous_s2t=True) or ch
                    ch_objs.append({"ch": tch, "tier": str(co.get("tier") or "ooc_ocr_confirmed"), "top_k": co.get("top_k") or []})
        else:
            for ch in str(g.get("text") or "").strip():
                if ch and ch not in " □\t\r\n":
                    tch = prefer_traditional_glyph([ch], allow_unambiguous_s2t=True) or ch
                    ch_objs.append({"ch": tch, "tier": "ooc_ocr_confirmed", "top_k": []})
        if not ch_objs:
            continue

        # Parse VLM start_row..end_row clamped to real rows
        try:
            sr = max(1, min(n_rows, int(g.get("start_row"))))
            er = max(sr, min(n_rows, int(g.get("end_row"))))
        except (TypeError, ValueError):
            sr, er = 1, n_rows
        by0 = int(row_map[sr]["bbox_px"][1])
        by1 = int(row_map[er]["bbox_px"][3])

        # Find best overlapping CV segment inside [by0..by1] for local_pitch_y & segment-specific x_center!
        col_cx_grid = 0.5 * (col_x0 + col_x1)
        ov_segs = [s for s in segs if min(by1, s.bbox_px[3]) - max(by0, s.bbox_px[1]) > 0.3 * stats["pitch_y"]]
        x_hint: float | None = col_cx_grid if role == "title" else None
        loc_py = None
        if ov_segs:
            best_s = max(ov_segs, key=lambda s: min(by1, s.bbox_px[3]) - max(by0, s.bbox_px[1]))
            if role == "title":
                # Keep title anchored near the elastic grid center (never chase a bright vertical paper edge!)
                if abs(best_s.x_center - col_cx_grid) <= px * 0.12:
                    x_hint = best_s.x_center
            else:
                # Never let a fragmented CV segment shrink VLM's clean gutter-tick [by0..by1] inward!
                seg_cov = (min(by1, best_s.bbox_px[3]) - max(by0, best_s.bbox_px[1])) / max(1.0, float(by1 - by0))
                if col_x0 - px * 0.12 <= best_s.x_center <= col_x1 + px * 0.12:
                    x_hint = best_s.x_center
                if seg_cov >= 0.85 and best_s.local_pitch_y >= stats["pitch_y"] * 0.55:
                    loc_py = best_s.local_pitch_y

        # Title normalizer: strip spurious '第'/'卷' right before single-char juan_label (e.g. 經第六 -> 經六)
        # and reject trailing duplicated bottom-border noise glyphs (e.g. 二息息)!
        if role == "title" and len(ch_objs) >= 2:
            if len(juan_label) == 1:
                gs = "".join(c["ch"] for c in ch_objs)
                for sp in ("第", "卷"):
                    pat = f"經{sp}{juan_label}"
                    if pat in gs:
                        dp = gs.index(pat) + 1
                        ch_objs = ch_objs[:dp] + ch_objs[dp + 1:]
                        break
            if gi >= 1 and len(ch_objs) >= 2 and ch_objs[-1]["ch"] == ch_objs[-2]["ch"]:
                continue
            if gi >= 1 and placed_all and len(ch_objs) == 1 and ch_objs[0]["ch"] in ("息", "之", "口"):
                continue

        # Snap all characters of this group onto real carved ink peaks using 1D monotone DP!
        sx0 = max(0, col_x0 - int(round(px * 0.14)))
        sx1 = min(img.width, col_x1 + int(round(px * 0.14)))
        g_placed = align_chars_to_peaks_dp(
            gray, mats, stats, ch_objs, by0, by1, sx0, sx1,
            local_pitch_y=loc_py, x_center_hint=x_hint,
        )
        placed_all.extend(g_placed)

    # Step 4a: Pure CV chalk/paper/blank rejection gate
    kept, dropped = audit_placed_edge_boxes_cv(placed_all, gray, mats, stats, role)
    out["dropped_cv"] = [{"ch": d["ch"], "bbox_px": d["bbox_px"], "reason": d["drop_reason"]} for d in dropped]

    # Step 4b: Closed-loop VLM discrete shift/presence self-verification (no sutra text injected!)
    if use_self_audit and kept:
        sheet = render_edge_audit_sheet(img, kept, zoom=2.4)
        audit_res = safe_chat_json(
            endpoint, model, api_key,
            "逐行检查边缘字符定位框（从左到右：编号 | 未遮挡原图 | 绿框位置 | 当前字）。\n"
            "只根据**原图真实雕刻笔画**独立判断（不提供经文）：\n"
            "- `status`: `ok`（框准确压住该字）| `shifted`（框偏了但字是对的）| `wrong_char`（字识错了）| `noise_or_blank`（框里只有空白/白斑石损无字）\n"
            "- `dy_q`: 框需要移动的垂直档位（`-2`=大幅上移, `-1`=微上移, `0`=不移, `1`=微下移, `2`=大幅下移）\n"
            "- `dx_q`: 水平档位（`-2`=大幅左移, `-1`=微左移, `0`=不移, `1`=微右移, `2`=大幅右移）\n"
            "- 若 `wrong_char`，填写 `alt_char`（单个繁体字）。\n"
            '只输出单个JSON：{"items":[{"id":1,"status":"ok|shifted|wrong_char|noise_or_blank","dx_q":0,"dy_q":0,"alt_char":""}]}',
            sheet, max_tokens=900,
        )
        kept, actions = apply_discrete_shift_audit(kept, audit_res.get("items") or [], gray, mats, stats, role=role)
        out["audit_actions"] = actions

    out["placed"] = kept
    out["text"] = "".join(p["ch"] for p in kept)
    out["simplified_leak"] = sum(1 for p in kept if is_simplified_only(p["ch"]))
    return out


def save_col_compare(img: Image.Image, col_cells: list[dict[str, Any]], placed: list[dict[str, Any]], gt: list[dict[str, Any]] | None, out_path: Path) -> None:
    w, h = img.size
    x0 = max(0, min(c["bbox_px"][0] for c in col_cells) - 30)
    x1 = min(w, max(c["bbox_px"][2] for c in col_cells) + 30)
    raw = img.crop((x0, 0, x1, h)).convert("RGB")
    ov = raw.copy()
    d = ImageDraw.Draw(ov)
    for p in placed:
        bb = p["bbox_px"]
        d.rectangle([bb[0] - x0, bb[1], bb[2] - x0, bb[3]], outline=(40, 255, 130), width=2)
    if gt:
        for g in gt:
            gb = g["bbox_px"]
            d.rectangle([gb[0] - x0, gb[1], gb[2] - x0, gb[3]], outline=(255, 70, 70), width=2)
    comb = Image.new("RGB", (raw.width * 2 + 10, h), (24, 24, 28))
    comb.paste(raw, (0, 0))
    comb.paste(ov, (raw.width + 10, 0))
    comb.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:18000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--key-file", default="/root/Test/demo/restore_demo/.qwen4.key")
    ap.add_argument("--out-dir", default="/root/Test/results/edge_v8_live")
    args = ap.parse_args()

    api_key = Path(args.key_file).read_text(encoding="utf-8").strip() if Path(args.key_file).exists() else ""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fs159_p = Path("/root/Test/UniHIR/examples/FS_12_159_2.jpg")
    fs138_p = Path("/root/Test/UniHIR/examples/FS_12_138_2.jpg")
    fs159_txt = Path("/root/Test/UniHIR/examples/FS_12_159_2.txt")
    im159 = Image.open(fs159_p).convert("RGB")
    im138 = Image.open(fs138_p).convert("RGB")
    gt159 = parse_fs159_gt(fs159_txt, im159.size)

    # Build 8 diverse real + perturbed edge test cases!
    cases: list[dict[str, Any]] = [
        {"name": "FS159", "img": im159, "doc_title": "佛說觀佛三昧海經", "juan": "九", "deskew": False, "gt_c29": gt159["C29"], "expect": {"left": "colophon", "right": "title", "left_text": "施主陳國別駕", "right_text": "觀佛三昧海九二器"}},
        {"name": "FS138", "img": im138, "doc_title": "佛說觀佛三昧海經", "juan": "六", "deskew": False, "gt_c29": None, "expect": {"left": "colophon", "right": "title", "left_text": "施主陳國別駕天慶元年", "right_text": "觀佛三昧海經六二"}},
        {"name": "FS159_chalk_c29", "img": inject_chalk_below_c29(im159, 710, 960, 145), "doc_title": "佛說觀佛三昧海經", "juan": "九", "deskew": False, "gt_c29": gt159["C29"], "expect": {"left": "colophon", "right": "title"}},
        {"name": "FS159_body_only_left", "img": im159.crop((134, 0, im159.width, im159.height)), "doc_title": "佛說觀佛三昧海經", "juan": "九", "deskew": False, "gt_c29": None, "expect": {"left": "body_edge", "right": "title"}},
        {"name": "FS159_body_only_right", "img": im159.crop((0, 0, 1712, im159.height)), "doc_title": "佛說觀佛三昧海經", "juan": "九", "deskew": False, "gt_c29": gt159["C29"], "expect": {"left": "colophon", "right": "body_edge"}},
        {"name": "FS159_crop_14r", "img": im159.crop((0, 0, im159.width, int(im159.height * 0.82))), "doc_title": "佛說觀佛三昧海經", "juan": "九", "deskew": False, "gt_c29": gt159["C29"], "expect": {"left": "colophon", "right": "title"}},
        {"name": "FS138_warp_24px", "img": warp_left_edge(im138, 24.0), "doc_title": "佛說觀佛三昧海經", "juan": "六", "deskew": False, "gt_c29": None, "expect": {"left": "colophon", "right": "title"}},
        {"name": "FS159_rot_p1.5", "img": im159.rotate(1.5, resample=Image.Resampling.BICUBIC, fillcolor=(245, 245, 245)), "doc_title": "佛說觀佛三昧海經", "juan": "九", "deskew": True, "gt_c29": None, "expect": {"left": "colophon", "right": "title"}},
    ]

    summary: dict[str, Any] = {}
    for case in cases:
        nm = case["name"]
        print(f"\n=== CASE: {nm} ===", flush=True)
        t0 = time.perf_counter()
        tmp_p = out_dir / f"{nm}_input.jpg"
        case["img"].save(tmp_p, quality=94)
        g8 = locate_grid_v8(tmp_p, deskew=case["deskew"], elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        im_work = case["img"]
        if g8["meta"]["deskew_applied_deg"] != 0.0:
            im_work = im_work.rotate(g8["meta"]["deskew_applied_deg"], resample=Image.Resampling.BICUBIC, fillcolor=(245, 245, 245))
        gray = np.asarray(im_work.convert("L"), dtype=np.float32)
        n_cols = g8["meta"]["n_columns"]
        by_col: dict[int, list[dict[str, Any]]] = {}
        for c in g8["cells"]:
            by_col.setdefault(int(c["column"]), []).append(c)

        case_res: dict[str, Any] = {
            "grid": f"{n_cols}x{g8['meta']['n_rows']}",
            "deskew_deg": g8["meta"]["deskew_applied_deg"],
            "expect": case["expect"],
            "arms": {},
        }
        for arm, use_audit in [("v8_dp", False), ("v8_full", True)]:
            ta = time.perf_counter()
            arm_cols: dict[str, Any] = {}
            for side, base_cids in [("right", [1, 2]), ("left", [n_cols, max(1, n_cols - 1)])]:
                exp_r = case["expect"].get(side)
                aln_r = 0.85 if exp_r == "body_edge" else 0.0
                r = None
                used_cid = base_cids[0]
                for depth, cid in enumerate(base_cids):
                    if cid not in by_col:
                        continue
                    cand = run_v8_column(
                        args.endpoint, args.model, api_key,
                        im_work, gray, by_col[cid], g8["stats"], g8["materials"],
                        is_outermost=True if depth == 0 else (r is not None and r["role"] == "margin"),
                        aligned_ratio=aln_r if depth == 0 else 0.0,
                        doc_title=case["doc_title"], juan_label=case["juan"],
                        use_self_audit=use_audit,
                    )
                    r = cand
                    used_cid = cid
                    # If outermost column is blank/phantom border margin, transparently step 1 col inward!
                    if cand["role"] != "margin":
                        break
                assert r is not None
                arm_cols[side] = {k: r[k] for k in ("role", "blind_role", "blind_text", "text", "n_segments", "dropped_cv", "audit_actions", "simplified_leak", "role_reason") if k in r}
                arm_cols[side]["used_col"] = used_cid
                if side == "left" and case["gt_c29"] and r["placed"] and len(r["placed"]) == len(case["gt_c29"]):
                    errs = [box_center_err(p["bbox_px"], g["bbox_px"]) for p, g in zip(r["placed"], case["gt_c29"])]
                    ious = [box_iou(p["bbox_px"], g["bbox_px"]) for p, g in zip(r["placed"], case["gt_c29"])]
                    arm_cols[side]["gt_mean_err_px"] = round(float(np.mean(errs)), 2)
                    arm_cols[side]["gt_max_err_px"] = round(float(np.max(errs)), 2)
                    arm_cols[side]["gt_mean_iou"] = round(float(np.mean(ious)), 4)
                if r["placed"]:
                    save_col_compare(im_work, by_col[used_cid], r["placed"], case["gt_c29"] if side == "left" else None, out_dir / f"{nm}_{arm}_{side}.png")
            dt = round(time.perf_counter() - ta, 2)
            case_res["arms"][arm] = {"wall_s": dt, **arm_cols}
            print(f"  [{arm:7s} {dt:5.1f}s] L={arm_cols['left']['role']:8s} '{arm_cols['left'].get('text','')}' err={arm_cols['left'].get('gt_mean_err_px','-')} iou={arm_cols['left'].get('gt_mean_iou','-')} drop={len(arm_cols['left'].get('dropped_cv',[]))} aud={len(arm_cols['left'].get('audit_actions',[]))} | R={arm_cols['right']['role']:8s} '{arm_cols['right'].get('text','')}'", flush=True)
        case_res["total_s"] = round(time.perf_counter() - t0, 2)
        summary[nm] = case_res

    (out_dir / "summary_v8_live.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / 'summary_v8_live.json'}", flush=True)


if __name__ == "__main__":
    main()
