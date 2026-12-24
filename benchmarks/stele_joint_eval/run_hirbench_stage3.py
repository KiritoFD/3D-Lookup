"""Stage 3 daemon for HIRBench Pass 1:
  det.json + dgl_mask.png (+ optional dino.json)
    -> fused single-char boxes (with DGL gap recovery for erased glyphs)
    -> resident AutoHDR reg_model (GPU 1, loaded ONCE)
    -> resident JointRetriever alignment (CPU, loaded ONCE)
    -> optional 3090 qwen4-35b-a3b edge VLM reasoning (unaligned cols only)
    -> repair_boxes.plan_repair_boxes + apply_image_policy
    -> COMPLETE qwen_input/ handoff bundle (swap-ready for any generator!)
    -> eval_stage3.json vs HIRBench GT boxes & characters

Watches `<out_root>/pages/*/stage12_done.json` and writes `<page>/stage3_done.json`.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[2]
AUTOHDR_ROOT = Path("/root/bagel_exp/AutoHDR")
for p in (str(REPO_ROOT), str(AUTOHDR_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks.stele_joint_eval.agent_v5_core import retrieve_and_align, update_visual_consensus
from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import build_stele_prompt
from benchmarks.stele_joint_eval.degradation_sim.qwen21_pipeline_restore import (
    crop_with_pad,
    estimate_damage_meta,
)
from benchmarks.stele_joint_eval.edge_agent_v9 import (
    bridge_anchored_gaps_v9,
    bridge_cross_col_tails_v9,
    extract_json_tolerant,
)
from benchmarks.stele_joint_eval.edge_ooc_reasoner import infer_doc_juan_context
from benchmarks.stele_joint_eval.repair_boxes import (
    SMART_MIN_BLUE,
    apply_image_policy,
    plan_repair_boxes,
)
from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import _add_observation
from benchmarks.stele_joint_eval.stage3_final_fulltext_vlm import to_trad
from utils.recognition import batch_char_recog_exe
from utils.reg_wrapper import reg_model


def _estimate_pitch(boxes: list[list[float]]) -> tuple[float, float]:
    if not boxes:
        return 52.0, 52.0
    arr = np.asarray(boxes, dtype=np.float32)
    wh = np.maximum(1.0, arr[:, 2:] - arr[:, :2])
    px = float(np.median(wh[:, 0]))
    py = float(np.median(wh[:, 1]))
    # Refine pitch from nearest-neighbor column/row centers if enough boxes
    if len(arr) >= 20:
        c = (arr[:, :2] + arr[:, 2:]) * 0.5
        dx = np.abs(c[:, 0:1] - c[None, :, 0])
        dy = np.abs(c[:, 1:2] - c[None, :, 1])
        same_col = (dx < 0.45 * px) & (dy > 0.65 * py) & (dy < 1.8 * py)
        if same_col.any():
            py = float(np.median(dy[same_col]))
        same_row = (dy < 0.45 * py) & (dx > 0.75 * px) & (dx < 2.0 * px)
        if same_row.any():
            px = float(np.median(dx[same_row]))
    return max(20.0, px), max(20.0, py)


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(0.0, br - tl).prod(axis=-1)
    aa = np.maximum(1.0, a[:, 2:] - a[:, :2]).prod(axis=-1)
    ab = np.maximum(1.0, b[:, 2:] - b[:, :2]).prod(axis=-1)
    return inter / np.maximum(1.0, aa[:, None] + ab[None, :] - inter)


def fuse_det_and_dgl_boxes(
    detections: list[dict],
    dgl_mask: np.ndarray,
    img_wh: tuple[int, int],
    dino_dets: list[dict] | None = None,
    dino_thr: float = 0.30,
) -> tuple[list[dict], dict]:
    """Build single-character cells from AutoHDR det_model (+ optional DINO) + DGL erased gaps."""
    W, H = img_wh
    auto = [d for d in detections if len(d.get("bbox", [])) == 4]
    dino = [d for d in (dino_dets or []) if float(d.get("score", 0.0)) >= dino_thr and len(d.get("bbox", [])) == 4]
    px, py = _estimate_pitch([d["bbox"] for d in (auto + dino)])

    def _clip(b):
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        x0 = max(0, min(W - 2, x0))
        y0 = max(0, min(H - 2, y0))
        x1 = max(x0 + 1, min(W, x1))
        y1 = max(y0 + 1, min(H, y1))
        return [x0, y0, x1, y1]

    items: list[dict] = []
    matched_d = set()
    if auto and dino:
        ab = np.asarray([d["bbox"] for d in auto], dtype=float)
        db = np.asarray([d["bbox"] for d in dino], dtype=float)
        ac = (ab[:, :2] + ab[:, 2:]) * 0.5
        dc = (db[:, :2] + db[:, 2:]) * 0.5
        dist = np.linalg.norm((ac[:, None] - dc[None, :]) / np.array([px, py]), axis=-1)
        ii, jj = linear_sum_assignment(np.where(dist < 0.45, dist, 1e4))
        matched_a = {}
        for i, j in zip(ii, jj):
            if dist[i, j] < 0.45:
                matched_a[int(i)] = int(j)
                matched_d.add(int(j))
        for i, a in enumerate(auto):
            if i in matched_a:
                dn = dino[matched_a[i]]
                box = _clip(dn["bbox"] if float(dn["score"]) >= 0.45 else a["bbox"])
                items.append({"bbox_px": box, "auto_score": float(a["score"]), "dino_score": float(dn["score"]), "box_source": "auto+dino"})
            else:
                items.append({"bbox_px": _clip(a["bbox"]), "auto_score": float(a["score"]), "dino_score": 0.0, "box_source": "auto"})
        for j, dn in enumerate(dino):
            if j not in matched_d:
                items.append({"bbox_px": _clip(dn["bbox"]), "auto_score": 0.0, "dino_score": float(dn["score"]), "box_source": "dino"})
    else:
        for a in auto:
            items.append({"bbox_px": _clip(a["bbox"]), "auto_score": float(a["score"]), "dino_score": 0.0, "box_source": "auto"})

    # Recover completely erased characters flagged by DGL blue mask with no overlapping detector box
    m_bin = dgl_mask > 127
    n_dgl_cc = 0
    if m_bin.any():
        labels, _ = ndimage.label(m_bin, structure=np.ones((3, 3), dtype=bool))
        det_arr = np.asarray([it["bbox_px"] for it in items], dtype=float) if items else np.zeros((0, 4))
        new_dgl = []
        for lbl, sl in enumerate(ndimage.find_objects(labels), 1):
            if sl is None:
                continue
            ys, xs = sl
            w_cc, h_cc = xs.stop - xs.start, ys.stop - ys.start
            if w_cc < 0.35 * px or h_cc < 0.35 * py:
                continue
            cols = max(1, int(w_cc / px + 0.55))
            rows = max(1, int(h_cc / py + 0.55))
            xedges = np.linspace(xs.start, xs.stop, cols + 1).round().astype(int)
            yedges = np.linspace(ys.start, ys.stop, rows + 1).round().astype(int)
            for y0, y1 in zip(yedges[:-1], yedges[1:]):
                for x0, x1 in zip(xedges[:-1], xedges[1:]):
                    sub = labels[y0:y1, x0:x1] == lbl
                    if int(sub.sum()) < 0.16 * px * py:
                        continue
                    yy, xx = np.nonzero(sub)
                    cand = _clip([x0 + xx.min(), y0 + yy.min(), x0 + xx.max() + 1, y0 + yy.max() + 1])
                    if len(det_arr):
                        iou = _iou_matrix(np.asarray([cand], dtype=float), det_arr)[0]
                        if float(iou.max()) >= 0.20:
                            continue
                        # Also check center proximity
                        cc = np.array([(cand[0] + cand[2]) * 0.5, (cand[1] + cand[3]) * 0.5])
                        dc = (det_arr[:, :2] + det_arr[:, 2:]) * 0.5
                        if float(np.linalg.norm((dc - cc) / np.array([px, py]), axis=-1).min()) < 0.50:
                            continue
                    new_dgl.append(cand)
        for cand in new_dgl:
            items.append({"bbox_px": cand, "auto_score": 0.0, "dino_score": 0.0, "box_source": "dgl_cc"})
            n_dgl_cc += 1

    if not items:
        return [], {"n_auto": len(auto), "n_dino": len(dino), "n_dgl_cc": 0, "n_total_cells": 0, "n_cols": 0, "pitch": [round(px, 2), round(py, 2)]}

    # Right-to-left column clustering
    cxs = np.array([(it["bbox_px"][0] + it["bbox_px"][2]) * 0.5 for it in items])
    order_x = np.argsort(cxs)
    groups: list[list[int]] = []
    cur = [int(order_x[0])]
    for idx in order_x[1:]:
        if cxs[idx] - cxs[cur[-1]] > max(20.0, 0.42 * px):
            groups.append(cur)
            cur = [int(idx)]
        else:
            cur.append(int(idx))
    groups.append(cur)
    groups = groups[::-1]

    cells = []
    for col_id, idxs in enumerate(groups, 1):
        idxs.sort(key=lambda k: (items[k]["bbox_px"][1] + items[k]["bbox_px"][3]) * 0.5)
        for row_id, k in enumerate(idxs, 1):
            it = items[k]
            x0, y0, x1, y1 = it["bbox_px"]
            bf = float(m_bin[y0:y1, x0:x1].mean()) if (x1 > x0 and y1 > y0) else 0.0
            cells.append({
                "cell_id": f"C{col_id:02d}_R{row_id:02d}",
                "column": col_id,
                "row": row_id,
                "bbox_px": it["bbox_px"],
                "auto_score": round(it["auto_score"], 4),
                "dino_score": round(it["dino_score"], 4),
                "blue_frac": round(bf, 4),
                "box_source": it["box_source"],
                "geometry_version": 10,
                "occupancy": "expected_glyph",
                "observations": [],
                "text_hypotheses": [],
                "alignment": None,
                "disposition": "hold",
            })

    stats = {
        "n_auto": len(auto),
        "n_dino": len(dino),
        "n_dgl_cc": n_dgl_cc,
        "n_total_cells": len(cells),
        "n_cols": len(groups),
        "pitch": [round(px, 2), round(py, 2)],
    }
    return cells, stats


def _trad_eq(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    ta = to_trad(a) or a
    tb = to_trad(b) or b
    return ta == tb


def fphdr_gt(path: Path, width: int, height: int) -> list[dict]:
    """Only annotated damage is a restoration target. FPHDR uses pixel xywh."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    sx, sy = width / data["width"], height / data["height"]
    boxes = []
    for c in data["chars"]:
        grade = c.get("grade")
        if grade in (None, "None"):
            continue
        if grade not in ("light", "medium", "severe", "damaged"):
            raise ValueError(f"{path.name}: unknown grade {grade!r}")
        x, y = c["x"], c["y"]
        box = [max(0, x * sx), max(0, y * sy),
               min(width, (x + c["w"]) * sx), min(height, (y + c["h"]) * sy)]
        if box[2] <= box[0] or box[3] <= box[1] or not c.get("txt"):
            raise ValueError(f"{path.name}: invalid damaged character {c!r}")
        boxes.append({"bbox_px": box, "char": c["txt"], "grade": grade})
    return boxes


def _eval_vs_gt(slots: list[dict], gt_boxes: list[dict]) -> dict:
    sub = [s for s in slots if s.get("disposition") == "submit" and s.get("recovered_character")]
    if not gt_boxes:
        return {"n_gt": 0, "n_pred": len(sub), "precision": None, "recall": None, "f1": None, "pred_acc_matched": None}
    if not sub:
        return {"n_gt": len(gt_boxes), "n_pred": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "pred_acc_matched": None}
    pb = np.asarray([s.get("glyph_bbox") or s["bbox"] for s in sub], dtype=float)
    gb = np.asarray([g["bbox_px"] for g in gt_boxes], dtype=float)
    iou = _iou_matrix(pb, gb)
    cost = np.where(iou >= 0.5, 1.0 - iou, 10.0)
    ii, jj = linear_sum_assignment(cost)
    matched = [(int(i), int(j)) for i, j in zip(ii, jj) if iou[i, j] >= 0.5]
    tp = len(matched)
    p = tp / len(sub)
    r = tp / len(gt_boxes)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    correct = sum(1 for i, j in matched if _trad_eq(sub[i].get("recovered_character"), gt_boxes[j].get("char")))
    exact = sum(sub[i]["recovered_character"] == gt_boxes[j]["char"] for i, j in matched)
    pred_acc = (correct / tp) if tp > 0 else None
    return {
        "n_gt": len(gt_boxes),
        "n_pred": len(sub),
        "tp_iou05": tp,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "correct_matched": correct,
        "correct_exact": exact,
        "pred_acc_exact": round(exact / tp, 4) if tp else None,
        "pred_acc_matched": round(pred_acc, 4) if pred_acc is not None else None,
        "end2end_char_recall": round(correct / len(gt_boxes), 4),
    }


def _vlm_rows(text):
    # Qwen may emit a fenced top-level list instead of the requested object.
    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            obj, _ = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            continue
        rows = obj.get("rows") if isinstance(obj, dict) else obj
        if isinstance(rows, list) and any(isinstance(r, dict) and "row" in r for r in rows):
            return rows
    obj = extract_json_tolerant(text)
    return (obj.get("rows") or []) if isinstance(obj, dict) else []


def _vlm_parts(cells):
    # Wide connected groups can span several physical columns. Keep the
    # original cell IDs and split only the VLM view, never the repair boxes.
    def center(cell):
        x0, _, x1, _ = cell["bbox_px"]
        return (x0 + x1) / 2

    width = float(np.median([c["bbox_px"][2] - c["bbox_px"][0] for c in cells]))
    groups = []
    for cell in sorted(cells, key=center, reverse=True):
        if not groups or center(groups[-1][0]) - center(cell) > 0.8 * width:
            groups.append([])
        groups[-1].append(cell)
    for group in groups:
        group.sort(key=lambda c: c["row"])
        for start in range(0, len(group), 18):
            yield group[start:start + 18]


def _vlm_edge_refine(
    endpoint: str,
    model: str,
    api_key: str,
    raw_rgb: Image.Image,
    cells: list[dict],
    full_text: str,
    doc_title: str,
    juan_full: str,
    min_blue: float,
    *,
    align_ok: bool = True,
    workers: int = 4,
    cache_dir: Path | None = None,
) -> dict:
    """Calibrate unaligned edges, or all candidate columns if retrieval failed."""
    by_col: dict[int, list[dict]] = {}
    for c in cells:
        by_col.setdefault(c["column"], []).append(c)
    max_col = max(by_col) if by_col else 0
    target_cols = []
    for cid in sorted(by_col):
        cc = sorted(by_col[cid], key=lambda x: x["row"])
        n_aln = sum(1 for c in cc if (c.get("alignment") or {}).get("character"))
        n_cand = sum(1 for c in cc if c.get("is_candidate"))
        if n_cand <= 0:
            continue
        if align_ok:
            if n_aln <= 2 and (cid <= 2 or cid >= max_col - 1):
                target_cols.append((cid, cc))
        else:
            # Retrieval failed/rejected: run VLM on EVERY column that has candidate slots!
            if n_aln <= 2:
                target_cols.append((cid, cc))
    if not target_cols:
        return {"called": False, "align_ok": align_ok, "vlm_cols": [], "cols": {}}

    W, H = raw_rgb.size
    out = {"called": True, "align_ok": align_ok, "workers": workers, "vlm_cols": [cid for cid, _ in target_cols], "cols": {}}
    previous = {}
    if cache_dir is not None and model == "fphdr-q27":
        report = cache_dir.parent / "vlm_edge.json"
        if report.is_file():
            previous = json.loads(report.read_text(encoding="utf-8"))["cols"]
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    ctx_header = (
        f"已知整页全文如下（文献：《{doc_title}》{juan_full}）：\n"
        if align_ok
        else "注意：本页未在当前经藏库中检索对齐（以下为 AutoHDR OCR 初稿全文，□ 表示低置信度/缺失字）：\n"
    )
    task_hint = (
        f"现在请结合整页上下文、经题/卷数/落款规律以及截图与 AutoHDR OCR 候选，精校边缘列 "
        if align_ok
        else "请结合整页上下文语义、佛经/古籍常见表达、截图笔画与 AutoHDR OCR 候选，逐格精校该列（重点推断 blue_frac 高的破损格与 ocr_top3 低置信度格）"
    )

    def _request_strip(item: tuple[int, list[dict]], structured: bool) -> tuple[int, dict, dict]:
        cid, cc = item
        x0 = max(0, min(c["bbox_px"][0] for c in cc) - 18)
        x1 = min(W, max(c["bbox_px"][2] for c in cc) + 18)
        y0 = max(0, min(c["bbox_px"][1] for c in cc) - 14)
        y1 = min(H, max(c["bbox_px"][3] for c in cc) + 14)
        strip = raw_rgb.crop((x0, y0, x1, y1)).convert("RGB")
        dr = ImageDraw.Draw(strip)
        for c in cc:
            bx0, by0, bx1, by1 = c["bbox_px"]
            outline = (255, 165, 0) if c.get("is_candidate") else (80, 230, 120)
            dr.rectangle([bx0 - x0, by0 - y0, bx1 - x0, by1 - y0], outline=outline, width=2)
            dr.text((max(0, bx0 - x0 + 2), max(0, by0 - y0 + 2)), f"R{c['row']}", fill=(255, 220, 80))

        buf = io.BytesIO()
        strip.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        rows_desc = "\n".join(
            f"- R{c['row']}: {'[待修] ' if c.get('is_candidate') else ''}ocr_top3={list(zip(c['top10_chars'][:3], [round(p, 2) for p in c['top10_probs'][:3]]))}, "
            f"blue_frac={c['blue_frac']:.2f}, src={c['box_source']}"
            for c in cc
        )
        prompt = (
            f"你是古代石碑拓片校勘专家。{ctx_header}"
            f"{full_text}\n\n"
            f"{task_hint} C{cid:02d}（橙框为待修破损格，绿框为完好格）：\n"
            f"{rows_desc}\n"
            "注意：如果某个框其实是空白石面/噪点（无字），设 is_blank=true, char=null。"
            "保留繁体字，不要写简体。只输出 JSON："
            '{"rows":[{"row":1,"char":"單字或null","is_blank":false,"conf":0.0}]}'
        )
        payload = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }],
            "max_tokens": min(1400, 64 * len(cc) + 180),
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if cache_dir is not None:
            if structured:
                # Constrain only truncated replies. Include this setting in the cache key.
                payload["response_format"] = {"type": "json_object"}
            body_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            cache = cache_dir / f"C{cid:02d}_{body_hash}.json"
            if cache.is_file():
                saved = json.loads(cache.read_text())
                parsed = {int(k): v for k, v in saved["parsed"].items()}
                return cid, {**saved, "cached": True}, parsed
        try:
            req = urllib.request.Request(
                endpoint.rstrip("/") + "/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=int(os.environ.get("OURS_VLM_TIMEOUT", "75"))) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            s = (data["choices"][0]["message"].get("content") or "").strip()
            rows = _vlm_rows(s)
            parsed = {}
            for r in rows:
                if not isinstance(r, dict):
                    continue
                rn = r.get("row")
                try:
                    r_int = int(str(rn).lstrip("Rr"))
                except Exception:
                    continue
                ch = r.get("char")
                ch = to_trad(ch.strip()) if (isinstance(ch, str) and len(ch.strip()) == 1 and not r.get("is_blank")) else None
                parsed[r_int] = {
                    "char": ch,
                    "is_blank": bool(r.get("is_blank", False)),
                    "conf": float(r.get("conf", 0.5) or 0.5),
                }
            record = {"wall_s": round(time.perf_counter() - t0, 2), "parsed": parsed,
                      "model": model, "port": urllib.parse.urlsplit(endpoint).port}
            if "response_format" in payload:
                record["response_format"] = payload["response_format"]
                if set(parsed) != {c["row"] for c in cc}:
                    return cid, {"error": f"Incomplete structured retry for C{cid:02d}",
                                 "received_rows": sorted(parsed)}, {}
            if not parsed:
                record.update(finish_reason=data["choices"][0].get("finish_reason"), response=s[:2000])
            if cache_dir is not None and parsed:
                cache_dir.mkdir(exist_ok=True)
                temp = cache.with_suffix(".tmp")
                temp.write_text(json.dumps(record, ensure_ascii=False))
                temp.replace(cache)
                print(f"[VLM] {cache_dir.parent.parent.name} C{cid:02d} rows={len(parsed)} {record['wall_s']}s", flush=True)
            return cid, record, parsed
        except Exception as e:
            return cid, {"error": repr(e)}, {}

    def _retry_short_parts(cid, cc):
        # Local numbering keeps each retry compact. Map back only complete parts.
        parts, merged = [], {}
        for start in range(0, len(cc), 7):
            group = cc[start:start + 7]
            local = [dict(c, row=i) for i, c in enumerate(group, 1)]
            _, rec, parsed = _request_strip((cid, local), True)
            original = [c["row"] for c in group]
            parts.append({"original_rows": original, "response": rec})
            if set(parsed) != set(range(1, len(group) + 1)):
                return cid, {"error": "Incomplete structured retry", "short_parts": parts}, {}
            merged.update({row: parsed[i] for i, row in enumerate(original, 1)})
        return cid, {"model": model, "parsed": merged, "short_parts": parts}, merged

    def _run_strip(item):
        cid, cc = item
        prior = previous.get(f"C{cid:02d}", {})
        allow_parts = cache_dir is not None and model == "fphdr-q27" and len(cc) > 7
        if allow_parts and ("short_parts" in prior or "Incomplete structured retry" in prior.get("error", "")):
            return _retry_short_parts(cid, cc)
        structured = (prior.get("response_format") == {"type": "json_object"}
                      or (not prior.get("parsed") and prior.get("finish_reason") == "length"))
        _, record, parsed = _request_strip(item, structured)
        if (not structured and cache_dir is not None and model == "fphdr-q27"
                and not parsed and record.get("finish_reason") == "length"):
            print(f"[VLM] {cache_dir.parent.parent.name} C{cid:02d} truncated, retrying JSON", flush=True)
            _, retry, parsed = _request_strip(item, True)
            record = {**retry, "first_attempt": record}
        if allow_parts and not parsed and "Incomplete structured retry" in record.get("error", ""):
            _, split, parsed = _retry_short_parts(cid, cc)
            record = {**split, "before_split": record}
        return cid, record, parsed

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        tasks = {}
        for cid, cc in target_cols:
            if cache_dir is None or len(cc) <= 22:
                tasks[ex.submit(_run_strip, (cid, cc))] = (cc, False)
                continue
            for group in _vlm_parts(cc):
                local = [dict(c, row=i) for i, c in enumerate(group, 1)]
                tasks[ex.submit(_run_strip, (cid, local))] = (group, True)
        for fut in as_completed(tasks):
            cid, rec, parsed = fut.result()
            group, split = tasks[fut]
            key = f"C{cid:02d}"
            if split:
                original = [c["row"] for c in group]
                parsed = {original[i-1]: r for i, r in parsed.items() if 1 <= i <= len(group)}
                col = out["cols"].setdefault(key, {"parsed": {}, "parts": [], "model": model})
                col["parts"].append({"original_rows": original, "response": rec})
                if not parsed:
                    col["error"] = "empty VLM strip"
                    col["parsed"].clear()
                elif "error" not in col:
                    col["parsed"].update(parsed)
            else:
                out["cols"][key] = rec
            for c in group:
                pr = parsed.get(c["row"])
                if not pr:
                    continue
                if pr["is_blank"] and c["blue_frac"] < min_blue and (float((c["top10_probs"] or [0])[0]) < 0.12):
                    c["vlm_override"] = {"action": "drop_blank"}
                elif pr["char"]:
                    c["vlm_override"] = {"action": "set_char", "char": pr["char"], "conf": pr["conf"]}
    return out


def process_one_page(
    page_dir: Path,
    reg_inst: reg_model | None,
    char_dict: list[str],
    retriever: JointRetriever,
    chunks_path: Path,
    *,
    bs: int = 64,
    dino_thr: float = 0.30,
    dgl_min_blue: float = SMART_MIN_BLUE,
    crop_size: int = 512,
    fov_scale: float = 3.2,
    use_edge_vlm: bool = False,
    vlm_endpoint: str = "http://127.0.0.1:18000/v1",
    vlm_model: str = "qwen4-35b-a3b",
    vlm_api_key: str = "",
    vlm_workers: int = 4,
    min_align_cells: int = 100,
    min_align_score: float = 50.0,
    fphdr_labels: Path | None = None,
) -> dict:
    t_page = time.perf_counter()
    s1 = page_dir / "stage1_boxes"
    s2 = page_dir / "stage2_dgl"
    s3 = page_dir / "stage3_ocr_align"
    qi = page_dir / "qwen_input"
    crops_dir = qi / "crops"
    masks_dir = qi / "masks"
    for d in (s3, qi, crops_dir, masks_dir):
        d.mkdir(parents=True, exist_ok=True)

    det_obj = json.loads((s1 / "det.json").read_text(encoding="utf-8"))
    norm_path = Path(det_obj["norm_image_path"])
    raw_rgb = Image.open(norm_path).convert("RGB")
    raw_np = np.asarray(raw_rgb)
    raw_gray = np.asarray(raw_rgb.convert("L"), dtype=np.uint8)
    W, H = raw_rgb.size
    dgl_mask_l = Image.open(s2 / "dgl_mask.png").convert("L")
    dgl_mask_np = np.asarray(dgl_mask_l)

    dino_p = s1 / "dino.json"
    dino_dets = json.loads(dino_p.read_text(encoding="utf-8")) if dino_p.exists() else None
    if isinstance(dino_dets, dict):
        dino_dets = dino_dets.get("detections") or []

    # 1. Fuse boxes (det + optional dino + dgl erased gap CC)
    cells, box_stats = fuse_det_and_dgl_boxes(
        det_obj["detections"], dgl_mask_np, (W, H), dino_dets=dino_dets, dino_thr=dino_thr
    )
    if reg_inst is None:
        # Replay an interrupted page without loading another GPU OCR model.
        saved = json.loads((s3 / "fused_cells.json").read_text(encoding="utf-8"))
        cached_ocr = json.loads((s3 / "autohdr_ocr.json").read_text(encoding="utf-8"))
        if saved["cells"] != cells or [r["cell_id"] for r in cached_ocr] != [c["cell_id"] for c in cells]:
            raise ValueError("Cached OCR does not match the detected cells")
    (s3 / "fused_cells.json").write_text(
        json.dumps({"box_stats": box_stats, "cells": cells}, ensure_ascii=False),
        encoding="utf-8",
    )

    # 2. Resident AutoHDR reg_model OCR (inverted grayscale: black ink on white bg)
    t_ocr = time.perf_counter()
    inv_gray = cv2.cvtColor(255 - raw_np, cv2.COLOR_RGB2GRAY)
    char_ims = [inv_gray[c["bbox_px"][1]:c["bbox_px"][3], c["bbox_px"][0]:c["bbox_px"][2]] for c in cells]
    if reg_inst is None:
        out_chars = [r["top10_chars"] for r in cached_ocr]
        out_probs = [r["top10_probs"] for r in cached_ocr]
    elif char_ims:
        out_chars, out_probs = batch_char_recog_exe(reg_inst, "cuda", char_dict, char_ims, bs=bs)
    else:
        out_chars, out_probs = [], []
    ocr_s = round(time.perf_counter() - t_ocr, 2)

    ocr_records = []
    for c, chs, prs in zip(cells, out_chars, out_probs):
        chs = list(chs[:10])
        prs = [round(float(x), 4) for x in prs[:10]]
        c["top10_chars"] = chs
        c["top10_probs"] = prs
        top1 = chs[0] if chs else None
        p1 = float(prs[0]) if prs else 0.0
        obs_ch = top1 if (top1 and len(top1) == 1 and top1 not in ("□", " ", "\t") and p1 >= 0.05) else None
        c["is_candidate"] = (c["blue_frac"] >= dgl_min_blue) or (c["dino_score"] >= dino_thr) or (c["box_source"] == "dgl_cc")
        st_lbl = "intact" if (obs_ch and not c["is_candidate"]) else ("partial" if obs_ch else "erased")
        _add_observation(c, f"autohdr_reg_{c['cell_id']}", "column_read", {"char": obs_ch, "status": st_lbl, "conf": p1})
        ocr_records.append({"cell_id": c["cell_id"], "top10_chars": chs, "top10_probs": prs})
    (s3 / "autohdr_ocr.json").write_text(json.dumps(ocr_records, ensure_ascii=False), encoding="utf-8")

    # 3. Resident JointRetriever alignment
    t_aln = time.perf_counter()
    update_visual_consensus(cells)
    align_res = retrieve_and_align(cells, retriever, extrapolate_boundaries=True)
    best = align_res.get("best") if isinstance(align_res, dict) else None
    aln_summary = {"doc_id": None, "title": None, "juan_full": None, "score": 0.0}
    if best:
        anc_off = best.text_offset + (best.pairs[0][1] if best.pairs else 0)
        try:
            jc = infer_doc_juan_context(chunks_path, best.doc_id, anc_off)
        except Exception:
            jc = {}
        aln_summary = {
            "doc_id": best.doc_id,
            "title": jc.get("title"),
            "juan_full": jc.get("juan_full"),
            "score": round(float(best.score), 2),
        }
        doc_cs = sorted([d for d in retriever.docs if d.get("doc_id") == best.doc_id], key=lambda d: str(d.get("chunk_id") or ""))
        if doc_cs:
            best_cid = getattr(best, "chunk_id", None)
            c_idx = next((i for i, d in enumerate(doc_cs) if best_cid and d.get("chunk_id") == best_cid), None)
            if c_idx is None:
                pr = "".join(str((c.get("alignment") or {}).get("character") or "") for c in cells)
                c_idx = max(range(len(doc_cs)), key=lambda i: sum(1 for k in range(0, max(1, len(pr) - 3), 2) if pr[k:k+4] in (doc_cs[i].get("text") or "")))
            win = doc_cs[max(0, c_idx - 2):min(len(doc_cs), c_idx + 6)]
            merged = ""
            for wd in win:
                wt = str(wd.get("text") or "")
                if not merged:
                    merged = wt
                    continue
                ov = 0
                for ol in range(min(220, len(merged), len(wt)), 15, -1):
                    if merged.endswith(wt[:ol]):
                        ov = ol
                        break
                merged += wt[ov:]
            if merged:
                bridge_anchored_gaps_v9(cells, merged, doc_id=best.doc_id, max_gap=12)
                bridge_cross_col_tails_v9(cells, merged, doc_id=best.doc_id, max_gap=10)
    aln_s = round(time.perf_counter() - t_aln, 2)
    raw_n_aln = sum(1 for c in cells if (c.get("alignment") or {}).get("character"))
    raw_score = float(aln_summary.get("score") or 0.0)
    align_ok = (raw_n_aln >= min_align_cells) and (raw_score >= min_align_score)
    aln_summary["raw_n_aligned"] = raw_n_aln
    aln_summary["raw_score"] = raw_score
    aln_summary["align_ok"] = align_ok
    if not align_ok:
        # Reject spurious low-score cross-book hits (e.g. 文苑英华 / 全上古三代文)
        aln_summary["rejected_doc_title"] = aln_summary.get("title")
        aln_summary["doc_id"] = None
        aln_summary["title"] = None
        aln_summary["juan_full"] = None
        aln_summary["score"] = 0.0
        for c in cells:
            c["alignment"] = None
    aln_summary["n_aligned"] = sum(1 for c in cells if (c.get("alignment") or {}).get("character"))
    aln_summary["wall_s"] = aln_s
    (s3 / "alignment.json").write_text(json.dumps(aln_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    ledger = {
        "page_id": page_dir.name,
        "image_path": str(norm_path),
        "width": W,
        "height": H,
        "boxing": box_stats,
        "cells": cells,
        "slots": [],
    }

    # Build whole-page text before optional edge VLM
    by_col: dict[int, list[dict]] = {}
    for c in cells:
        by_col.setdefault(c["column"], []).append(c)
    full_lines = []
    for cid in sorted(by_col):
        by_col[cid].sort(key=lambda x: x["row"])
        chars = []
        for c in by_col[cid]:
            ac = (c.get("alignment") or {}).get("character")
            top1 = c["top10_chars"][0] if c["top10_chars"] else None
            p1 = float(c["top10_probs"][0]) if c["top10_probs"] else 0.0
            ch = to_trad(ac) if ac else (to_trad(top1) if (top1 and p1 >= 0.08) else "□")
            chars.append(ch or "□")
        full_lines.append(f"C{cid:02d}: {''.join(chars)}")
    full_text = "\n".join(full_lines)

    # 4. Optional 3090 qwen4 edge VLM
    vlm_s = 0.0
    if use_edge_vlm:
        t_vlm = time.perf_counter()
        vlm_res = _vlm_edge_refine(
            vlm_endpoint,
            vlm_model,
            vlm_api_key,
            raw_rgb,
            cells,
            full_text,
            str(aln_summary.get("title") or ""),
            str(aln_summary.get("juan_full") or ""),
            dgl_min_blue,
            align_ok=align_ok,
            workers=vlm_workers,
            cache_dir=s3 / "vlm_cache" if fphdr_labels else None,
        )
        vlm_s = round(time.perf_counter() - t_vlm, 2)
        vlm_res["wall_s"] = vlm_s
        (s3 / "vlm_edge.json").write_text(json.dumps(vlm_res, ensure_ascii=False, indent=2), encoding="utf-8")
        if fphdr_labels and vlm_res["called"]:
            failures = [k for k, v in vlm_res["cols"].items() if not v.get("parsed")]
            if failures:
                raise RuntimeError(f"missing VLM responses: {failures}")

    # 5. Assemble initial slots & full text
    slots = []
    for c in cells:
        ac = (c.get("alignment") or {}).get("character")
        top1 = c["top10_chars"][0] if c["top10_chars"] else None
        p1 = float(c["top10_probs"][0]) if c["top10_probs"] else 0.0
        ov = c.get("vlm_override") or {}
        if ov.get("action") == "drop_blank":
            c["disposition"] = "hold"
            c["evidence_type"] = "vlm_drop_blank"
            continue
        if ov.get("action") == "set_char":
            fc = ov["char"]
            src = "vlm_edge_fulltext"
        elif ac:
            fc = to_trad(ac)
            src = "autohdr+corpus"
        else:
            fc = to_trad(top1) if top1 else None
            src = "autohdr_ocr_edge"
        c["recovered_character"] = fc
        if c["is_candidate"] and fc and len(fc) == 1:
            if not ac and not ov.get("action") and c["blue_frac"] < 0.15 and p1 < 0.10:
                c["disposition"] = "hold"
                c["evidence_type"] = "drop_blank_fp"
                continue
            c["disposition"] = "submit"
            c["evidence_type"] = src
            slots.append({
                "cell_id": c["cell_id"],
                "bbox": list(c["bbox_px"]),
                "cell_bbox": list(c["bbox_px"]),
                "glyph_bbox": list(c["bbox_px"]),
                "damage_type": "erased" if p1 < 0.08 else "partial",
                "observed_character": top1 if p1 >= 0.05 else None,
                "recovered_character": fc,
                "disposition": "submit",
                "evidence_type": src,
                "confidence": round(p1, 3),
                "dino_score": c["dino_score"],
                "blue_frac": c["blue_frac"],
                "box_source": c["box_source"],
            })
        else:
            c["disposition"] = "hold"
            c["evidence_type"] = "hold_intact" if not c["is_candidate"] else "hold_empty"

    ledger["slots"] = slots
    ledger["stage3_version"] = "hirbench_pass1_autohdr_dgl_corpus" + ("_vlm_edge" if use_edge_vlm else "_zero_vlm")
    (s3 / "full_text.txt").write_text(full_text, encoding="utf-8")
    (s3 / "ledger_final.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    # 6. Build exact Qwen-Image handoff bundle (reusable for ANY generation model!)
    plan_repair_boxes(ledger, dgl_mask_l, (W, H), smart=True, min_blue=dgl_min_blue)
    apply_image_policy(ledger, raw_gray)
    (qi / "planned_ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    conditions = []
    crops_info = []
    manifest_slots = []
    for s in ledger.get("slots", []):
        if s.get("disposition") != "submit":
            continue
        ch = (s.get("recovered_character") or "").strip()
        if len(ch) != 1:
            continue
        tbox = [int(round(v)) for v in (s.get("glyph_bbox") or s["bbox"])]
        ebox = [int(round(v)) for v in s["edit_bbox"]]
        left, top, right, bottom = ebox
        x0, y0, x1, y1 = tbox
        if not (0 <= left <= x0 < x1 <= right <= W and 0 <= top <= y0 < y1 <= bottom <= H):
            continue
        cx, cy = round((x0 + x1) / 2), round((y0 + y1) / 2)
        min_side = 2 * max(cx - left, right - cx, cy - top, bottom - cy)
        im_rgba, info, cbox = crop_with_pad(
            raw_gray, tbox, scale=fov_scale, size=crop_size, min_side=min_side, crop_side=s.get("crop_side")
        )
        gx1, gy1, gx2, gy2, side = info
        meta = estimate_damage_meta(s["damage_bin"], s["white_fraction"], ch, cbox, crop_size)
        prompt = build_stele_prompt(meta)

        cid = s["cell_id"]
        crop_rel = f"crops/{cid}.png"
        mask_rel = f"masks/{cid}.png"
        im_rgba.convert("L").save(qi / crop_rel)

        # Save 512x512 target bbox (255) & edit bbox (128) mask for alternative generators
        mk = np.zeros((crop_size, crop_size), dtype=np.uint8)
        sx = crop_size / float(side)
        ex0, ey0, ex1, ey1 = [int(np.clip(round((v - off) * sx), 0, crop_size)) for v, off in ((left, gx1), (top, gy1), (right, gx1), (bottom, gy1))]
        tx0, ty0, tx1, ty1 = [int(np.clip(round((v - off) * sx), 0, crop_size)) for v, off in ((x0, gx1), (y0, gy1), (x1, gx1), (y1, gy1))]
        mk[ey0:ey1, ex0:ex1] = 128
        mk[ty0:ty1, tx0:tx1] = 255
        Image.fromarray(mk, mode="L").save(qi / mask_rel)

        cond_entry = {
            "cell_id": cid,
            "char": ch,
            "glyph_bbox": tbox,
            "edit_bbox": ebox,
            "source": s.get("evidence_type", "image"),
            "damage_bin": meta["damage_bin"],
            "white_fraction": round(float(s["white_fraction"]), 4),
            "crop_side": int(side),
            "loss_ratio": meta["severity"]["effective_stroke_loss_ratio"],
            "prompt": prompt,
            "crop_rel": crop_rel,
            "mask_rel": mask_rel,
        }
        conditions.append(cond_entry)
        crops_info.append({"cell_id": cid, "gx1": gx1, "gy1": gy1, "gx2": gx2, "gy2": gy2, "side": int(side), "cbox_512": [round(v, 2) for v in cbox]})
        manifest_slots.append({"cell_id": cid, "char": ch, "crop": crop_rel, "mask": mask_rel, "damage_bin": meta["damage_bin"]})

    (qi / "conditions.json").write_text(json.dumps(conditions, ensure_ascii=False, indent=2), encoding="utf-8")
    (qi / "crops_info.json").write_text(json.dumps(crops_info, ensure_ascii=False, indent=2), encoding="utf-8")
    (qi / "meta.json").write_text(json.dumps({
        "page_id": page_dir.name,
        "image_path": str(norm_path),
        "width": W,
        "height": H,
        "size": crop_size,
        "fov_scale": fov_scale,
        "n_slots": len(conditions),
        "slots": manifest_slots,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # 7. Quantitative Stage 3 eval against HIRBench GT boxes
    if fphdr_labels:
        gt_boxes = fphdr_gt(fphdr_labels / f"{page_dir.name}.json", W, H)
    else:
        gt_boxes = json.loads((s1 / "gt_boxes.json").read_text(encoding="utf-8"))["gt_boxes"]
    ev = _eval_vs_gt(ledger.get("slots", []), gt_boxes)
    (s3 / "eval_stage3.json").write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")

    row = {
        "page_id": page_dir.name,
        "n_cells": len(cells),
        "n_dgl_cc": box_stats["n_dgl_cc"],
        "align_ok": align_ok,
        "n_aligned": aln_summary["n_aligned"],
        "raw_n_aligned": raw_n_aln,
        "align_score": aln_summary["score"],
        "raw_align_score": raw_score,
        "doc_title": aln_summary["title"],
        "n_submit": len(conditions),
        "ocr_s": ocr_s,
        "align_s": aln_s,
        "vlm_s": vlm_s,
        "vlm_cols": len(vlm_res.get("vlm_cols", [])) if use_edge_vlm else 0,
        "page_wall_s": round(time.perf_counter() - t_page, 2),
        "eval_f1": ev["f1"],
        "eval_precision": ev["precision"],
        "eval_recall": ev["recall"],
        "eval_pred_acc": ev["pred_acc_matched"],
    }
    marker = page_dir / "stage3_done.json"
    if reg_inst is None:
        row["ocr_cached"] = True
    marker.with_suffix(".tmp").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    marker.with_suffix(".tmp").replace(marker)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("/root/bagel_exp/hirbench_pass1_runs/dgl_real_100"))
    ap.add_argument("--chunks", default="/root/eval_work/results/qwen38_27b/_merged_chunks.jsonl")
    ap.add_argument("--reg-bs", type=int, default=64)
    ap.add_argument("--dgl-min-blue", type=float, default=SMART_MIN_BLUE)
    ap.add_argument("--crop-size", type=int, default=512)
    ap.add_argument("--fov-scale", type=float, default=3.2)
    ap.add_argument("--use-edge-vlm", action="store_true")
    ap.add_argument("--vlm-endpoint", default="http://127.0.0.1:18000/v1")
    ap.add_argument("--vlm-model", default="qwen4-35b-a3b")
    ap.add_argument("--vlm-workers", type=int, default=4)
    ap.add_argument("--fphdr-labels", type=Path, help="Read original FPHDR labels only after prediction")
    ap.add_argument("--qwen4-key-file", default="/root/Test/demo/restore_demo/.qwen4.key")
    ap.add_argument("--watch", action="store_true", help="Keep watching until target-total pages have stage3_done.json")
    ap.add_argument("--target-total", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out_root = args.out_root
    pages_root = out_root / "pages"
    summary_p = out_root / "stage3_summary.jsonl"
    progress_p = out_root / "stage3_progress.json"

    vlm_key = ""
    if args.use_edge_vlm and args.qwen4_key_file and Path(args.qwen4_key_file).is_file():
        vlm_key = Path(args.qwen4_key_file).read_text(encoding="utf-8").strip()

    print(f"[stage3] Loading JointRetriever from {args.chunks}...", flush=True)
    t0 = time.perf_counter()
    retriever = JointRetriever(Path(args.chunks))
    print(f"[stage3] JointRetriever ready in {time.perf_counter()-t0:.1f}s ({len(retriever.docs)} docs)", flush=True)

    print(f"[stage3] Starting resident AutoHDR reg_model (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','?')})...", flush=True)
    char_dict = (AUTOHDR_ROOT / "ckpt/dic_31524.txt").read_text(encoding="utf-8").splitlines()
    reg_inst = reg_model(str(AUTOHDR_ROOT / "dist/reg_model"))
    reg_inst.start()
    # Drain reg_model stderr continuously so its 64 KB pipe buffer can NEVER deadlock stdin/stdout
    def _drain_stderr(pipe):
        try:
            while pipe and pipe.read(65536):
                pass
        except Exception:
            pass
    if getattr(reg_inst, "process", None) is not None and reg_inst.process.stderr is not None:
        threading.Thread(target=_drain_stderr, args=(reg_inst.process.stderr,), daemon=True).start()

    n_run = 0
    f1s, paccs, walls = [], [], []
    errors = []
    t_all = time.perf_counter()
    try:
        attempts = {}
        while True:
            if (out_root / "pause_text").exists():
                print("[stage3] paused between pages", flush=True)
                time.sleep(15)
                continue
            ready = sorted(
                (p.parent for p in pages_root.glob("*/stage12_done.json")
                if not (p.parent / "stage3_done.json").exists()
                and attempts.get(p.parent.name, 0) < 3),
                key=lambda p: (not (p / "stage3_ocr_align/vlm_edge.json").exists(), p.name),
            )
            done_total = len(list(pages_root.glob("*/stage3_done.json")))
            if not ready:
                if args.limit > 0 and n_run >= args.limit:
                    break
                if done_total + sum(n >= 3 for n in attempts.values()) >= args.target_total and done_total < args.target_total:
                    raise RuntimeError("Stage 3 has failed pages, see stage3_errors.jsonl")
                if (not args.watch) or done_total >= args.target_total:
                    print(f"[stage3] Finished: done_total={done_total}/{args.target_total}, run={n_run}", flush=True)
                    break
                time.sleep(8.0)
                continue

            for pdir in ready:
                if (out_root / "pause_text").exists():
                    break
                if args.limit > 0 and n_run >= args.limit:
                    break
                try:
                    row = process_one_page(
                        pdir, reg_inst, char_dict, retriever, Path(args.chunks),
                        bs=args.reg_bs, dgl_min_blue=args.dgl_min_blue,
                        crop_size=args.crop_size, fov_scale=args.fov_scale,
                        use_edge_vlm=args.use_edge_vlm, vlm_endpoint=args.vlm_endpoint,
                        vlm_model=args.vlm_model, vlm_api_key=vlm_key,
                        vlm_workers=args.vlm_workers,
                        fphdr_labels=args.fphdr_labels,
                    )
                    with summary_p.open("a", encoding="utf-8") as sf:
                        sf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_run += 1
                    done_total = len(list(pages_root.glob("*/stage3_done.json")))
                    if row["eval_f1"] is not None:
                        f1s.append(row["eval_f1"])
                    if row["eval_pred_acc"] is not None:
                        paccs.append(row["eval_pred_acc"])
                    walls.append(row["page_wall_s"])
                    prog = {
                        "done_total": done_total,
                        "target_total": args.target_total,
                        "done_this_run": n_run,
                        "errors": len(errors),
                        "mean_wall_s": round(float(np.mean(walls)), 2),
                        "mean_f1": round(float(np.mean(f1s)), 4) if f1s else None,
                        "mean_pred_acc": round(float(np.mean(paccs)), 4) if paccs else None,
                        "last_page": row["page_id"],
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    progress_p.write_text(json.dumps(prog, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(
                        f"[S3 {done_total}/{args.target_total}] {row['page_id']} cells={row['n_cells']}(+{row['n_dgl_cc']}dgl) "
                        f"aln={row['n_aligned']} sub={row['n_submit']} ocr={row['ocr_s']}s vlm={row['vlm_s']}s "
                        f"tot={row['page_wall_s']}s F1={row['eval_f1']} PredAcc={row['eval_pred_acc']}",
                        flush=True,
                    )
                except Exception as e:
                    attempts[pdir.name] = attempts.get(pdir.name, 0) + 1
                    err = {"page_id": pdir.name, "error": repr(e), "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
                    errors.append(err)
                    print(f"[S3 ERR] {pdir.name}: {e!r}", flush=True)
                    with (out_root / "stage3_errors.jsonl").open("a", encoding="utf-8") as ef:
                        ef.write(json.dumps(err, ensure_ascii=False) + "\n")
            if args.limit > 0 and n_run >= args.limit:
                break
    finally:
        print("[stage3] Cleaning up resident reg_model...", flush=True)
        try:
            reg_inst.cleanup()
        except Exception:
            pass
    print(f"ALL_STAGE3_DONE: run={n_run} errors={len(errors)} elapsed={(time.perf_counter()-t_all)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
