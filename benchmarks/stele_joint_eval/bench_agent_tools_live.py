"""Independent live benchmark & tuning suite for Agent Local Zoom + Self-Adjust Box Tools.

Runs purely as a client calling BOTH VLM endpoints (3090 Qwen4-35B-A3B & 4094 GPU2 Qwen3.8-27B)
without EVER restarting the Demo or UniHIR GPU3 service!

Tests:
  1. Unbiased A/B/C/D/E Column Self-Adjust Tool:
       - 6 corrupted columns (±20px shift on FS159 C27/C28, FS138 C28/C02)
       - 2 clean controls (0px shift — tests zero false-positive shifts)
  2. Local 3x Zoom Tool (zoom_region_view):
       - 6 real/weathered edge glyphs (incl. FS159 C29 施/陳/別/駕 & FS138 C29 天/慶)
       - 2 chalk/blank controls (must return has_char=False!)
  3. Per-Glyph Discrete Box Self-Audit (render_edge_audit_sheet + apply_discrete_shift_audit):
       - Injected vertical shift (+14px), horizontal shift (-12px), wrong char (陳->陸),
         and fake box on chalk — checks recovery/detection vs clean false alarms!
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.agent_grid_tools import (
    apply_column_shift,
    render_column_shift_choices,
    score_column_centering,
    select_best_column_shift_cv,
    zoom_region_view,
)
from benchmarks.stele_joint_eval.edge_agent_v8 import (
    apply_discrete_shift_audit,
    audit_placed_edge_boxes_cv,
    locate_grid_v8,
    render_edge_audit_sheet,
)
from demo.restore_demo.server import _safe_chat_json


def _run_column_adjust_suite(
    ep: str,
    model: str,
    api_key: str,
    g159,
    im159,
    g138,
    im138,
    *,
    crop_best_rows: int = 4,
    zoom: float = 1.6,
    hybrid_cv_fallback: bool = True,
) -> dict[str, Any]:
    cases = [
        ("FS159_C27_+20", im159, g159, 27, 20),
        ("FS159_C27_-20", im159, g159, 27, -20),
        ("FS159_C28_+20", im159, g159, 28, 20),
        ("FS159_C28_-20", im159, g159, 28, -20),
        ("FS138_C28_+20", im138, g138, 28, 20),
        ("FS138_C02_-20", im138, g138, 2, -20),
        ("FS159_C27_clean", im159, g159, 27, 0),
        ("FS138_C28_clean", im138, g138, 28, 0),
    ]
    rows = []
    vlm_recovered = hybrid_recovered = corrupted_total = vlm_clean = hybrid_clean = clean_total = 0
    for nm, im, gr, cid, corrupt_dx in cases:
        gray = np.asarray(im.convert("L"), dtype=np.float32)
        c_list = copy.deepcopy([c for c in gr["cells"] if int(c["column"]) == cid])
        if corrupt_dx != 0:
            apply_column_shift(c_list, corrupt_dx, im.width, reason="corrupt")
        before = score_column_centering(gray, c_list)["centering_ratio"]
        step = max(8, int(round(float(gr["meta"]["pitch_x"]) * 0.18)))
        offsets = (-2 * step, -step, 0, step, 2 * step)
        labels = {"A": offsets[0], "B": offsets[1], "C": offsets[2], "D": offsets[3], "E": offsets[4]}
        cv_probe = select_best_column_shift_cv(gray, c_list, offsets, im.width)
        choice_img = render_column_shift_choices(
            im, c_list, offsets=offsets, crop_best_rows=crop_best_rows, zoom=zoom,
        )
        t0 = time.perf_counter()
        res = _safe_chat_json(
            ep, model,
            f"图中是同一列 C{cid:02d} 墨迹最密区域的 5 个盲选候选黄框（A、B、C、D、E，彼此水平平移，顶底有黄框中线刻度）。\n"
            "请只凭视觉判断：哪一个字母的黄框**最对称居中包住该列白色汉字笔画、且左右两边最不切字/不蹭邻列**？\n"
            '只输出单个JSON：{"choice":"A|B|C|D|E","reason":"简短理由"}',
            choice_img, max_tokens=180, api_key=api_key,
        )
        dt = round(time.perf_counter() - t0, 2)
        pick = str(res.get("choice") or "C").strip().upper()
        dx = labels.get(pick, 0)
        trial = copy.deepcopy(c_list)
        apply_column_shift(trial, dx, im.width, reason="vlm")
        after = score_column_centering(gray, trial)["centering_ratio"]
        accepted = (dx != 0 and after > before)
        # Hybrid CV guard: reject VLM move that walks into a weak local bump when CV peak is far stronger
        # in the opposite/other direction; propose CV peak only when it clearly beats `before` (+10%).
        hyb_dx = dx if accepted else 0
        if hybrid_cv_fallback:
            cv_dx = cv_probe["best_dx"]
            cv_best = cv_probe["best_ratio"]
            if (hyb_dx == 0 or after < cv_best * 0.86) and cv_dx != 0 and cv_best >= before * 1.12:
                hyb_dx = cv_dx
        hyb_accepted = hyb_dx != 0
        hyb_after = next((s["centering_ratio"] for s in cv_probe["scores"] if s["dx"] == hyb_dx), before)
        if corrupt_dx != 0:
            corrupted_total += 1
            if accepted and (dx * corrupt_dx < 0):
                vlm_recovered += 1
            if hyb_accepted and (hyb_dx * corrupt_dx < 0):
                hybrid_recovered += 1
        else:
            clean_total += 1
            if not accepted:
                vlm_clean += 1
            if not hyb_accepted:
                hybrid_clean += 1
        rows.append({
            "case": nm, "corrupt_dx": corrupt_dx, "pick": pick, "dx": dx,
            "before": before, "after": after, "accepted": accepted,
            "cv_best_dx": cv_probe["best_dx"], "cv_best_ratio": cv_probe["best_ratio"],
            "hyb_dx": hyb_dx, "hyb_after": hyb_after, "hyb_accepted": hyb_accepted,
            "s": dt,
        })
    return {
        "corrupted_recovered": f"{vlm_recovered}/{corrupted_total}",
        "clean_preserved": f"{vlm_clean}/{clean_total}",
        "hybrid_recovered": f"{hybrid_recovered}/{corrupted_total}",
        "hybrid_clean_preserved": f"{hybrid_clean}/{clean_total}",
        "crop_best_rows": crop_best_rows,
        "zoom": zoom,
        "cases": rows,
    }


def _run_zoom_suite(ep: str, model: str, api_key: str, g159, im159, g138, im138) -> dict[str, Any]:
    targets = [
        ("FS159_C29_施", im159, g159, [73, 376, 132, 430], "施", True),
        ("FS159_C29_陳", im159, g159, [72, 476, 129, 526], "陳", True),
        ("FS159_C29_別", im159, g159, [72, 578, 129, 636], "別", True),
        ("FS159_C29_駕", im159, g159, [72, 636, 129, 701], "駕", True),
        ("FS138_C29_天", im138, g138, [35, 578, 87, 630], "天", True),
        ("FS138_C29_慶", im138, g138, [31, 626, 83, 678], "慶", True),
        ("FS159_C29_chalk", im159, g159, [75, 765, 125, 815], "", False),
        ("FS159_C01_blank", im159, g159, [1740, 490, 1790, 540], "", False),
    ]
    rows = []
    pos_hit = pos_tot = neg_rej_raw = neg_rej_guarded = neg_tot = 0
    for nm, im, gr, bb, gt_ch, expect_char in targets:
        gray = np.asarray(im.convert("L"), dtype=np.float32)
        z_img, _ = zoom_region_view(
            im, bb, zoom=3.0, pad_ratio=0.72, show_box=True, autocontrast_cutoff=0.2, label=nm,
        )
        t0 = time.perf_counter()
        res = _safe_chat_json(
            ep, model,
            "这是古籍碑刻单字位置的 3× 局部放大图（左未遮挡原图，右温和增强图带绿框）。\n"
            "只依据**左侧未遮挡原图**绿框对应位置的**真实雕刻笔画**独立判断（不提供经文）：\n"
            "1. 框内是否确有结构清晰的汉字（空白石面、风化斑点或无结构白斑噪点必须填 `has_char: false`）？\n"
            "2. 若有字，识别最可能的繁体单字 `ch`，并诚实给出置信度 `conf`（0..1）。\n"
            '只输出单个JSON：{"has_char":false,"ch":"","conf":0.0}',
            z_img, max_tokens=180, api_key=api_key,
        )
        dt = round(time.perf_counter() - t0, 2)
        has_c = bool(res.get("has_char"))
        pred = str(res.get("ch") or "").strip()
        conf = float(res.get("conf", 0.0) or 0.0)
        # CV chalk/blank guard matching server._agent_zoom_check_colophon_tail()
        kept_cv, drop_cv = audit_placed_edge_boxes_cv(
            [{"ch": pred or "字", "bbox_px": bb}], gray, gr["materials"], gr["stats"], "colophon",
        )
        guarded_has_c = bool(has_c and pred and conf >= 0.55 and len(kept_cv) == 1)
        if expect_char:
            pos_tot += 1
            if guarded_has_c:
                pos_hit += 1
        else:
            neg_tot += 1
            if not has_c:
                neg_rej_raw += 1
            if not guarded_has_c:
                neg_rej_guarded += 1
        rows.append({
            "case": nm, "expect": gt_ch or "(blank)", "has_char": has_c, "pred": pred,
            "conf": round(conf, 2), "cv_dropped": (len(drop_cv) > 0),
            "guarded_has_char": guarded_has_c,
            "exact": (pred == gt_ch) if expect_char else (not guarded_has_c),
            "s": dt,
        })
    return {
        "real_detected": f"{pos_hit}/{pos_tot}",
        "real_exact": f"{sum(1 for r in rows if r['expect'] != '(blank)' and r['exact'])}/{pos_tot}",
        "blank_chalk_rejected_raw": f"{neg_rej_raw}/{neg_tot}",
        "blank_chalk_rejected": f"{neg_rej_guarded}/{neg_tot}",
        "cases": rows,
    }


def _run_glyph_audit_suite(ep: str, model: str, api_key: str, g159, im159) -> dict[str, Any]:
    gray = np.asarray(im159.convert("L"), dtype=np.float32)
    # 5 controlled audit slots on FS159 C29:
    #   #1 '施' clean
    #   #2 '主' shifted +14px down (should detect shifted & dy_q < 0 AND accept +43% ink shift!)
    #   #3 '陳' wrong_char labeled '陸' (should detect wrong_char!)
    #   #4 '國' shifted -12px left (should detect shifted & dx_q > 0!)
    #   #5 '天' fake box on chalk (should detect noise_or_blank!)
    placed = [
        {"ch": "施", "bbox_px": [73, 376, 128, 430], "cv_stroke_frac": 0.30},
        {"ch": "主", "bbox_px": [77, 443, 130, 490], "cv_stroke_frac": 0.25},  # +14px down
        {"ch": "陸", "bbox_px": [72, 476, 129, 526], "cv_stroke_frac": 0.32},  # wrong char ('陳')
        {"ch": "國", "bbox_px": [60, 525, 115, 577], "cv_stroke_frac": 0.28},  # -12px left
        {"ch": "天", "bbox_px": [75, 765, 125, 815], "cv_stroke_frac": 0.04},  # fake chalk
    ]
    sheet = render_edge_audit_sheet(im159, placed, zoom=2.4)
    t0 = time.perf_counter()
    res = _safe_chat_json(
        ep, model,
        "逐行检查边缘字符定位框（从左到右：编号 | 未遮挡原图 | 带中点刻度的绿框位置 | 当前字）。\n"
        "只根据**原图真实雕刻笔画**独立判断（不提供经文）：\n"
        "- `status`: `ok`（框准且字对）| `shifted`（框偏了）| `wrong_char`（字识错了）| `noise_or_blank`（只有空白/白斑无字）\n"
        "- `dy_q`: `-2`大幅上移, `-1`微上移, `0`不移, `1`微下移, `2`大幅下移\n"
        "- `dx_q`: `-2`大幅左移, `-1`微左移, `0`不移, `1`微右移, `2`大幅右移\n"
        "- 若 `wrong_char`，填写 `alt_char`（单个繁体字）。\n"
        '只输出单个JSON：{"items":[{"id":1,"status":"ok|shifted|wrong_char|noise_or_blank","dx_q":0,"dy_q":0,"alt_char":""}]}',
        sheet, max_tokens=900, api_key=api_key,
    )
    dt_batch = round(time.perf_counter() - t0, 2)
    items = res.get("items") or []
    _upd, actions = apply_discrete_shift_audit(placed, items, gray, g159["materials"], g159["stats"], role="colophon")

    # Round-2 experiment: per-glyph zoomed SPLIT audit (blind char read separate from centering check!)
    t1 = time.perf_counter()
    split_items = []
    for idx, p in enumerate(placed, start=1):
        z_img, _ = zoom_region_view(
            im159, p["bbox_px"], zoom=2.8, pad_ratio=0.65, show_box=True, autocontrast_cutoff=0.2, label=f"#{idx}",
        )
        r_pos = _safe_chat_json(
            ep, model,
            f"这是编号 #{idx} 的单字框 2.8× 放大图（左未遮挡原图，右绿框）。不提供预期字。\n"
            "只判断两件事：\n"
            "1. 绿框内是否是空白/白斑石损无字（`blank`: true/false）？\n"
            "2. 绿框相对于真实雕刻字中心是否偏了？给离散调整档位 `dx_q`/`dy_q` ∈ {-2,-1,0,1,2}。\n"
            "3. **盲识**绿框内最像的繁体单字 `blind_ch`（若无字填 `\"\"`）。\n"
            '只输出单个JSON：{"blank":false,"dx_q":0,"dy_q":0,"blind_ch":""}',
            z_img, max_tokens=160, api_key=api_key,
        )
        is_blank = bool(r_pos.get("blank"))
        dx_q = int(r_pos.get("dx_q", 0) or 0)
        dy_q = int(r_pos.get("dy_q", 0) or 0)
        blind_ch = str(r_pos.get("blind_ch") or "").strip()
        if is_blank:
            st = "noise_or_blank"
        elif dx_q != 0 or dy_q != 0:
            st = "shifted"
        elif blind_ch and len(blind_ch) == 1 and blind_ch != p["ch"]:
            st = "wrong_char"
        else:
            st = "ok"
        split_items.append({
            "id": idx, "status": st, "dx_q": dx_q, "dy_q": dy_q,
            "alt_char": blind_ch if blind_ch != p["ch"] else "",
            "cur_ch": p["ch"], "blind_ch": blind_ch,
        })
    dt_split = round(time.perf_counter() - t1, 2)
    _upd_s, actions_s = apply_discrete_shift_audit(placed, split_items, gray, g159["materials"], g159["stats"], role="colophon")

    return {
        "batch": {"s": dt_batch, "raw_items": items, "actions": actions},
        "split_blind": {"s": dt_split, "raw_items": split_items, "actions": actions_s},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-file", default="/root/Test/demo/restore_demo/.qwen4.key")
    ap.add_argument("--backends", default="qwen4,qwen27")
    ap.add_argument("--out", default="/root/Test/results/agent_tools_live_bench_r2.json")
    args = ap.parse_args()

    q4_key = Path(args.key_file).read_text(encoding="utf-8").strip() if Path(args.key_file).exists() else ""
    im159 = Image.open("/root/Test/UniHIR/examples/FS_12_159_2.jpg").convert("RGB")
    im138 = Image.open("/root/Test/UniHIR/examples/FS_12_138_2.jpg").convert("RGB")
    g159 = locate_grid_v8("/root/Test/UniHIR/examples/FS_12_159_2.jpg", elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
    g138 = locate_grid_v8("/root/Test/UniHIR/examples/FS_12_138_2.jpg", elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)

    registry = {
        "qwen4": ("http://127.0.0.1:18000/v1", "qwen4-35b-a3b", q4_key),
        "qwen27": ("http://127.0.0.1:8004/v1", "/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf", ""),
    }
    results: dict[str, Any] = {}
    for bk in [x.strip() for x in args.backends.split(",") if x.strip() in registry]:
        ep, md, ak = registry[bk]
        print(f"\n=== BENCHMARKING {bk} ({ep}) ===", flush=True)
        col_r = _run_column_adjust_suite(ep, md, ak, g159, im159, g138, im138, crop_best_rows=4, zoom=1.6)
        print(f"  [COL ADJUST] vlm={col_r['corrupted_recovered']} clean={col_r['clean_preserved']} | hybrid={col_r['hybrid_recovered']} h_clean={col_r['hybrid_clean_preserved']}", flush=True)
        zm_r = _run_zoom_suite(ep, md, ak, g159, im159, g138, im138)
        print(f"  [ZOOM 3x]    detected={zm_r['real_detected']} exact={zm_r['real_exact']} blank_rej={zm_r['blank_chalk_rejected']} (raw={zm_r['blank_chalk_rejected_raw']})", flush=True)
        au_r = _run_glyph_audit_suite(ep, md, ak, g159, im159)
        print(f"  [AUD BATCH]  ({au_r['batch']['s']}s) actions={au_r['batch']['actions']}", flush=True)
        print(f"  [AUD SPLIT]  ({au_r['split_blind']['s']}s) actions={au_r['split_blind']['actions']}", flush=True)
        results[bk] = {"column_adjust": col_r, "zoom_3x": zm_r, "glyph_audit": au_r}

    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
