"""Diagnostic trace script: inspect FULL VLM reasoning traces on rendered tool images.

Checks:
  1. Why qwen27 picked 'C' on 6/6 corrupted cases in Round-2 col_adjust:
     Compare full vs 4-row zoomed WITH shuffled A..E order + obs-before-choice JSON trace!
  2. Visual-choice single-glyph box adjustment (5 neutral yellow boxes A..E shuffled)
     on FS159 C29 #2 '主' (+14px vertical drift) and #4 '國' (-12px horizontal drift)!
  3. Zoom 3x stroke-vs-speckle prompt on FS159 C29 '駕' vs 'chalk' vs 'blank'!
"""

from __future__ import annotations

import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.agent_grid_tools import (
    apply_column_shift,
    score_column_centering,
    zoom_region_view,
)
from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8
from demo.restore_demo.server import _safe_chat_json


def _load_font(size: int = 24):
    for fp in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"):
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            continue
    return ImageFont.load_default()


def render_shuffled_col_choices(
    img: Image.Image,
    col_cells: list[dict],
    offsets: list[int],
    *,
    crop_best_rows: int = 4,
    zoom: float = 1.6,
    show_ticks: bool = False,
) -> Image.Image:
    col_cells = sorted(col_cells, key=lambda c: int(c["row"]))
    w, h = img.size
    bx0 = min(int(c["bbox_px"][0]) for c in col_cells)
    bx1 = max(int(c["bbox_px"][2]) for c in col_cells)
    if crop_best_rows > 0 and len(col_cells) > crop_best_rows:
        gray = np.asarray(img.convert("L"), dtype=np.float32)
        pad_e = max(24, max(abs(o) for o in offsets))
        ex0, ex1 = max(0, bx0 - pad_e), min(w, bx1 + pad_e)
        row_scores = []
        for c in col_cells:
            ry0, ry1 = max(0, int(c["bbox_px"][1])), min(h, int(c["bbox_px"][3]))
            p = gray[ry0:max(ry0 + 1, ry1), ex0:max(ex0 + 1, ex1)]
            row_scores.append(float(np.abs(np.diff(p, axis=1, prepend=p[:, :1])).mean()))
        best_i = max(range(len(col_cells) - crop_best_rows + 1), key=lambda i: sum(row_scores[i:i + crop_best_rows]))
        sel = col_cells[best_i:best_i + crop_best_rows]
        by0 = max(0, min(int(c["bbox_px"][1]) for c in sel))
        by1 = min(h, max(int(c["bbox_px"][3]) for c in sel))
        eff_zoom = zoom
    else:
        by0 = max(0, min(int(c["bbox_px"][1]) for c in col_cells))
        by1 = min(h, max(int(c["bbox_px"][3]) for c in col_cells))
        eff_zoom = 1.0

    pad = max(32, max(abs(o) for o in offsets) + 12)
    cx0, cx1 = max(0, bx0 - pad), min(w, bx1 + pad)
    dw = max(48, int(round((cx1 - cx0) * eff_zoom)))
    dh = max(48, int(round((by1 - by0) * eff_zoom)))
    gap, header = 12, 44
    canvas = Image.new("RGB", (len(offsets) * dw + (len(offsets) - 1) * gap, dh + header), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(24)
    labels = ["A", "B", "C", "D", "E"]
    col = (255, 210, 60)
    for idx, (dx, lbl) in enumerate(zip(offsets, labels)):
        ox = idx * (dw + gap)
        strip = img.crop((cx0, by0, cx1, by1)).convert("RGB")
        if eff_zoom != 1.0:
            strip = strip.resize((dw, dh), Image.Resampling.LANCZOS)
        sd = ImageDraw.Draw(strip)
        sx0 = max(0, int(round((bx0 + dx - cx0) * eff_zoom)))
        sx1 = min(dw - 1, int(round((bx1 + dx - cx0) * eff_zoom)))
        sd.rectangle([sx0, 2, sx1, dh - 3], outline=col, width=3)
        if show_ticks:
            mx = (sx0 + sx1) // 2
            sd.line([(mx, 2), (mx, 14)], fill=col, width=2)
            sd.line([(mx, dh - 15), (mx, dh - 3)], fill=col, width=2)
        canvas.paste(strip, (ox, header))
        draw.text((ox + dw // 2 - 10, 8), lbl, fill=col, font=font)
    return canvas


def render_glyph_1d_choices(
    img: Image.Image,
    bbox_px: list[int],
    offsets_xy: list[tuple[int, int]],
    *,
    zoom: float = 2.6,
) -> Image.Image:
    w, h = img.size
    x0, y0, x1, y1 = bbox_px
    max_ox = max(abs(ox) for ox, _ in offsets_xy)
    max_oy = max(abs(oy) for _, oy in offsets_xy)
    pad_x = max(24, max_ox + 16)
    pad_y = max(24, max_oy + 16)
    cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    cx1, cy1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
    dw = int(round((cx1 - cx0) * zoom))
    dh = int(round((cy1 - cy0) * zoom))
    gap, header = 10, 40
    canvas = Image.new("RGB", (len(offsets_xy) * dw + (len(offsets_xy) - 1) * gap, dh + header), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(22)
    labels = ["A", "B", "C", "D", "E"][:len(offsets_xy)]
    col = (255, 210, 60)
    for i, ((ox_d, oy_d), lbl) in enumerate(zip(offsets_xy, labels)):
        px = i * (dw + gap)
        crop = img.crop((cx0, cy0, cx1, cy1)).convert("RGB").resize((dw, dh), Image.Resampling.LANCZOS)
        cd = ImageDraw.Draw(crop)
        bx0 = int(round((x0 + ox_d - cx0) * zoom))
        by0 = int(round((y0 + oy_d - cy0) * zoom))
        bx1 = int(round((x1 + ox_d - cx0) * zoom))
        by1 = int(round((y1 + oy_d - cy0) * zoom))
        cd.rectangle([bx0, by0, bx1, by1], outline=col, width=3)
        canvas.paste(crop, (px, header))
        draw.text((px + dw // 2 - 10, 8), lbl, fill=col, font=font)
    return canvas


def main() -> None:
    q4_key = Path("/root/Test/demo/restore_demo/.qwen4.key").read_text(encoding="utf-8").strip()
    im159 = Image.open("/root/Test/UniHIR/examples/FS_12_159_2.jpg").convert("RGB")
    im138 = Image.open("/root/Test/UniHIR/examples/FS_12_138_2.jpg").convert("RGB")
    g159 = locate_grid_v8("/root/Test/UniHIR/examples/FS_12_159_2.jpg", elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
    g138 = locate_grid_v8("/root/Test/UniHIR/examples/FS_12_138_2.jpg", elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)

    registry = {
        "qwen4": ("http://127.0.0.1:18000/v1", "qwen4-35b-a3b", q4_key),
        "qwen27": ("http://127.0.0.1:8004/v1", "/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf", ""),
    }

    out = {"col_shuffled": {}, "glyph_choice": {}, "zoom_continuity": {}}

    # 1. Test shuffled A..E column choices (4row vs full) with obs-before-choice trace!
    col_cases = [
        ("FS159_C27_+20", im159, g159, 27, 20),
        ("FS159_C27_-20", im159, g159, 27, -20),
        ("FS159_C28_+20", im159, g159, 28, 20),
        ("FS159_C28_-20", im159, g159, 28, -20),
        ("FS138_C28_+20", im138, g138, 28, 20),
        ("FS138_C02_-20", im138, g138, 2, -20),
        ("FS159_C27_clean", im159, g159, 27, 0),
        ("FS138_C28_clean", im138, g138, 28, 0),
    ]
    for bk, (ep, md, ak) in registry.items():
        print(f"\n=== TRACE {bk} ===", flush=True)
        out["col_shuffled"][bk] = {}
        for mode_nm, c_rows, zm in [("full", 0, 1.0), ("4row", 4, 1.5)]:
            recs = []
            ok_corr = tot_corr = ok_clean = tot_clean = 0
            for idx_c, (nm, im, gr, cid, corrupt_dx) in enumerate(col_cases):
                gray = np.asarray(im.convert("L"), dtype=np.float32)
                c_list = copy.deepcopy([c for c in gr["cells"] if int(c["column"]) == cid])
                if corrupt_dx != 0:
                    apply_column_shift(c_list, corrupt_dx, im.width, reason="corrupt")
                before = score_column_centering(gray, c_list)["centering_ratio"]
                step = max(8, int(round(float(gr["meta"]["pitch_x"]) * 0.18)))
                base_offsets = [-2 * step, -step, 0, step, 2 * step]
                rng = random.Random(100 + idx_c)
                shuf = base_offsets[:]
                rng.shuffle(shuf)
                lmap = dict(zip(["A", "B", "C", "D", "E"], shuf))
                panel = render_shuffled_col_choices(im, c_list, shuf, crop_best_rows=c_rows, zoom=zm, show_ticks=False)
                prompt = (
                    "图中 A、B、C、D、E 是同一竖列汉字的 5 个打乱顺序的候选黄框（每个框独立平移）。\n"
                    "请先逐个简述每个框是否切到目标字笔画或套进了旁边邻列（写进 `obs`），再选出**最居中完整包住同一列白字、左右黑边最对称**的那个字母。\n"
                    '只输出单个JSON：{"obs":"A:...; B:...; C:...; D:...; E:...","choice":"A|B|C|D|E"}'
                )
                res = _safe_chat_json(ep, md, prompt, panel, max_tokens=320, api_key=ak)
                pick = str(res.get("choice") or "").strip().upper()
                dx = lmap.get(pick, 0)
                tr = copy.deepcopy(c_list)
                apply_column_shift(tr, dx, im.width, reason="t")
                after = score_column_centering(gray, tr)["centering_ratio"]
                good = (dx != 0 and after > before and dx * corrupt_dx < 0) if corrupt_dx != 0 else (dx == 0 or after <= before)
                if corrupt_dx != 0:
                    tot_corr += 1
                    ok_corr += int(good)
                else:
                    tot_clean += 1
                    ok_clean += int(good)
                recs.append({"case": nm, "map": lmap, "pick": pick, "dx": dx, "before": before, "after": after, "good": good, "obs": str(res.get("obs") or "")[:180]})
            print(f"  [SHUF {mode_nm}] corr={ok_corr}/{tot_corr} clean={ok_clean}/{tot_clean}", flush=True)
            for r in recs[:4]:
                print(f"    {r['case']:15s} pick={r['pick']} dx={r['dx']:+3d} ({r['before']:.2f}->{r['after']:.2f}) obs={r['obs']}", flush=True)
            out["col_shuffled"][bk][mode_nm] = {"corr": f"{ok_corr}/{tot_corr}", "clean": f"{ok_clean}/{tot_clean}", "cases": recs}

        # 2. Visual-choice single-glyph adjustment (shuffled A..E!)
        rng2 = random.Random(77)
        g_recs = []
        for gnm, bb, offs, expect_sign in [
            ("主_dy+14", [77, 443, 130, 490], [(0, -24), (0, -12), (0, 0), (0, 12), (0, 24)], "y<0"),
            ("國_dx-12", [60, 525, 115, 577], [(-20, 0), (-10, 0), (0, 0), (10, 0), (20, 0)], "x>0"),
        ]:
            shuf_o = offs[:]
            rng2.shuffle(shuf_o)
            omap = dict(zip(["A", "B", "C", "D", "E"], shuf_o))
            gp = render_glyph_1d_choices(im159, bb, shuf_o, zoom=2.6)
            res = _safe_chat_json(
                ep, md,
                "图中 A、B、C、D、E 是同一个汉字位置的 5 个打乱顺序的候选黄框。\n"
                "先简述哪个框切掉了上下/左右笔画或套进了邻字（`obs`），再选出**最完整居中包住中间那个单个汉字**的字母。\n"
                '只输出单个JSON：{"obs":"...","choice":"A|B|C|D|E"}',
                gp, max_tokens=260, api_key=ak,
            )
            pk = str(res.get("choice") or "").strip().upper()
            oxy = omap.get(pk, (0, 0))
            ok = (oxy[1] < 0) if expect_sign == "y<0" else (oxy[0] > 0)
            print(f"  [GLYPH CHOICE {gnm}] pick={pk} offset={oxy} ok={ok} obs={str(res.get('obs') or '')[:140]}", flush=True)
            g_recs.append({"case": gnm, "map": omap, "pick": pk, "offset": oxy, "ok": ok, "obs": str(res.get("obs") or "")[:200]})
        out["glyph_choice"][bk] = g_recs

        # 3. Zoom 3x stroke-continuity prompt (distinguishes weathered '駕' straight bars vs polka-dot 'chalk'!)
        z_recs = []
        for znm, bb, expect in [
            ("FS159_C29_駕", [72, 636, 129, 701], True),
            ("FS159_C29_chalk", [75, 765, 125, 815], False),
            ("FS159_C29_陳", [72, 476, 129, 526], True),
            ("FS159_C01_blank", [1740, 490, 1790, 540], False),
        ]:
            zi, _ = zoom_region_view(im159, bb, zoom=3.0, pad_ratio=0.72, show_box=True, autocontrast_cutoff=0.2, label=znm.replace("駕", "jia").replace("陳", "chen"))
            res = _safe_chat_json(
                ep, md,
                "这是拓片单字位置的 3× 放大图（左原图，右温和增强带绿框）。\n"
                "先在 `strokes` 里如实描述**左侧原图**绿框里的白点是**“连续成横/竖/撇/捺的长笔画”**还是**“随机分布的圆点斑噪/纯黑空白”**！\n"
                "只有看到真实连续的长笔画结构时才填 `has_char: true` 并识别繁体单字 `ch`；随机麻点或纯黑石面必须填 `has_char: false`。\n"
                '只输出单个JSON：{"strokes":"...","has_char":false,"ch":"","conf":0.0}',
                zi, max_tokens=220, api_key=ak,
            )
            hc = bool(res.get("has_char"))
            print(f"  [ZOOM CONT {znm}] has={hc} (exp={expect}) ch={res.get('ch')!r} strokes={str(res.get('strokes') or '')[:120]}", flush=True)
            z_recs.append({"case": znm, "expect": expect, "has_char": hc, "ch": res.get("ch"), "conf": res.get("conf"), "strokes": str(res.get("strokes") or "")[:200]})
        out["zoom_continuity"][bk] = z_recs

    Path("/root/Test/results/agent_tools_trace_diag.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSaved /root/Test/results/agent_tools_trace_diag.json", flush=True)


if __name__ == "__main__":
    main()
