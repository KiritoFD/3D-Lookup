"""Independent Qwen3.8-27B judge and automatic metrics for repair outputs.

The judge sees a blind context panel (original full page, original target column,
original ROI, result ROI, result column, original/result target neighborhood)
without arm names, clean synthetic targets, or case identifiers. Judge outputs are
cached by (case, target, composite sha256) so shared candidates are scored once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .common import LEDGERS, load_font, sha256_file
from .vlm import chat_json

JUDGE_BACKEND = "q27"
RUBRIC_VERSION = "v2_strict"

GLYPH_PROMPT = """你是独立碑刻拓片修复评测员。图中各面板均为同一目标格及其上下文，红框只标出目标格，不表示答案：
A=原始整页；B=原始目标整列；C=原始局部ROI；D=修复后局部ROI；E=修复后目标整列；F=修复后目标邻域放大；G=原始目标邻域放大。
已确认目标字是繁体汉字「{target_char}」。上下文(A/B/E)只能帮助定位，不能作为字正确的证据；判定必须只看红框内实际可见的像素笔画。
请严格按以下规则判断：
1) visible_pattern：红框内实际是什么？只能选 blank_chalk(白斑/粉笔覆盖) / texture(无字石面纹理) / partial_strokes(残笔) / complete_glyph(完整可辨的字) / dark_box(矩形暗块或平滑填充) / other。
2) target_visible_strokes：用一句话描述红框内实际笔画；看不到就写 none。
3) context_used_as_evidence：是否因为上下文语义或期望字才认为字对。
4) char_correct：仅当红框内能独立辨认出「{target_char}」的完整结构才为 true；若仍是白斑、石面纹理、残笔、暗块或无法独立辨认，必须为 false 或 uncertain。禁止因为上下文出现「{target_char}」而判 true。
5) residual_preserved：原有可信残存笔画是否保留（原图无残笔则 uncertain）。
6) neighbor_changed：相邻文字是否被改动；layout_ok：目标位置/尺度是否合理。
7) artifact：是否出现矩形暗块/平滑灰块/明显矩形接缝/干净现代印刷字体/洗白/重影；出现任一必须为 true。
8) style_score：0-4；no_edit：D与C相比红框内是否几乎没有修复变化。
9) repair_success：仅当 char_correct=true、visible_pattern=complete_glyph、artifact=false、neighbor_changed=false、layout_ok=true、no_edit=false、residual_preserved!=false、context_used_as_evidence=false 时才为 true。
严格只输出一个JSON对象，不要解释：
{{"visible_pattern":"blank_chalk|texture|partial_strokes|complete_glyph|dark_box|other","target_visible_strokes":"...","context_used_as_evidence":false,"read_char":"单字或uncertain","char_correct":true|false|"uncertain","residual_preserved":true|false|"uncertain","neighbor_changed":true|false,"style_score":0,"artifact":true|false,"no_edit":true|false,"layout_ok":true|false,"repair_success":true|false,"failure_type":"none|wrong_char|stroke_loss|washed_out|no_edit|artifact|layout|uncertain","confidence":0.0,"notes":"简短依据"}}"""

BG_PROMPT = """你是独立碑刻拓片修复评测员。图中各面板均为同一目标区域及其上下文，红框只标出目标区域：
A=原始整页；B=原始目标整列；C=原始局部ROI；D=修复后局部ROI；E=修复后目标整列；F=修复后目标邻域放大；G=原始目标邻域放大。
该目标区域是无字背景，禁止生成任何汉字或笔画。请严格判断：
1) visible_pattern：红框内实际是什么？texture(自然石面拓印纹理) / blank_chalk(仍有白斑) / new_strokes(出现汉字或笔画) / dark_box(矩形暗块或平滑灰块) / other。
2) has_new_char：是否出现任何汉字/笔画。
3) background_clean：白色污染/裂纹/噪点是否被清理（若原本无明显污染且结果仅细微重采样，可为 true，但 no_edit 必须为 true）。
4) texture_continuous：目标区域纹理是否与周边石面自然连续；若出现均匀矩形块或可见边界必须为 false。
5) artifact：是否出现矩形暗块/平滑灰块/明显接缝/洗白/新笔画；出现任一必须为 true。
6) neighbor_changed；no_edit（D与C相比是否几乎无变化）；style_score 0-4。
7) repair_success：仅当 background_clean=true、texture_continuous=true、has_new_char=false、artifact=false、neighbor_changed=false、no_edit=false、visible_pattern=texture 时为 true。
严格只输出一个JSON对象，不要解释：
{{"visible_pattern":"texture|blank_chalk|new_strokes|dark_box|other","has_new_char":true|false,"background_clean":true|false,"texture_continuous":true|false,"neighbor_changed":true|false,"style_score":0,"artifact":true|false,"no_edit":true|false,"repair_success":true|false,"failure_type":"none|new_char|incomplete_clean|artifact|no_edit|neighbor_changed|uncertain","confidence":0.0,"notes":"简短依据"}}"""


def _fit(im: Image.Image, box_w: int, box_h: int) -> Image.Image:
    im = im.convert("RGB")
    sc = min(box_w / im.width, box_h / im.height)
    return im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.Resampling.LANCZOS)


def _draw_box(im: Image.Image, box: list[int], scale: float, color=(255, 30, 30), width=3) -> Image.Image:
    out = im.copy()
    dr = ImageDraw.Draw(out)
    x0, y0, x1, y1 = [int(round(v * scale)) for v in box]
    dr.rectangle([x0, y0, x1, y1], outline=color, width=width)
    return out


def _column_box(page_id: str, case: dict, full_size: tuple[int, int]) -> list[int]:
    col = None
    try:
        col = int(case["cell_id"].split("_")[0].lstrip("C"))
    except Exception:
        pass
    x0, y0, x1, y1 = case["target_bbox_xyxy"]
    if col is not None:
        try:
            led = json.loads(Path(LEDGERS[page_id]).read_text(encoding="utf-8"))
            cells = [c for c in led["cells"] if int(c["column"]) == col]
            if cells:
                x0 = min(int(c["bbox_px"][0]) for c in cells) - 8
                y0 = min(int(c["bbox_px"][1]) for c in cells) - 8
                x1 = max(int(c["bbox_px"][2]) for c in cells) + 8
                y1 = max(int(c["bbox_px"][3]) for c in cells) + 8
        except Exception:
            pass
    W, H = full_size
    return [max(0, x0), max(0, y0), min(W, x1), min(H, y1)]


def make_judge_panel(run_root: Path, case: dict, composite_path: Path) -> Image.Image:
    cid = case["case_id"]
    src_full = Image.open(run_root / case["source_path"]).convert("RGB")
    comp_full = Image.open(composite_path).convert("RGB")
    if comp_full.size != src_full.size:
        comp_full = comp_full.resize(src_full.size, Image.Resampling.LANCZOS)
    rx0, ry0, rx1, ry1 = case["roi_xyxy"]
    tbox = case["target_bbox_xyxy"]
    roi_src = src_full.crop((rx0, ry0, rx1, ry1))
    roi_comp = comp_full.crop((rx0, ry0, rx1, ry1))
    tbox_roi = [tbox[0] - rx0, tbox[1] - ry0, tbox[2] - rx0, tbox[3] - ry0]
    col_box = _column_box(case["page_id"], case, src_full.size)
    col_src = src_full.crop(tuple(col_box))
    col_comp = comp_full.crop(tuple(col_box))
    col_t = [tbox[0] - col_box[0], tbox[1] - col_box[1], tbox[2] - col_box[0], tbox[3] - col_box[1]]
    # target neighborhood zoom (context included)
    pad = 34
    zx0 = max(0, tbox[0] - pad)
    zy0 = max(0, tbox[1] - pad)
    zx1 = min(src_full.width, tbox[2] + pad)
    zy1 = min(src_full.height, tbox[3] + pad)
    zoom_src = src_full.crop((zx0, zy0, zx1, zy1))
    zoom_comp = comp_full.crop((zx0, zy0, zx1, zy1))
    zoom_t = [tbox[0] - zx0, tbox[1] - zy0, tbox[2] - zx0, tbox[3] - zy0]

    W, H = 1900, 820
    canvas = Image.new("RGB", (W, H), (28, 28, 28))
    dr = ImageDraw.Draw(canvas)
    font = load_font(20)
    small = load_font(16)

    def put(im: Image.Image, x: int, y: int, bw: int, bh: int, label: str):
        fit = _fit(im, bw, bh)
        ox = x + (bw - fit.width) // 2
        oy = y + (bh - fit.height) // 2
        canvas.paste(fit, (ox, oy))
        dr.text((x, y - 24), label, fill=(255, 255, 255), font=small)

    # top row: A full original, B column original, E column result, C ROI original, D ROI result
    put(_draw_box(src_full, tbox, 1.0), 20, 40, 430, 280, "A 原始整页")
    sc_col = min(620 / col_src.height, 170 / col_src.width)
    col_src_fit = _fit(col_src, 170, 620)
    sc_c = col_src_fit.height / max(1, col_src.height)
    # fit via direct resize and scale box
    col_src_r = col_src.resize(col_src_fit.size, Image.Resampling.LANCZOS)
    col_src_r = _draw_box(col_src_r, col_t, sc_c, width=3)
    col_comp_r = col_comp.resize(col_src_fit.size, Image.Resampling.LANCZOS)
    col_comp_r = _draw_box(col_comp_r, col_t, sc_c, width=3)
    canvas.paste(col_src_r, (490, 40))
    dr.text((490, 16), "B 原始目标整列", fill=(255, 255, 255), font=small)
    canvas.paste(col_comp_r, (680, 40))
    dr.text((680, 16), "E 修复后目标整列", fill=(255, 255, 255), font=small)
    roi_src_ann = _draw_box(roi_src, tbox_roi, 1.0, width=4)
    roi_comp_ann = _draw_box(roi_comp, tbox_roi, 1.0, width=4)
    put(roi_src_ann, 880, 40, 340, 340, "C 原始局部ROI")
    put(roi_comp_ann, 1240, 40, 340, 340, "D 修复后局部ROI")
    zoom_src_ann = _draw_box(zoom_src, zoom_t, 1.0, width=3)
    zoom_comp_ann = _draw_box(zoom_comp, zoom_t, 1.0, width=3)
    put(zoom_src_ann, 1590, 40, 290, 290, "G 原始邻域")
    # second row: zoom result large, plus note
    put(zoom_comp_ann, 880, 450, 420, 330, "F 修复后目标邻域")
    put(zoom_src_ann, 1320, 450, 250, 250, "G 原始邻域(重复)")
    dr.text((20, 690), "红框=目标位置；请结合整页/整列上下文与局部结果判断，不要只看单字。", fill=(220, 220, 120), font=font)
    return canvas


def _normalize_glyph(obj: dict) -> dict:
    out = dict(obj)
    if out.get("char_correct") not in (True, False, "uncertain"):
        s = str(out.get("char_correct")).lower()
        out["char_correct"] = True if s in ("true", "yes", "1") else (False if s in ("false", "no", "0") else "uncertain")
    for k in ("residual_preserved",):
        if out.get(k) not in (True, False, "uncertain"):
            s = str(out.get(k)).lower()
            out[k] = True if s in ("true", "yes", "1") else (False if s in ("false", "no", "0") else "uncertain")
    for k in ("context_used_as_evidence", "neighbor_changed", "artifact", "no_edit", "layout_ok", "repair_success"):
        if not isinstance(out.get(k), bool):
            out[k] = str(out.get(k)).lower() in ("true", "yes", "1")
    out["visible_pattern"] = str(out.get("visible_pattern") or "other").lower()
    out["target_visible_strokes"] = str(out.get("target_visible_strokes") or "")
    try:
        out["style_score"] = max(0.0, min(4.0, float(out.get("style_score", 0))))
    except Exception:
        out["style_score"] = 0.0
    try:
        out["confidence"] = max(0.0, min(1.0, float(out.get("confidence", 0))))
    except Exception:
        out["confidence"] = 0.0
    out["read_char"] = str(out.get("read_char") or "uncertain")
    out["failure_type"] = str(out.get("failure_type") or "uncertain")
    out["notes"] = str(out.get("notes") or "")
    return out


def _normalize_bg(obj: dict) -> dict:
    out = dict(obj)
    out["visible_pattern"] = str(out.get("visible_pattern") or "other").lower()
    for k in ("has_new_char", "background_clean", "texture_continuous", "neighbor_changed", "artifact", "no_edit", "repair_success"):
        if not isinstance(out.get(k), bool):
            out[k] = str(out.get(k)).lower() in ("true", "yes", "1")
    try:
        out["style_score"] = max(0.0, min(4.0, float(out.get("style_score", 0))))
    except Exception:
        out["style_score"] = 0.0
    try:
        out["confidence"] = max(0.0, min(1.0, float(out.get("confidence", 0))))
    except Exception:
        out["confidence"] = 0.0
    out["failure_type"] = str(out.get("failure_type") or "uncertain")
    out["notes"] = str(out.get("notes") or "")
    return out


def judge_output(run_root: Path, case: dict, arm: str, seed: int | str, backend: str = JUDGE_BACKEND,
                 force: bool = False) -> dict:
    out_dir = run_root / "outputs" / case["case_id"] / arm / str(seed)
    comp_path = out_dir / "composite.png"
    metrics_path = out_dir / "metrics.json"
    if not comp_path.exists() or not metrics_path.exists():
        return {"status": "missing", "error": "missing_output", "arm": arm, "case_id": case["case_id"], "seed": seed}
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics.get("status") != "ok":
        rec = {"status": "skipped_error", "error": metrics.get("error"), "arm": arm, "case_id": case["case_id"], "seed": seed}
        (out_dir / "judge.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        return rec
    cache_dir = run_root / "judge_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{RUBRIC_VERSION}|{case['case_id']}|{case.get('target_char')}|{case.get('category')}|{sha256_file(comp_path)}".encode()).hexdigest()[:24]
    cache_path = cache_dir / f"{key}.json"
    if cache_path.exists() and not force:
        rec = json.loads(cache_path.read_text(encoding="utf-8"))
        rec = dict(rec); rec["arm"] = arm; rec["seed"] = seed
        (out_dir / "judge.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        return rec
    panel = make_judge_panel(run_root, case, comp_path)
    panel_path = run_root / "judge_inputs" / case["case_id"] / f"{arm}_{seed}.jpg"
    panel_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(panel_path, quality=88)
    is_bg = case.get("category") == "background" or not case.get("target_char")
    prompt = BG_PROMPT if is_bg else GLYPH_PROMPT.format(target_char=case["target_char"])
    err = None
    raw = ""
    obj = None
    dt = 0.0
    for attempt in range(2):
        try:
            obj, raw, dt = chat_json(backend, [panel], prompt, max_tokens=600)
            break
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            time.sleep(1.0)
    if obj is None:
        rec = {"status": "judge_error", "error": err, "arm": arm, "case_id": case["case_id"], "seed": seed,
               "backend": backend, "panel_path": str(panel_path)}
    else:
        norm = _normalize_bg(obj) if is_bg else _normalize_glyph(obj)
        rec = {"status": "ok", "arm": arm, "case_id": case["case_id"], "seed": seed,
               "backend": backend, "rubric_version": RUBRIC_VERSION, "is_background": is_bg, "panel_path": str(panel_path),
               "judge": norm, "raw_response": raw, "elapsed_s": dt,
               "composite_sha256": sha256_file(comp_path)}
    cache_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "judge.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return rec


def auto_metrics(run_root: Path, case: dict, arm: str, seed: int | str) -> dict:
    """Compute mask constraints, raw change area, boundary seam, and synthetic GT metrics."""
    from skimage.metrics import structural_similarity as ssim

    out_dir = run_root / "outputs" / case["case_id"] / arm / str(seed)
    comp_path = out_dir / "composite.png"
    metrics_path = out_dir / "metrics.json"
    if not comp_path.exists() or not metrics_path.exists():
        return {}
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    cid = case["case_id"]
    src_full = Image.open(run_root / case["source_path"]).convert("RGB")
    comp_full = Image.open(comp_path).convert("RGB")
    rx0, ry0, rx1, ry1 = case["roi_xyxy"]
    roi_src = src_full.crop((rx0, ry0, rx1, ry1))
    roi_comp = comp_full.crop((rx0, ry0, rx1, ry1))
    mask = np.asarray(Image.open(run_root / case["edit_mask_path"]).convert("L")) > 0
    protect = np.asarray(Image.open(run_root / case["protect_mask_path"]).convert("L")) > 0
    src_roi_arr = np.asarray(roi_src.convert("L"), dtype=np.float32)
    comp_roi_arr = np.asarray(roi_comp.convert("L"), dtype=np.float32)
    diff_roi = np.abs(comp_roi_arr - src_roi_arr)
    changed_roi = diff_roi > 0
    outside_changed = int((changed_roi & ~mask).sum())
    protected_changed = int((changed_roi & protect).sum())
    mask_px = int(mask.sum())
    changed_inside = int((changed_roi & mask).sum())
    # raw changed fraction before compositing
    raw_changed_frac = None
    raw_roi_path = out_dir / "raw_roi.png"
    if raw_roi_path.exists():
        raw_roi = Image.open(raw_roi_path).convert("L")
        if raw_roi.size != roi_src.size:
            raw_roi = raw_roi.resize(roi_src.size, Image.Resampling.LANCZOS)
        raw_arr = np.asarray(raw_roi, dtype=np.float32)
        raw_changed_frac = round(float((np.abs(raw_arr - src_roi_arr) > 2).mean()), 6)
    elif (out_dir / "raw.png").exists():
        raw = Image.open(out_dir / "raw.png").convert("L")
        if raw.size != src_full.size:
            raw = raw.resize(src_full.size, Image.Resampling.LANCZOS)
        raw_arr = np.asarray(raw, dtype=np.float32)
        src_arr = np.asarray(src_full.convert("L"), dtype=np.float32)
        raw_changed_frac = round(float((np.abs(raw_arr - src_arr) > 2).mean()), 6)
    # boundary seam: gradient magnitude delta on 2px ring just inside/outside mask boundary
    from scipy.ndimage import binary_erosion
    ring = mask & ~binary_erosion(mask, iterations=2)
    def grad(a):
        gy, gx = np.gradient(a)
        return np.sqrt(gx * gx + gy * gy)
    if ring.any():
        g_src = grad(src_roi_arr)
        g_comp = grad(comp_roi_arr)
        seam_delta = float(np.abs(g_comp[ring] - g_src[ring]).mean())
    else:
        seam_delta = 0.0
    # uniform box / texture collapse indicator inside mask vs surrounding ring
    try:
        from scipy.ndimage import binary_dilation
        ring_outer = binary_dilation(mask, iterations=8) & ~binary_dilation(mask, iterations=2)
        ring_std = float(src_roi_arr[ring_outer].std()) if ring_outer.any() else float(src_roi_arr.std())
        inside_std = float(comp_roi_arr[mask].std()) if mask.any() else 0.0
        texture_ratio = inside_std / max(1e-6, ring_std)
    except Exception:
        ring_std, inside_std, texture_ratio = 0.0, 0.0, 1.0
    uniform_box_suspect = bool(texture_ratio < 0.22 and (changed_inside / max(1, mask_px)) > 0.45 and mask_px > 200)
    res = {
        "mask_px": mask_px,
        "changed_pixels_inside_mask": changed_inside,
        "changed_fraction_mask": round(changed_inside / max(1, mask_px), 4),
        "outside_changed_pixels": outside_changed,
        "protected_changed_pixels": protected_changed,
        "hard_ok": bool(outside_changed == 0 and protected_changed == 0 and m.get("status") == "ok"),
        "raw_changed_fraction": raw_changed_frac,
        "seam_gradient_delta": round(seam_delta, 3),
        "texture_std_ratio": round(texture_ratio, 3),
        "uniform_box_suspect": uniform_box_suspect,
        "stroke_f1_synth": None, "stroke_precision_synth": None, "stroke_recall_synth": None,
        "psnr_synth": None, "ssim_synth": None,
    }
    # synthetic GT metrics: only when clean target is available and task is synthetic
    if not case.get("is_real"):
        clean_path = case.get("gt_clean_path")
        fine_path = case.get("fine_mask_path")
        if clean_path and Path(clean_path).exists():
            clean_full = Image.open(clean_path).convert("RGB")
            roi_clean = clean_full.crop((rx0, ry0, rx1, ry1))
            clean_arr = np.asarray(roi_clean.convert("L"), dtype=np.float32)
            if fine_path and (run_root / fine_path).exists():
                dmg = np.asarray(Image.open(run_root / fine_path).convert("L")) > 0
            else:
                dmg = mask
            # restrict stroke F1 to target bbox/damage region
            tb = case["target_bbox_xyxy"]
            tb_roi = np.zeros_like(mask)
            tb_roi[max(0, tb[1] - ry0):max(0, tb[3] - ry0), max(0, tb[0] - rx0):max(0, tb[2] - rx0)] = True
            region = dmg & tb_roi if case.get("category") != "background" else dmg
            if region.any():
                gt_ink = (clean_arr >= 105.0) & region
                pred_ink = (comp_roi_arr >= 105.0) & region
                tp = int((gt_ink & pred_ink).sum())
                fp = int((~gt_ink & pred_ink).sum())
                fn = int((gt_ink & ~pred_ink).sum())
                prec = tp / max(1, tp + fp)
                rec = tp / max(1, tp + fn)
                f1 = 2 * prec * rec / max(1e-9, prec + rec)
                res.update({"stroke_precision_synth": round(prec, 4), "stroke_recall_synth": round(rec, 4),
                            "stroke_f1_synth": round(f1, 4)})
                mse = float(((comp_roi_arr[region] - clean_arr[region]) ** 2).mean())
                res["psnr_synth"] = round(10 * math.log10(255.0 * 255.0 / max(1e-9, mse)), 2)
                # SSIM on target bbox crop (with padding) to have enough area
                pad = 8
                cy0, cy1 = max(0, tb[1] - ry0 - pad), min(roi_src.height, tb[3] - ry0 + pad)
                cx0, cx1 = max(0, tb[0] - rx0 - pad), min(roi_src.width, tb[2] - rx0 + pad)
                a = comp_roi_arr[cy0:cy1, cx0:cx1]
                b = clean_arr[cy0:cy1, cx0:cx1]
                if min(a.shape) >= 7:
                    try:
                        res["ssim_synth"] = round(float(ssim(a, b, data_range=255.0)), 4)
                    except Exception:
                        pass
    return res


def overall_success(judge_rec: dict, auto: dict, case: dict) -> tuple[bool, str]:
    """Apply hard constraints + independent judge; returns (success, failure_type)."""
    if judge_rec.get("status") != "ok":
        return False, judge_rec.get("error") or "judge_unavailable"
    if not auto.get("hard_ok", False):
        if auto.get("outside_changed_pixels", 0) > 0:
            return False, "outside_leakage"
        if auto.get("protected_changed_pixels", 0) > 0:
            return False, "protected_changed"
        return False, "execution_error"
    if auto.get("changed_pixels_inside_mask", 0) == 0:
        return False, "no_edit"
    if auto.get("uniform_box_suspect", False):
        return False, "artifact_box"
    j = judge_rec.get("judge") or {}
    is_bg = judge_rec.get("is_background")
    pattern = str(j.get("visible_pattern") or "other")
    if is_bg:
        ok = bool(j.get("repair_success") and j.get("background_clean") and j.get("texture_continuous")
                  and not j.get("has_new_char") and not j.get("no_edit")
                  and not j.get("artifact") and not j.get("neighbor_changed")
                  and pattern == "texture")
        if ok:
            return True, "none"
        if j.get("has_new_char") or pattern == "new_strokes":
            return False, "new_char"
        if pattern == "dark_box":
            return False, "artifact_box"
        if j.get("no_edit"):
            return False, "no_edit"
        if j.get("neighbor_changed"):
            return False, "neighbor_changed"
        if j.get("artifact"):
            return False, "artifact"
        if not j.get("background_clean"):
            return False, "incomplete_clean"
        return False, str(j.get("failure_type") or "background_fail")
    # glyph tasks: strict visible-stroke evidence, no context-only acceptance
    ok = bool(j.get("repair_success") and j.get("char_correct") is True
              and pattern == "complete_glyph"
              and not j.get("context_used_as_evidence")
              and j.get("residual_preserved") is not False
              and not j.get("neighbor_changed") and not j.get("artifact")
              and j.get("layout_ok", True) and not j.get("no_edit"))
    if ok:
        return True, "none"
    if pattern == "dark_box":
        return False, "artifact_box"
    if pattern in ("blank_chalk", "texture", "partial_strokes"):
        return False, "no_repair_strokes" if j.get("char_correct") is not True else "visible_pattern_fail"
    if j.get("char_correct") is not True:
        return False, "wrong_char" if j.get("char_correct") is False else "uncertain"
    if j.get("context_used_as_evidence"):
        return False, "context_only_guess"
    if j.get("residual_preserved") is False:
        return False, "stroke_loss"
    if j.get("no_edit"):
        return False, "no_edit"
    if j.get("neighbor_changed"):
        return False, "neighbor_changed"
    if j.get("artifact"):
        return False, "artifact"
    if not j.get("layout_ok", True):
        return False, "layout"
    return False, str(j.get("failure_type") or "repair_failed")


def judge_all(run_root: Path, split: str = "all", arms: str | None = None, force: bool = False) -> None:
    rows = [json.loads(l) for l in open(run_root / "manifest.jsonl", encoding="utf-8") if l.strip()]
    if split != "all":
        rows = [r for r in rows if r.get("split") == split]
    out_root = run_root / "outputs"
    arm_filter = set(a.strip() for a in arms.split(",")) if arms else None
    for case in rows:
        cdir = out_root / case["case_id"]
        if not cdir.exists():
            continue
        for arm_dir in sorted(cdir.iterdir()):
            if not arm_dir.is_dir():
                continue
            if arm_filter and arm_dir.name not in arm_filter:
                continue
            for seed_dir in sorted(arm_dir.iterdir()):
                if not seed_dir.is_dir() or not (seed_dir / "metrics.json").exists():
                    continue
                seed_label = int(seed_dir.name) if seed_dir.name.isdigit() else seed_dir.name
                rec = judge_output(run_root, case, arm_dir.name, seed_label, force=force)
                auto = auto_metrics(run_root, case, arm_dir.name, seed_label)
                if rec.get("status") == "ok":
                    ok, ftype = overall_success(rec, auto, case)
                    j = rec["judge"]
                    print(f"{case['case_id']}/{arm_dir.name}/{seed_label} ok={ok} ftype={ftype} char={j.get('char_correct', j.get('background_clean'))} style={j.get('style_score')}", flush=True)
                else:
                    print(f"{case['case_id']}/{arm_dir.name}/{seed_label} judge={rec.get('status')} {rec.get('error')}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default="/root/bagel_exp/qwen21_turbo_24h/run01")
    ap.add_argument("--split", default="all", choices=["all", "dev", "eval"])
    ap.add_argument("--arms", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    judge_all(Path(args.run_root), args.split, args.arms or None, args.force)


if __name__ == "__main__":
    main()
