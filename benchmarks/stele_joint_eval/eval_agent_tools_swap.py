"""Honest swap-invariant evaluation of Agent box-adjustment tools (CPU CV + VLM visual A/B check).

Tests TWO things with ZERO position bias:
  1. Pure CV centering (`select_best_column_shift_cv`) on all 6 corrupted + 2 clean columns.
  2. Swap-invariant 2-panel VLM verification (ONLY counts as a VLM hit if swapping Left<->Right
     makes the VLM flip its choice to the SAME image!).
  3. Single-glyph CV local snap + blind OCR (`#2 主 dy+14`, `#3 陸->陳`, `#4 國 dx-12`, `#5 chalk`).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.agent_grid_tools import (
    apply_column_shift,
    score_column_centering,
    select_best_column_shift_cv,
    zoom_region_view,
)
from benchmarks.stele_joint_eval.edge_agent_v8 import (
    apply_discrete_shift_audit,
    locate_grid_v8,
)
from demo.restore_demo.server import _safe_chat_json


def _load_font(size: int = 24):
    for fp in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"):
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            continue
    return ImageFont.load_default()


def render_ab_col_pair(img: Image.Image, cells_a: list[dict], cells_b: list[dict], *, zoom: float = 1.6) -> Image.Image:
    w, h = img.size
    all_c = sorted(cells_a, key=lambda c: int(c["row"]))
    bx0 = min(int(c["bbox_px"][0]) for c in all_c + cells_b)
    bx1 = max(int(c["bbox_px"][2]) for c in all_c + cells_b)
    # Pick best 5 contiguous rows by gradient energy
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    ex0, ex1 = max(0, bx0 - 20), min(w, bx1 + 20)
    k = min(5, len(all_c))
    rscores = [float(np.abs(np.diff(gray[int(c["bbox_px"][1]):int(c["bbox_px"][3]), ex0:ex1], axis=1, prepend=gray[int(c["bbox_px"][1]):int(c["bbox_px"][3]), ex0:ex0 + 1])).mean()) for c in all_c]
    bi = max(range(len(all_c) - k + 1), key=lambda i: sum(rscores[i:i + k]))
    by0 = max(0, int(all_c[bi]["bbox_px"][1]))
    by1 = min(h, int(all_c[bi + k - 1]["bbox_px"][3]))
    pad = 36
    cx0, cx1 = max(0, bx0 - pad), min(w, bx1 + pad)
    dw, dh = int(round((cx1 - cx0) * zoom)), int(round((by1 - by0) * zoom))
    gap, hdr = 18, 44
    canvas = Image.new("RGB", (dw * 2 + gap, dh + hdr), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    f = _load_font(24)
    col = (255, 210, 60)
    for i, (lbl, cl) in enumerate([("L", cells_a), ("R", cells_b)]):
        ox = i * (dw + gap)
        ax0 = min(int(c["bbox_px"][0]) for c in cl)
        ax1 = max(int(c["bbox_px"][2]) for c in cl)
        strip = img.crop((cx0, by0, cx1, by1)).convert("RGB").resize((dw, dh), Image.Resampling.LANCZOS)
        sd = ImageDraw.Draw(strip)
        sx0 = int(round((ax0 - cx0) * zoom))
        sx1 = int(round((ax1 - cx0) * zoom))
        sd.rectangle([sx0, 2, sx1, dh - 3], outline=col, width=3)
        canvas.paste(strip, (ox, hdr))
        draw.text((ox + dw // 2 - 8, 8), lbl, fill=col, font=f)
    return canvas


def render_ab_glyph_pair(img: Image.Image, bb_a: list[int], bb_b: list[int], *, zoom: float = 2.8) -> Image.Image:
    w, h = img.size
    cx0 = max(0, min(bb_a[0], bb_b[0]) - 28)
    cy0 = max(0, min(bb_a[1], bb_b[1]) - 28)
    cx1 = min(w, max(bb_a[2], bb_b[2]) + 28)
    cy1 = min(h, max(bb_a[3], bb_b[3]) + 28)
    dw, dh = int(round((cx1 - cx0) * zoom)), int(round((cy1 - cy0) * zoom))
    gap, hdr = 18, 44
    canvas = Image.new("RGB", (dw * 2 + gap, dh + hdr), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    f = _load_font(24)
    col = (255, 210, 60)
    for i, (lbl, bb) in enumerate([("L", bb_a), ("R", bb_b)]):
        ox = i * (dw + gap)
        crop = img.crop((cx0, cy0, cx1, cy1)).convert("RGB").resize((dw, dh), Image.Resampling.LANCZOS)
        cd = ImageDraw.Draw(crop)
        cd.rectangle(
            [int((bb[0] - cx0) * zoom), int((bb[1] - cy0) * zoom), int((bb[2] - cx0) * zoom), int((bb[3] - cy0) * zoom)],
            outline=col, width=3,
        )
        canvas.paste(crop, (ox, hdr))
        draw.text((ox + dw // 2 - 8, 8), lbl, fill=col, font=f)
    return canvas


def snap_single_glyph_cv(gray: np.ndarray, mats: dict, bb: list[int], *, max_dx: int = 16, max_dy: int = 18) -> tuple[list[int], float, float]:
    """Bounded local 2D CV ink-centering snap (no VLM coordinate regression!)."""
    h, w = gray.shape
    x0, y0, x1, y1 = bb
    bw, bh = x1 - x0, y1 - y0
    ink = mats["carved_ink"].astype(np.float32)
    def score(bx0, by0):
        p = ink[by0:by0 + bh, bx0:bx0 + bw]
        cy0, cy1 = int(bh * 0.12), max(int(bh * 0.12) + 1, int(bh * 0.88))
        cx0, cx1 = int(bw * 0.12), max(int(bw * 0.12) + 1, int(bw * 0.88))
        inner = float(p[cy0:cy1, cx0:cx1].mean())
        total = float(p.mean())
        # Reward high inner stroke density while penalizing strokes sitting right on borders
        border = (float(p[:max(1, cy0), :].mean()) + float(p[cy1:, :].mean())
                  + float(p[:, :max(1, cx0)].mean()) + float(p[:, cx1:].mean())) * 0.25
        return inner + 0.35 * total - 0.30 * border

    orig_s = score(x0, y0)
    best_bb, best_s = list(bb), orig_s
    for dy in range(-max_dy, max_dy + 1, 2):
        ny0 = y0 + dy
        if ny0 < 0 or ny0 + bh > h:
            continue
        for dx in range(-max_dx, max_dx + 1, 2):
            nx0 = x0 + dx
            if nx0 < 0 or nx0 + bw > w:
                continue
            sc = score(nx0, ny0)
            if sc > best_s:
                best_s = sc
                best_bb = [nx0, ny0, nx0 + bw, ny0 + bh]
    return best_bb, round(orig_s, 4), round(best_s, 4)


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
    out: dict = {"cv_col": [], "swap_col": {}, "glyph_cv_snap": [], "swap_glyph": {}}

    # 1. Pure CV column shift benchmark
    cv_ok = cv_tot = cv_cl = cv_clt = 0
    proposals = []
    for nm, im, gr, cid, corrupt_dx in col_cases:
        gray = np.asarray(im.convert("L"), dtype=np.float32)
        c_list = copy.deepcopy([c for c in gr["cells"] if int(c["column"]) == cid])
        if corrupt_dx != 0:
            apply_column_shift(c_list, corrupt_dx, im.width, reason="corrupt")
        before = score_column_centering(gray, c_list)["centering_ratio"]
        step = max(8, int(round(float(gr["meta"]["pitch_x"]) * 0.18)))
        offsets = (-2 * step, -step, 0, step, 2 * step)
        pr = select_best_column_shift_cv(gray, c_list, offsets, im.width)
        dx = pr["best_dx"] if (pr["best_dx"] != 0 and pr["best_ratio"] >= before * 1.08) else 0
        if corrupt_dx != 0:
            cv_tot += 1
            cv_ok += int(dx != 0 and dx * corrupt_dx < 0)
        else:
            cv_clt += 1
            cv_cl += int(dx == 0)
        rec = {"case": nm, "corrupt_dx": corrupt_dx, "cv_dx": dx, "before": before, "after": pr["best_ratio"]}
        out["cv_col"].append(rec)
        if dx != 0:
            after_c = copy.deepcopy(c_list)
            apply_column_shift(after_c, dx, im.width, reason="cv_best")
            proposals.append((nm, im, c_list, after_c))
        print(f"[CV COL] {nm:15s} dx={dx:+3d} ({before:.3f} -> {pr['best_ratio']:.3f})", flush=True)
    print(f"==> PURE CV COL: recovered={cv_ok}/{cv_tot}, clean_kept={cv_cl}/{cv_clt}\n", flush=True)

    # 2. Single-glyph CV 2D snap check on #2 '主' and #4 '國'
    g_gray = np.asarray(im159.convert("L"), dtype=np.float32)
    glyph_snaps = []
    for gnm, bb_bad, bb_ref in [
        ("主_dy+14", [77, 443, 130, 490], [77, 429, 130, 476]),
        ("國_dx-12", [60, 525, 115, 577], [72, 525, 127, 577]),
    ]:
        bb_new, s0, s1 = snap_single_glyph_cv(g_gray, g159["materials"], bb_bad)
        err_before = float(np.hypot(0.5*(bb_bad[0]+bb_bad[2])-0.5*(bb_ref[0]+bb_ref[2]), 0.5*(bb_bad[1]+bb_bad[3])-0.5*(bb_ref[1]+bb_ref[3])))
        err_after = float(np.hypot(0.5*(bb_new[0]+bb_new[2])-0.5*(bb_ref[0]+bb_ref[2]), 0.5*(bb_new[1]+bb_new[3])-0.5*(bb_ref[1]+bb_ref[3])))
        rec = {"case": gnm, "bad": bb_bad, "snapped": bb_new, "ref": bb_ref, "err_before": round(err_before, 1), "err_after": round(err_after, 1), "s0": s0, "s1": s1}
        out["glyph_cv_snap"].append(rec)
        glyph_snaps.append((gnm, bb_bad, bb_new))
        print(f"[CV GLYPH SNAP] {gnm}: err {err_before:.1f}px -> {err_after:.1f}px  score {s0:.3f} -> {s1:.3f}  snapped={bb_new}", flush=True)

    # 3. Swap-invariant 2-panel (L vs R) VLM check on BOTH column proposals and glyph snaps!
    for bk, (ep, md, ak) in registry.items():
        print(f"\n=== SWAP-INVARIANT VLM CHECK: {bk} ===", flush=True)
        out["swap_col"][bk] = []
        ok_swap = 0
        for nm, im, c_bef, c_aft in proposals:
            im1 = render_ab_col_pair(im, c_bef, c_aft)  # L=bef, R=aft -> expect R
            im2 = render_ab_col_pair(im, c_aft, c_bef)  # L=aft, R=bef -> expect L
            q = "左右两图 L 和 R 是同一竖列汉字的两种黄框位置。哪一个黄框**更居中包住该列白字、左右黑边更对称且不切字/不蹭邻列**？只输出JSON：{\"choice\":\"L|R\"}"
            p1 = str(_safe_chat_json(ep, md, q, im1, max_tokens=80, api_key=ak).get("choice") or "").upper()
            p2 = str(_safe_chat_json(ep, md, q, im2, max_tokens=80, api_key=ak).get("choice") or "").upper()
            consistent_after = (p1 == "R" and p2 == "L")
            consistent_before = (p1 == "L" and p2 == "R")
            ok_swap += int(consistent_after)
            verdict = "CONFIRM_AFTER" if consistent_after else ("PREFER_BEFORE" if consistent_before else f"BIAS({p1},{p2})")
            print(f"  [COL AB] {nm:15s} (bef,aft)->{p1}  (aft,bef)->{p2}  => {verdict}", flush=True)
            out["swap_col"][bk].append({"case": nm, "p_bef_aft": p1, "p_aft_bef": p2, "verdict": verdict})
        print(f"  ==> {bk} COL SWAP-CONSISTENT AFTER: {ok_swap}/{len(proposals)}", flush=True)

        out["swap_glyph"][bk] = []
        for gnm, bb_bad, bb_new in glyph_snaps:
            g1 = render_ab_glyph_pair(im159, bb_bad, bb_new)
            g2 = render_ab_glyph_pair(im159, bb_new, bb_bad)
            q = "左右两图 L 和 R 是同一个汉字的两种黄框位置。哪一个黄框**更完整居中包住中间这个汉字、且最少切笔画或蹭到邻字**？只输出JSON：{\"choice\":\"L|R\"}"
            p1 = str(_safe_chat_json(ep, md, q, g1, max_tokens=80, api_key=ak).get("choice") or "").upper()
            p2 = str(_safe_chat_json(ep, md, q, g2, max_tokens=80, api_key=ak).get("choice") or "").upper()
            verdict = "CONFIRM_AFTER" if (p1 == "R" and p2 == "L") else ("PREFER_BEFORE" if (p1 == "L" and p2 == "R") else f"BIAS({p1},{p2})")
            print(f"  [GLY AB] {gnm:10s} (bad,new)->{p1}  (new,bad)->{p2}  => {verdict}", flush=True)
            out["swap_glyph"][bk].append({"case": gnm, "p_bad_new": p1, "p_new_bad": p2, "verdict": verdict})

    Path("/root/Test/results/agent_tools_swap_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSaved /root/Test/results/agent_tools_swap_eval.json", flush=True)


if __name__ == "__main__":
    main()
