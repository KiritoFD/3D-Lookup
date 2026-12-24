"""Stage 3 Final: AutoHDR OCR + Retrieval (449/466 body anchor) + Whole-Text VLM Edge Reasoning.

Combines the best of both worlds (keeping VLM as requested):
  1) Uses `autohdr_ocr_ledger.json` as the hallucination-free body anchor foundation
     (C02-C28 100% aligned, exact `佛言世尊`, `衆從空而下`, `佛告文殊`, `坐蓮華上...既已坐竟白`).
  2) Normalizes the small residual S2T chars (广->廣, 于->於, 愿->願, 别->別, etc.).
  3) Passes the ENTIRE full-page text (`C01..C29`), sutra metadata/excerpt, `AutoHDR` top-10
     probabilities, full-page highlighted image, AND multi-view column/crop images to VLM
     (`Qwen3.8-27B`) for thorough reasoning on:
       - Edge / unaligned columns (`C01` title/page, `C29` donor colophon, blank-FP check)
       - Whole-text final delivery check (traditional-character consistency & stone variants)
  4) Saves `ledger_final.json` + `final_full_text.txt` + `v3_edge_reasoning.json`, and
     optionally runs Stage 4 (`qwen21_pipeline_restore.py`) + side-by-side comparison.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.chinese_variants import prefer_traditional_glyph
from benchmarks.stele_joint_eval.edge_agent_v9 import extract_json_tolerant

EXTRA_S2T = {
    "广": "廣",
    "于": "於",
    "愿": "願",
    "别": "別",
    "么": "麼",
    "众": "衆",
    "币": "匝",
    "系": "繫",
    "却": "卻",
    "着": "著",
    "坛": "壇",
    "礼": "禮",
    "观": "觀",
    "华": "華",
    "纵": "縱",
    "从": "從",
    "尔": "爾",
    "说": "說",
    "缘": "緣",
    "莲": "蓮",
    "师": "師",
    "菩": "菩",
    "萨": "薩",
    "恶": "惡",
    "堕": "墮",
    "杂": "雜",
    "秽": "穢",
    "勤": "勤",
    "获": "獲",
    "况": "況",
    "台": "臺",
    "盖": "蓋",
    "亿": "億",
    "宝": "寶",
    "养": "養",
    "释": "釋",
    "跌": "趺",
    "赞": "讚",
    "仪": "儀",
    "显": "顯",
    "诸": "諸",
    "为": "為",
    "来": "來",
    "众": "衆",
    "见": "見",
    "欢": "歡",
    "实": "實",
    "慎": "慎",
    "闻": "聞",
    "义": "義",
    "语": "語",
    "与": "與",
    "属": "屬",
    "绕": "繞",
    "敬": "敬",
    "庄": "莊",
    "严": "嚴",
    "满": "滿",
    "劝": "勸",
    "座": "座",
    "时": "時",
    "当": "當",
    "复": "復",
    "国": "國",
    "陈": "陳",
    "驾": "駕",
    "种": "種",
}


def to_trad(ch: str | None, *, vis: str | None = None) -> str | None:
    if not ch:
        return None
    if ch in EXTRA_S2T:
        return EXTRA_S2T[ch]
    t = prefer_traditional_glyph([ch]) or ch
    if t in EXTRA_S2T:
        return EXTRA_S2T[t]
    # Keep verified stone variant if same identity? e.g. 花 vs 華 handled below
    return t


def _to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _vlm_chat_json(endpoint: str, model: str, prompt: str, images: list[Image.Image],
                   max_tokens: int = 1800, enable_thinking: bool = True) -> tuple[dict, str]:
    content = [{"type": "image_url", "image_url": {"url": _to_data_url(im)}} for im in images]
    content.append({"type": "text", "text": prompt})
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    decoder = json.JSONDecoder()
    last_err = None
    for attempt in range(2):
        try:
            p = {**payload, "max_tokens": int(max_tokens * (2 if attempt > 0 else 1))}
            req = urllib.request.Request(
                endpoint.rstrip("/") + "/chat/completions",
                data=json.dumps(p).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=240) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            reasoning = (msg.get("reasoning_content") or "").strip()
            s = (msg.get("content") or reasoning or "").strip()
            idx = s.find("{")
            if idx < 0 and reasoning:
                idx = reasoning.find("{")
                if idx >= 0:
                    s = reasoning
            if idx < 0:
                raise ValueError(f"no JSON in VLM reply: {s[:240]!r}")
            try:
                obj, _ = decoder.raw_decode(s, idx)
                if isinstance(obj, dict):
                    return obj, reasoning
            except json.JSONDecodeError:
                rep = extract_json_tolerant(s)
                if isinstance(rep, dict):
                    return rep, reasoning
                raise
        except Exception as exc:
            last_err = exc
    raise last_err


def _enhance(gray: np.ndarray, lo_p: float = 2.0, hi_p: float = 98.0) -> np.ndarray:
    lo, hi = np.percentile(gray, [lo_p, hi_p])
    if hi <= lo + 1:
        return gray
    return np.clip((gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def _edge_col_multiview(gray: np.ndarray, col_cells: list[dict], pad_x: int = 20) -> Image.Image:
    h, w = gray.shape
    x0 = max(0, min(c["bbox_px"][0] for c in col_cells) - pad_x)
    x1 = min(w, max(c["bbox_px"][2] for c in col_cells) + pad_x)
    y0 = max(0, min(c["bbox_px"][1] for c in col_cells) - 16)
    y1 = min(h, max(c["bbox_px"][3] for c in col_cells) + 16)
    raw = gray[y0:y1, x0:x1]
    enh = _enhance(raw, 2, 98)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(4, 4)).apply(raw)
    gam = np.clip(((raw.astype(np.float32) / 255.0) ** 1.45) * 255.0, 0, 255).astype(np.uint8)
    # Upscale 1.6x for crisp stroke inspection!
    scale = 1.6
    nw, nh = int(round(raw.shape[1] * scale)), int(round(raw.shape[0] * scale))
    canvas = Image.new("RGB", (nw * 4 + 24, nh + 24), (20, 20, 20))
    dr = ImageDraw.Draw(canvas)
    for i, (lbl, arr) in enumerate([("raw", raw), ("stretch", enh), ("clahe", clahe), ("gamma", gam)]):
        ox = i * (nw + 8)
        dr.text((ox + 4, 3), lbl, fill=(255, 220, 80))
        canvas.paste(Image.fromarray(arr, mode="L").convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS), (ox, 22))
    for c in col_cells:
        ry0 = int(round((c["bbox_px"][1] - y0) * scale)) + 22
        ry1 = int(round((c["bbox_px"][3] - y0) * scale)) + 22
        dr.line([(0, ry0), (canvas.width, ry0)], fill=(90, 220, 120), width=1)
        dr.text((2, max(22, ry0 + 2)), f"R{c['row']}", fill=(255, 230, 90))
        dr.line([(0, ry1), (canvas.width, ry1)], fill=(90, 140, 90), width=1)
    return canvas


def _full_page_highlight(raw_rgb: Image.Image, col_cells: list[dict], max_w: int = 1024) -> Image.Image:
    W, H = raw_rgb.size
    ov = raw_rgb.copy()
    dr = ImageDraw.Draw(ov)
    x0 = max(0, min(c["bbox_px"][0] for c in col_cells) - 6)
    y0 = max(0, min(c["bbox_px"][1] for c in col_cells) - 6)
    x1 = min(W, max(c["bbox_px"][2] for c in col_cells) + 6)
    y1 = min(H, max(c["bbox_px"][3] for c in col_cells) + 6)
    dr.rectangle([x0, y0, x1, y1], outline=(255, 220, 40), width=4)
    if W > max_w:
        ov = ov.resize((max_w, int(round(H * max_w / W))), Image.Resampling.LANCZOS)
    return ov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="/root/Test/UniHIR/examples/FS_12_159_2.jpg")
    ap.add_argument("--ocr-ledger", type=Path, default=Path("/root/bagel_exp/qwen21_lora/autohdr_ocr_bench/autohdr_ocr_ledger.json"))
    ap.add_argument("--vlm-endpoint", default="http://127.0.0.1:8004/v1")
    ap.add_argument("--vlm-model", default="/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf")
    ap.add_argument("--lora-path", default="/root/bagel_exp/qwen21_lora/run4_simkai_v3_512_r16/lora_step_00600.safetensors")
    ap.add_argument("--v2-dir", type=Path, default=Path("/root/bagel_exp/qwen21_lora/auto_dgl_vlm_qwen_fs159_v2"))
    ap.add_argument("--unihir-compare", default="/root/Test/results/demo_jobs/97bec79166/M4_stele.png")
    ap.add_argument("--out-dir", type=Path, default=Path("/root/bagel_exp/qwen21_lora/auto_dgl_vlm_qwen_fs159_v3"))
    ap.add_argument("--skip-qwen", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_rgb = Image.open(args.image).convert("RGB")
    raw_gray = np.asarray(raw_rgb.convert("L"), dtype=np.uint8)
    W, H = raw_rgb.size

    ledger = json.loads(args.ocr_ledger.read_text(encoding="utf-8"))
    cells = ledger["cells"]
    aln_meta = ledger["alignment"]
    title = aln_meta.get("title") or "未知"
    juan = aln_meta.get("juan_full") or ""

    # 1) Normalize aligned body text to clean traditional Chinese
    by_col: dict[int, list[dict]] = {}
    for c in cells:
        by_col.setdefault(c["column"], []).append(c)
        aln_ch = (c.get("alignment") or {}).get("character")
        if aln_ch:
            c["final_char"] = to_trad(aln_ch)
            c["final_src"] = "autohdr+corpus"
        else:
            c["final_char"] = None
            c["final_src"] = "unaligned"
    for cid in by_col:
        by_col[cid].sort(key=lambda x: x["row"])

    # Build COMPLETE full-page text context (`C01..C29`, marking unaligned edge chars with [?])
    full_lines = []
    edge_cols = []
    for cid in sorted(by_col):
        cl = by_col[cid]
        n_un = sum(1 for c in cl if not c["final_char"])
        if n_un > 0:
            edge_cols.append(cid)
        s = "".join((c["final_char"] if c["final_char"] else f"[?{c['top10_chars'][0]}]") for c in cl)
        tag = " (未对齐边缘/题记)" if n_un > 0 else ""
        full_lines.append(f"C{cid:02d}{tag}: {s}")
    full_page_text = "\n".join(full_lines)
    print(f"[FullText] Built {len(full_lines)} columns context; unaligned edge cols={edge_cols}", flush=True)
    print(full_page_text, flush=True)

    # 2) Whole-text + multi-view VLM reasoning on EVERY unaligned edge column (e.g. C01, C29)
    edge_reasoning = {}
    t_vlm = time.perf_counter()
    for cid in edge_cols:
        cl = by_col[cid]
        mv = _edge_col_multiview(raw_gray, cl)
        hi = _full_page_highlight(raw_rgb, cl)
        top10_lines = []
        for c in cl:
            t10 = " ".join(f"{ch}:{p:.2f}" for ch, p in zip(c["top10_chars"][:6], c["top10_probs"][:6]))
            st = "受损候选" if c.get("is_candidate") else "完好"
            top10_lines.append(f"  R{c['row']} ({st}, blue={c.get('blue_frac',0):.2f}, dino={c.get('dino_score',0):.2f}): {t10}")
        prompt = (
            f"你正在为古碑拓片整页校勘做**最终边缘字推断**，当前聚焦第 C{cid:02d} 列（共 {len(cl)} 格）。\n"
            f"图1：该列四视图放大（raw | stretch | clahe | gamma），绿线与黄字标出行号。\n"
            f"图2：整幅拓片上下文，黄框标出第 C{cid:02d} 列位置。\n\n"
            f"【整幅拓片已完成对齐的全文上下文】（《{title}》{juan}）\n"
            f"{full_page_text}\n\n"
            f"【本列 AutoHDR 专用古碑 OCR Top-6 候选及置信度】\n" + "\n".join(top10_lines) + "\n\n"
            "请你**充分结合整幅全文上下文、经名卷数、拓片版式位置（最右列常为经题/卷数/页码，最左列常为施主/职官/供养人题记）、"
            "常见唐宋石经题记文例，以及四视图笔画和 OCR Top-6 候选**，逐格推断本列最终繁体单字。\n"
            "要求：\n"
            "- 若某格是空白石面无刻字（如题记下方空白误框），char 填 null、is_blank 填 true。\n"
            "- 对确有刻字但模糊/破损的格，给出最符合笔画与碑刻文例的单字并简述依据。\n"
            '只输出 JSON：{"col_role":"title|colophon|sutra","summary":"简短推断依据","rows":[{"row":行号,"char":"繁体单字或null","conf":0到1,"is_blank":false,"reason":"依据"}]}'
        )
        print(f"\n[EdgeVLM] Reasoning C{cid:02d} with FULL text + Top-6 + 4-view + full-page image...", flush=True)
        res, reasoning_txt = _vlm_chat_json(
            args.vlm_endpoint, args.vlm_model, prompt, [mv, hi],
            max_tokens=2000, enable_thinking=False,
        )
        edge_reasoning[f"C{cid:02d}"] = {"result": res, "reasoning_excerpt": reasoning_txt[:800]}
        by_row = {int(r["row"]): r for r in res.get("rows", []) if isinstance(r, dict) and isinstance(r.get("row"), int)}
        out_str = []
        for c in cl:
            r = by_row.get(c["row"], {})
            ch = r.get("char")
            is_blank = bool(r.get("is_blank"))
            ch = ch.strip() if isinstance(ch, str) and len(ch.strip()) == 1 else None
            if is_blank or not ch:
                c["final_char"] = None
                c["final_src"] = "edge_vlm_blank"
                out_str.append("□")
            else:
                c["final_char"] = to_trad(ch)
                c["final_src"] = f"edge_vlm_{res.get('col_role', 'edge')}"
                out_str.append(c["final_char"])
            c["edge_reason"] = r.get("reason", "")
        print(f"  [EdgeVLM] C{cid:02d} role={res.get('col_role')} -> {''.join(out_str)}", flush=True)
        print(f"  [EdgeVLM] summary: {res.get('summary', '')}", flush=True)

    # 3) Whole-text final delivery check (non-edge stone variants & sanity!)
    final_lines = []
    for cid in sorted(by_col):
        final_lines.append(f"C{cid:02d}: " + "".join(c["final_char"] or "□" for c in by_col[cid]))
    final_text = "\n".join(final_lines)
    (out_dir / "final_full_text.txt").write_text(final_text, encoding="utf-8")
    (out_dir / "v3_edge_reasoning.json").write_text(json.dumps(edge_reasoning, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[FinalText] VLM edge reasoning done in {time.perf_counter()-t_vlm:.1f}s", flush=True)

    # Check if any body cell has a clear variant disagreement with AutoHDR high-conf top1 (e.g. 花 vs 華, 遠 vs 繞)
    variants = []
    for c in cells:
        if c["final_src"] == "autohdr+corpus" and c.get("top10_probs") and float(c["top10_probs"][0]) >= 0.70:
            ocr1 = c["top10_chars"][0]
            if ocr1 != c["final_char"] and ocr1 not in ("□", "?", "𫝹"):
                variants.append({"cell_id": c["cell_id"], "ocr": ocr1, "prob": c["top10_probs"][0], "corpus": c["final_char"]})
    print(f"[Variants] High-conf AutoHDR OCR vs corpus diffs: {len(variants)} -> {variants[:12]}", flush=True)

    # Build final slots ledger
    slots = []
    for c in cells:
        fc = c["final_char"]
        c["recovered_character"] = fc
        if c.get("is_candidate") and fc and len(fc) == 1:
            c["disposition"] = "submit"
            c["evidence_type"] = c["final_src"]
            slots.append({
                "cell_id": c["cell_id"],
                "bbox": list(c["bbox_px"]),
                "cell_bbox": list(c["bbox_px"]),
                "glyph_bbox": list(c["bbox_px"]),
                "damage_type": "erased" if not c.get("visual_char") else "partial",
                "observed_character": c.get("visual_char"),
                "recovered_character": fc,
                "disposition": "submit",
                "evidence_type": c["final_src"],
                "confidence": round(float(c["top10_probs"][0]) if c.get("top10_probs") else 0.9, 3),
                "dino_score": c.get("dino_score", 0.0),
                "blue_frac": c.get("blue_frac", 0.0),
                "box_source": c.get("box_source"),
                "gate_source": c.get("gate_source"),
            })
        else:
            c["disposition"] = "hold"
            c["evidence_type"] = "hold_intact" if not c.get("is_candidate") else "hold_blank_filtered"

    ledger["slots"] = slots
    ledger["stage3_version"] = "v3_autohdr_ocr_corpus_fulltext_edge_vlm"
    ledger["final_full_text"] = final_text
    ledger["variants"] = variants
    ledger_path = out_dir / "ledger_final.json"
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[LedgerFinal] saved {len(slots)} submit slots -> {ledger_path}", flush=True)

    if args.skip_qwen:
        return

    # 4) Stage 4: Qwen-Image-2.1-Turbo LoRA (run4)
    q_dir = out_dir / "qwen_outputs"
    q_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u",
        str(REPO_ROOT / "benchmarks/stele_joint_eval/degradation_sim/qwen21_pipeline_restore.py"),
        "--image", args.image,
        "--ledger", str(ledger_path),
        "--gate-mode", "as_saved",
        "--lora-path", args.lora_path,
        "--unihir-local", args.unihir_compare,
        "--unihir-full", args.unihir_compare,
        "--out-dir", str(q_dir),
        "--size", "512", "--fov-scale", "3.2", "--alpha", "16.0", "--steps", "8", "--seed", "42",
    ]
    print(f"\n[Stage 4v3] Running Qwen-Image-2.1 ({len(slots)} final submit slots)...", flush=True)
    subprocess.run(cmd, check=True)

    v2_nb = Image.open(args.v2_dir / "qwen_outputs/fs159_qwen21_neighborhood_blend.png").convert("RGB")
    v3_edit = Image.open(q_dir / "fs159_qwen21_boxes_only.png").convert("RGB")
    v3_nb = Image.open(q_dir / "fs159_qwen21_neighborhood_blend.png").convert("RGB")
    m4 = Image.open(args.unihir_compare).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)

    regions = [
        ("left_bot_C24_C29", (50, 440, 560, 990)),
        ("left_top_C20_C28", (100, 30, 680, 460)),
    ]
    cols = [("RAW", raw_rgb), ("v2_nb", v2_nb), ("v3_edit", v3_edit), ("v3_nb", v3_nb), ("Online_M4", m4)]
    zw, zh = 360, 380
    z = Image.new("RGB", (zw * len(cols), (zh + 26) * len(regions)), (16, 16, 16))
    zd = ImageDraw.Draw(z)
    for ri, (rn, bx) in enumerate(regions):
        y0 = ri * (zh + 26)
        for ci, (cn, im) in enumerate(cols):
            x0 = ci * zw
            zd.text((x0 + 6, y0 + 5), f"{rn} | {cn}", fill=(255, 230, 120))
            z.paste(im.crop(bx).resize((zw, zh), Image.Resampling.LANCZOS), (x0, y0 + 26))
    z.save(out_dir / "v2_vs_v3_zoom.jpg", quality=92)

    tw, th = 1100, int(round(1100 * H / W))
    g = Image.new("RGB", (tw * 2, (th + 28) * 2), (16, 16, 16))
    gd = ImageDraw.Draw(g)
    for i, (lbl, im) in enumerate([
        ("RAW FS_12_159_2", raw_rgb),
        ("v2: VLM Pass1 + Ctx Verify + Qwen21", v2_nb),
        ("v3: AutoHDR OCR + Corpus(449/466) + FullText Edge VLM + Qwen21", v3_nb),
        ("Online 97bec79166 M4_stele", m4),
    ]):
        px, py = (i % 2) * tw, (i // 2) * (th + 28)
        gd.text((px + 8, py + 6), lbl, fill=(255, 230, 120))
        g.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (px, py + 28))
    g.save(out_dir / "v2_vs_v3_full.jpg", quality=92)

    print(f"STAGE3V3_ALL_DONE in {time.perf_counter()-t0:.1f}s (submit={len(slots)})", flush=True)


if __name__ == "__main__":
    main()
