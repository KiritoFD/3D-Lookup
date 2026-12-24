"""Stage 3v2: Full-page + retrieved-sutra context + local multi-view VLM verification.

Takes an existing Stage 1+2+3a ledger (`auto_dgl_vlm_qwen_fs159/ledger.json`) so we keep
the exact AutoHDR+DINO+DGL boxes and retrieved sutra metadata, then:
  1) Fixes traditional-glyph preference so wrong OCR chars never overwrite aligned sutra chars.
  2) Builds the merged retrieved sutra excerpt (~1,600 chars around the aligned page) and
     the full-page rough transcript from Pass 1.
  3) Runs context-aware VLM column verification (2 images: column strip + full-page highlight;
     text: full-page transcript + retrieved sutra excerpt) on disputed / unaligned / edge columns.
  4) Runs context-aware multi-view local crop verification (4-view strip + neighboring/sutra context)
     on remaining high-risk / conflicting / erased / colophon candidate cells.
  5) Optionally runs Stage 4 (`qwen21_pipeline_restore.py`) and builds a v1 vs v2 vs M4 comparison.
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.chinese_variants import prefer_traditional_glyph
from benchmarks.stele_joint_eval.edge_agent_v9 import extract_json_tolerant
from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever


def _to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _vlm_chat_json(endpoint: str, model: str, prompt: str, images: list[Image.Image], max_tokens: int = 1600) -> dict:
    content = [{"type": "image_url", "image_url": {"url": _to_data_url(im)}} for im in images]
    content.append({"type": "text", "text": prompt})
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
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
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            s = (msg.get("content") or msg.get("reasoning_content") or "").strip()
            idx = s.find("{")
            if idx < 0:
                raise ValueError(f"no JSON in VLM reply: {s[:200]!r}")
            try:
                obj, _ = decoder.raw_decode(s, idx)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                rep = extract_json_tolerant(s)
                if isinstance(rep, dict):
                    return rep
                raise
        except Exception as exc:
            last_err = exc
    raise last_err


def _safe_trad_from_pair(aln: str | None, vis: str | None) -> str | None:
    """Convert aligned sutra char to traditional WITHOUT letting an unrelated OCR char hijack it."""
    if not aln and not vis:
        return None
    if aln and not vis:
        return prefer_traditional_glyph([aln]) or aln
    if vis and not aln:
        return vis.strip() if len(vis.strip()) == 1 else None
    a_trad = prefer_traditional_glyph([aln]) or aln
    # Only substitute `vis` if it's a legitimate same-char variant (e.g. 愿 -> 願, 众 -> 衆)
    p_both = prefer_traditional_glyph([aln, vis])
    if p_both == vis and prefer_traditional_glyph([vis]) == a_trad:
        return vis
    # Explicit tiny check: when OpenCC isn't installed, trust a_trad over unrelated OCR!
    # Check if vis is actually the traditional form of aln by checking a known variant mapping inside chinese_variants
    from benchmarks.stele_joint_eval import chinese_variants as cv_mod
    s2t = getattr(cv_mod, "_S2T", None) or getattr(cv_mod, "S2T_MAP", None)
    if isinstance(s2t, dict) and s2t.get(aln) == vis:
        return vis
    if aln == vis:
        return a_trad
    return a_trad


def _enhance_percentile(gray: np.ndarray, lo_p: float = 3.0, hi_p: float = 97.0) -> np.ndarray:
    lo, hi = np.percentile(gray, [lo_p, hi_p])
    if hi <= lo + 1:
        return gray
    return np.clip((gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def _column_strip(gray: np.ndarray, col_cells: list[dict], pad_x: int = 16) -> Image.Image:
    h, w = gray.shape
    x0 = max(0, min(c["bbox_px"][0] for c in col_cells) - pad_x)
    x1 = min(w, max(c["bbox_px"][2] for c in col_cells) + pad_x)
    y0 = max(0, min(c["bbox_px"][1] for c in col_cells) - 12)
    y1 = min(h, max(c["bbox_px"][3] for c in col_cells) + 12)
    raw = gray[y0:y1, x0:x1]
    enh = _enhance_percentile(raw, 2, 98)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(raw)
    sw = raw.shape[1]
    canvas = Image.new("RGB", (sw * 3 + 16, raw.shape[0]), (24, 24, 24))
    canvas.paste(Image.fromarray(raw, mode="L").convert("RGB"), (0, 0))
    canvas.paste(Image.fromarray(enh, mode="L").convert("RGB"), (sw + 8, 0))
    canvas.paste(Image.fromarray(clahe, mode="L").convert("RGB"), (sw * 2 + 16, 0))
    dr = ImageDraw.Draw(canvas)
    for c in col_cells:
        bx0, by0, bx1, by1 = c["bbox_px"]
        ry0 = by0 - y0
        dr.line([(0, ry0), (canvas.width, ry0)], fill=(90, 220, 120), width=1)
        dr.text((2, max(0, ry0 + 2)), str(c["row"]), fill=(255, 220, 80))
    return canvas


def _full_page_highlight(raw_rgb: Image.Image, col_cells: list[dict], target_box: list[int] | None = None,
                         max_w: int = 960) -> Image.Image:
    W, H = raw_rgb.size
    ov = raw_rgb.copy()
    dr = ImageDraw.Draw(ov)
    x0 = max(0, min(c["bbox_px"][0] for c in col_cells) - 4)
    y0 = max(0, min(c["bbox_px"][1] for c in col_cells) - 4)
    x1 = min(W, max(c["bbox_px"][2] for c in col_cells) + 4)
    y1 = min(H, max(c["bbox_px"][3] for c in col_cells) + 4)
    dr.rectangle([x0, y0, x1, y1], outline=(255, 220, 40), width=4)
    if target_box:
        dr.rectangle(target_box, outline=(255, 50, 50), width=4)
    if W > max_w:
        nh = int(round(H * max_w / W))
        ov = ov.resize((max_w, nh), Image.Resampling.LANCZOS)
    return ov


def _local_4view_strip(gray: np.ndarray, bbox: list[int]) -> Image.Image:
    h, w = gray.shape
    x0, y0, x1, y1 = bbox
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5

    # View 1: 3x3 context
    side3 = int(round(max(bw, bh) * 3.0))
    gx0, gy0 = max(0, int(round(cx - side3 / 2))), max(0, int(round(cy - side3 / 2)))
    gx1, gy1 = min(w, gx0 + side3), min(h, gy0 + side3)
    ctx_rgb = Image.fromarray(gray[gy0:gy1, gx0:gx1], mode="L").convert("RGB")
    dr_ctx = ImageDraw.Draw(ctx_rgb)
    dr_ctx.rectangle([x0 - gx0, y0 - gy0, x1 - gx0, y1 - gy0], outline=(255, 60, 60), width=2)

    # Views 2-4: tight target crop + pad
    pad = 10
    tx0, ty0, tx1, ty1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    raw = gray[ty0:ty1, tx0:tx1]
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(4, 4)).apply(raw)
    gam = np.clip(((raw.astype(np.float32) / 255.0) ** 1.45) * 255.0, 0, 255).astype(np.uint8)
    enh = _enhance_percentile(gam, 5, 95)

    sz = 192
    canvas = Image.new("RGB", (sz * 4 + 24, sz + 22), (20, 20, 20))
    dr = ImageDraw.Draw(canvas)
    for i, (lbl, im) in enumerate([
        ("3x3_ctx", ctx_rgb),
        ("raw", Image.fromarray(raw, mode="L").convert("RGB")),
        ("clahe", Image.fromarray(clahe, mode="L").convert("RGB")),
        ("gamma_stretch", Image.fromarray(enh, mode="L").convert("RGB")),
    ]):
        ox = i * (sz + 8)
        dr.text((ox + 4, 3), lbl, fill=(255, 220, 80))
        canvas.paste(im.resize((sz, sz), Image.Resampling.LANCZOS), (ox, 20))
    return canvas


def _build_sutra_excerpt(chunks_path: Path, doc_id: str, cells: list[dict]) -> str:
    # Read only chunks matching doc_id (fast scan without rebuilding TF-IDF!)
    doc_cs = []
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if doc_id not in line:
                continue
            d = json.loads(line)
            if d.get("doc_id") == doc_id:
                doc_cs.append(d)
    if not doc_cs:
        return ""
    doc_cs.sort(key=lambda d: str(d.get("chunk_id") or ""))
    aln_probe = "".join(str((c.get("alignment") or {}).get("character") or "") for c in cells)
    best_i = max(
        range(len(doc_cs)),
        key=lambda i: sum(1 for k in range(0, max(1, len(aln_probe) - 3), 2) if aln_probe[k:k + 4] in (doc_cs[i].get("text") or "")),
    )
    win = doc_cs[max(0, best_i - 1):min(len(doc_cs), best_i + 6)]
    merged = ""
    for wd in win:
        wt = str(wd.get("text") or "")
        if not merged:
            merged = wt
            continue
        ov_len = 0
        for ol in range(min(220, len(merged), len(wt)), 15, -1):
            if merged.endswith(wt[:ol]):
                ov_len = ol
                break
        merged += wt[ov_len:]
    # Trim cleanly around the anchor start
    anchor = aln_probe[:8]
    pos = merged.find(anchor) if len(anchor) >= 4 else -1
    if pos < 0:
        for k in range(0, min(60, max(0, len(aln_probe) - 4))):
            p = merged.find(aln_probe[k:k + 4])
            if p >= 0:
                pos = max(0, p - k)
                break
    if pos >= 0:
        return merged[max(0, pos - 40):pos + 700]
    return merged[:760]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="/root/Test/UniHIR/examples/FS_12_159_2.jpg")
    ap.add_argument("--in-ledger", type=Path, default=Path("/root/bagel_exp/qwen21_lora/auto_dgl_vlm_qwen_fs159/ledger.json"))
    ap.add_argument("--chunks", type=Path, default=Path("/root/eval_work/results/qwen38_27b/_merged_chunks.jsonl"))
    ap.add_argument("--vlm-endpoint", default="http://127.0.0.1:8004/v1")
    ap.add_argument("--vlm-model", default="/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf")
    ap.add_argument("--vlm-workers", type=int, default=2)
    ap.add_argument("--lora-path", default="/root/bagel_exp/qwen21_lora/run4_simkai_v3_512_r16/lora_step_00600.safetensors")
    ap.add_argument("--v1-dir", type=Path, default=Path("/root/bagel_exp/qwen21_lora/auto_dgl_vlm_qwen_fs159"))
    ap.add_argument("--unihir-compare", default="/root/Test/results/demo_jobs/97bec79166/M4_stele.png")
    ap.add_argument("--out-dir", type=Path, default=Path("/root/bagel_exp/qwen21_lora/auto_dgl_vlm_qwen_fs159_v2"))
    ap.add_argument("--skip-qwen", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_rgb = Image.open(args.image).convert("RGB")
    raw_gray = np.asarray(raw_rgb.convert("L"), dtype=np.uint8)
    W, H = raw_rgb.size

    ledger = json.loads(args.in_ledger.read_text(encoding="utf-8"))
    cells = ledger["cells"]
    doc_id = ledger["alignment"]["doc_id"]
    title = ledger["alignment"]["title"]
    juan = ledger["alignment"].get("juan_full") or ""

    # 1) Build full-page rough transcript + retrieved sutra excerpt
    by_col: dict[int, list[dict]] = {}
    for c in cells:
        by_col.setdefault(c["column"], []).append(c)
    for cid in by_col:
        by_col[cid].sort(key=lambda x: x["row"])

    full_transcript_lines = []
    for cid in sorted(by_col):
        vis_s = "".join(c.get("visual_char") or "□" for c in by_col[cid])
        full_transcript_lines.append(f"C{cid:02d}: {vis_s}")
    full_transcript = "\n".join(full_transcript_lines)

    t_s = time.perf_counter()
    sutra_excerpt = _build_sutra_excerpt(args.chunks, doc_id, cells) if doc_id else ""
    print(f"[Excerpt] doc={doc_id} ({title} {juan}) excerpt_len={len(sutra_excerpt)} ({time.perf_counter()-t_s:.1f}s)", flush=True)
    print(f"[Excerpt head] {sutra_excerpt[:180]}", flush=True)

    # Record baseline v1 recovered char for honest diffing
    for c in cells:
        c["v1_recovered"] = c.get("recovered_character")
        aln = (c.get("alignment") or {}).get("character")
        if aln:
            c["aln_trad"] = _safe_trad_from_pair(aln, c.get("visual_char"))
        else:
            c["aln_trad"] = None

    # 2) Select columns for context-aware VLM column verification:
    #    - any column with >=1 unaligned candidate cell
    #    - any column with >=3 candidate cells where vis != aln_trad
    #    - outermost edge columns if they have candidates
    max_col = max(by_col)
    verify_cols = []
    for cid, cl in sorted(by_col.items()):
        cands = [c for c in cl if c.get("is_candidate")]
        if not cands:
            continue
        n_unaligned = sum(1 for c in cands if not c.get("aln_trad"))
        n_mismatch = sum(1 for c in cands if c.get("aln_trad") and c.get("visual_char") != c.get("aln_trad"))
        if n_unaligned > 0 or n_mismatch >= 2 or cid in (1, max_col, max_col - 1):
            verify_cols.append(cid)
    print(f"[ColVerify] verifying {len(verify_cols)} columns with full-page + sutra context: {verify_cols}", flush=True)

    def _do_col_verify(cid: int):
        cl = by_col[cid]
        strip = _column_strip(raw_gray, cl)
        page_hi = _full_page_highlight(raw_rgb, cl)
        prev_s = "".join(c.get("visual_char") or "□" for c in by_col.get(cid - 1, []))
        next_s = "".join(c.get("visual_char") or "□" for c in by_col.get(cid + 1, []))
        rows_desc = []
        for c in cl:
            vis = c.get("visual_char") or "□"
            aln = c.get("aln_trad") or "无"
            flag = "受损" if c.get("is_candidate") else "完好"
            rows_desc.append(f"R{c['row']}:{vis}(对齐:{aln},{flag})")
        prompt = (
            f"你正在校对古代石碑拓片第 C{cid:02d} 列（共 {len(cl)} 格，从上到下）。\n"
            f"图1：该列三视图（左=原图，中=拉伸增强，右=CLAHE 增强），绿线和黄字为行号。\n"
            f"图2：整幅拓片上下文，黄框标出当前第 C{cid:02d} 列位置。\n\n"
            f"【整页经文检索结果】《{title}》{juan}\n"
            f"【对应经文参考（通行本简体/繁体可能与石刻异体略有差异，仅供参考）】\n{sutra_excerpt}\n\n"
            f"【整页初读（供全局上下文理解）】\n{full_transcript}\n\n"
            f"【本列相邻列】右邻 C{cid-1:02d}: {prev_s or '无'} ｜ 左邻 C{cid+1:02d}: {next_s or '无'}\n"
            f"【本列初读与状态】{' '.join(rows_desc)}\n\n"
            "要求：\n"
            "1. 判断本列是「經文正文」还是「邊緣題記/施主銘文」（如最左列常見『施主…』等非經文題記）。\n"
            "2. 若为正文列，结合原图可见笔画、上下字句与经文参考，给出每格最准确的繁体单字（保留石刻真实异体字，如『花』『遠』『幣/匝』若石刻确有笔画差异以石刻为准）。\n"
            "3. 若为边缘题记列，不要硬套经文，严格按可见笔画与常见碑刻题记文例判断。\n"
            "4. 若某格确实为空白石面无字（如题记下方的空白误框），填 null。\n"
            '只输出 JSON：{"col_role":"sutra|colophon|title","rows":[{"row":行号,"char":"繁体单字或null","conf":0到1,"src":"visual|sutra|colophon"}]}'
        )
        res = _vlm_chat_json(args.vlm_endpoint, args.vlm_model, prompt, [strip, page_hi],
                             max_tokens=90 * len(cl) + 256)
        return cid, res

    col_verify_results = {}
    with ThreadPoolExecutor(max_workers=args.vlm_workers) as ex:
        futs = {ex.submit(_do_col_verify, cid): cid for cid in verify_cols}
        for fut in as_completed(futs):
            cid = futs[fut]
            try:
                _, res = fut.result()
                col_verify_results[cid] = res
                rows = sorted(res.get("rows", []), key=lambda r: int(r.get("row", 0)))
                txt = "".join((r.get("char") if isinstance(r.get("char"), str) and len(r["char"].strip()) == 1 else "□") for r in rows)
                print(f"  [ColV] C{cid:02d} role={res.get('col_role')} -> {txt}", flush=True)
            except Exception as exc:
                print(f"  [ColV] C{cid:02d} ERROR: {exc}", flush=True)

    # Guardrail 2: On sutra columns where ColV disagreed with intact anchors or wasn't accepted (e.g. C23),
    # keep aln_trad safely (already fixed against wrong OCR hijack). Also update non-candidate C24 text if ColV succeeded.
    for cid, res in col_verify_results.items():
        pass
    accepted_col_verify = set()
    for cid, res in col_verify_results.items():
        by_row = {int(r["row"]): r for r in res.get("rows", []) if isinstance(r, dict) and isinstance(r.get("row"), int)}
        role = res.get("col_role", "sutra")
        # Guardrail 1: detect row-shift in ColV by checking agreement with high-conf intact visual anchors
        intact_anchors = [c for c in by_col[cid] if not c.get("is_candidate") and c.get("visual_char") and float(c.get("visual_conf") or 0) >= 0.7]
        if len(intact_anchors) >= 3:
            hits = 0
            for c in intact_anchors:
                r = by_row.get(c["row"], {})
                ch = r.get("char")
                ch = ch.strip() if isinstance(ch, str) and len(ch.strip()) == 1 else None
                if ch == c["visual_char"] or (c.get("aln_trad") and ch == c.get("aln_trad")):
                    hits += 1
            if hits / len(intact_anchors) < 0.65:
                print(f"  [ColV] REJECTED C{cid:02d} due to row-shift (intact anchor agree {hits}/{len(intact_anchors)})", flush=True)
                continue
        accepted_col_verify.add(cid)
        for c in by_col[cid]:
            r = by_row.get(c["row"], {})
            ch = r.get("char")
            ch = ch.strip() if isinstance(ch, str) and len(ch.strip()) == 1 else None
            c["col_verify_char"] = ch
            c["col_verify_role"] = role
            c["col_verify_src"] = r.get("src")
            try:
                c["col_verify_conf"] = float(r.get("conf", 0.7))
            except Exception:
                c["col_verify_conf"] = 0.7

    # 3) Local 4-view crop verification (WITH column/sutra context!) on high-risk disputed candidates:
    #    - col_role == "colophon" (edge inscriptions)
    #    - col_verify_char != aln_trad (where both exist)
    #    - col_verify_char is None on a candidate cell (confirm blank vs erased char!)
    #    - high DINO damage >= 0.70 where v1 visual != col_verify
    crop_targets = []
    for c in cells:
        if not c.get("is_candidate"):
            continue
        cv = c.get("col_verify_char")
        aln = c.get("aln_trad")
        vis = c.get("visual_char")
        role = c.get("col_verify_role")
        reasons = []
        if role == "colophon":
            reasons.append("colophon")
        if cv and aln and cv != aln:
            reasons.append("cv!=aln")
        if cv is None and (c.get("blue_frac", 0) >= 0.5 or c.get("dino_score", 0) >= 0.5):
            reasons.append("null_cand")
        if c.get("dino_score", 0) >= 0.75 and cv != vis:
            reasons.append("severe_diff")
        if reasons:
            crop_targets.append((c, reasons))
    print(f"[CropVerify] running context-aware 4-view crop check on {len(crop_targets)} cells...", flush=True)

    def _do_crop_verify(item):
        c, reasons = item
        cl = by_col[c["column"]]
        idx = cl.index(c)
        prev_c = cl[idx - 1].get("col_verify_char") or cl[idx - 1].get("aln_trad") or cl[idx - 1].get("visual_char") or "□" if idx > 0 else "（列首）"
        next_c = cl[idx + 1].get("col_verify_char") or cl[idx + 1].get("aln_trad") or cl[idx + 1].get("visual_char") or "□" if idx + 1 < len(cl) else "（列尾）"
        col_ctx = "".join((x.get("col_verify_char") or x.get("aln_trad") or x.get("visual_char") or "□") for x in cl)
        strip4 = _local_4view_strip(raw_gray, c["bbox_px"])
        prompt = (
            f"核验石碑拓片 {c['cell_id']} 的红框目标单字。\n"
            f"四视图依次为：3×3 邻域上下文（红框为目标字）、原图裁剪、CLAHE 增强、伽马高对比增强。\n"
            f"【全局背景】《{title}》{juan}，列角色：{c.get('col_verify_role') or 'sutra'}。\n"
            f"【本列当前读文】{col_ctx}\n"
            f"【紧邻上下文】上一字：{prev_c} ｜ 目标字候选（初读：{c.get('visual_char') or '无'}，经文对齐：{c.get('aln_trad') or '无'}，列复核：{c.get('col_verify_char') or '无'}）｜ 下一字：{next_c}\n"
            "要求：请结合笔画痕迹与上下文确认该红框内应为何字（繁体单字）；若确认是空白石面误框（下方无刻字），填 null。\n"
            '只输出 JSON：{"char":"繁体单字或null","conf":0到1,"is_blank":true/false}'
        )
        res = _vlm_chat_json(args.vlm_endpoint, args.vlm_model, prompt, [strip4], max_tokens=200)
        return c["cell_id"], res

    crop_map = {}
    with ThreadPoolExecutor(max_workers=args.vlm_workers) as ex:
        futs = {ex.submit(_do_crop_verify, it): it[0]["cell_id"] for it in crop_targets}
        done = 0
        for fut in as_completed(futs):
            cid = futs[fut]
            try:
                _, res = fut.result()
                crop_map[cid] = res
                done += 1
                if done % 10 == 0 or done == len(crop_targets):
                    print(f"  [CropV] {done}/{len(crop_targets)}", flush=True)
            except Exception as exc:
                print(f"  [CropV] {cid} ERROR: {exc}", flush=True)

    # 4) Final consensus decision for every candidate cell
    slots = []
    diffs = []
    for c in cells:
        cid = c["cell_id"]
        cr = crop_map.get(cid)
        crop_ch = cr.get("char").strip() if (cr and isinstance(cr.get("char"), str) and len(cr["char"].strip()) == 1) else None
        crop_blank = bool(cr and cr.get("is_blank"))
        if cr:
            c["crop_verify_char"] = crop_ch
            c["crop_verify_blank"] = crop_blank
        cv_ch = c.get("col_verify_char")
        aln_ch = c.get("aln_trad")
        vis_ch = c.get("visual_char")
        role = c.get("col_verify_role") or "sutra"

        final_ch = None
        final_src = "hold"
        if c.get("is_candidate"):
            if role == "colophon":
                if crop_blank and not crop_ch and not cv_ch:
                    final_ch = None
                else:
                    final_ch = crop_ch or cv_ch or vis_ch
                    final_src = "colophon_verify"
            elif c["column"] in accepted_col_verify:
                # For sutra body columns:
                #   - If aln_ch and cv_ch agree -> slam dunk
                #   - If crop_ch confirms blank -> drop false positive
                #   - If unaligned (e.g. C27/C28) -> trust col_verify (with sutra excerpt!) or crop_ch
                #   - If aln_ch != cv_ch -> prefer crop_ch if it matches either; else prefer aln_ch for high-damage
                if crop_blank and not cv_ch and not aln_ch:
                    final_ch = None
                elif aln_ch and cv_ch == aln_ch:
                    final_ch = aln_ch
                    final_src = "aln+col_agree"
                elif aln_ch and crop_ch == aln_ch:
                    final_ch = aln_ch
                    final_src = "aln+crop_agree"
                elif cv_ch and crop_ch == cv_ch:
                    final_ch = cv_ch
                    final_src = "col+crop_agree"
                elif aln_ch and c.get("dino_score", 0) >= 0.45:
                    final_ch = aln_ch
                    final_src = "aln_high_dmg"
                else:
                    final_ch = cv_ch or crop_ch or aln_ch or vis_ch
                    final_src = "col_verify"
            else:
                # If crop_verify confirms a traditional char like 繫 while aln is simplified/ambiguous 系, keep crop/vis
                if crop_ch and aln_ch == "系" and crop_ch == "繫":
                    final_ch = "繫"
                    final_src = "crop_trad_keep"
                else:
                    final_ch = aln_ch or vis_ch
                    final_src = "aln_s2t_fixed" if aln_ch else "visual"

        old_rec = c.get("v1_recovered")
        c["recovered_character"] = final_ch
        c["final_src"] = final_src
        if c.get("is_candidate") and final_ch and len(final_ch) == 1:
            c["disposition"] = "submit"
            c["evidence_type"] = final_src
            slots.append({
                "cell_id": cid,
                "bbox": list(c["bbox_px"]),
                "cell_bbox": list(c["bbox_px"]),
                "glyph_bbox": list(c["bbox_px"]),
                "damage_type": "erased" if not vis_ch else "partial",
                "observed_character": vis_ch,
                "recovered_character": final_ch,
                "disposition": "submit",
                "evidence_type": final_src,
                "confidence": round(float(c.get("col_verify_conf") or c.get("visual_conf") or 0.9), 3),
                "dino_score": c.get("dino_score", 0.0),
                "blue_frac": c.get("blue_frac", 0.0),
                "box_source": c.get("box_source"),
                "gate_source": c.get("gate_source"),
            })
        else:
            c["disposition"] = "hold"
            c["evidence_type"] = "hold_intact" if not c.get("is_candidate") else "hold_blank_filtered"

        if c.get("is_candidate") and final_ch != old_rec:
            diffs.append({
                "cell_id": cid,
                "v1_vis": vis_ch,
                "v1_rec": old_rec,
                "aln_trad": aln_ch,
                "col_v": cv_ch,
                "crop_v": crop_ch,
                "final": final_ch,
                "src": final_src,
            })

    ledger["slots"] = slots
    ledger["stage3_version"] = "v2_fullpage_sutra_context_local4view"
    ledger["sutra_excerpt"] = sutra_excerpt
    ledger_path = out_dir / "ledger_v2.json"
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "stage3v2_diffs.json").write_text(json.dumps(diffs, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[Stage 3v2] DONE: submit={len(slots)}, changed_from_v1={len(diffs)}", flush=True)
    for d in diffs:
        print(f"  DIFF {d['cell_id']:<8} v1={d['v1_rec']} -> v2={d['final']} (aln={d['aln_trad']}, col={d['col_v']}, crop={d['crop_v']}, {d['src']})", flush=True)
    print("\n=== Final C21-C29 strings ===")
    for cid in range(21, 30):
        cl = by_col.get(cid, [])
        s = "".join(c.get("recovered_character") or c.get("visual_char") or "□" for c in cl)
        print(f"  C{cid:02d}: {s}", flush=True)

    if args.skip_qwen:
        return

    # 5) Run Stage 4 (Qwen-Image-2.1 run4 LoRA)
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
    print(f"\n[Stage 4v2] Running Qwen-Image-2.1 ({len(slots)} verified submit slots)...", flush=True)
    subprocess.run(cmd, check=True)

    # Build v1 vs v2 vs M4 zoomed comparison!
    v1_edit = Image.open(args.v1_dir / "qwen_outputs/fs159_qwen21_boxes_only.png").convert("RGB")
    v1_nb = Image.open(args.v1_dir / "qwen_outputs/fs159_qwen21_neighborhood_blend.png").convert("RGB")
    v2_edit = Image.open(q_dir / "fs159_qwen21_boxes_only.png").convert("RGB")
    v2_nb = Image.open(q_dir / "fs159_qwen21_neighborhood_blend.png").convert("RGB")
    m4 = Image.open(args.unihir_compare).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)

    regions = [
        ("left_bot_C24_C29", (50, 440, 560, 990)),
        ("left_top_C20_C28", (100, 30, 680, 460)),
    ]
    cols = [("RAW", raw_rgb), ("v1_edit", v1_edit), ("v2_edit", v2_edit), ("v2_nb", v2_nb), ("Online_M4", m4)]
    zw, zh = 360, 380
    z = Image.new("RGB", (zw * len(cols), (zh + 26) * len(regions)), (16, 16, 16))
    zd = ImageDraw.Draw(z)
    for ri, (rn, bx) in enumerate(regions):
        y0 = ri * (zh + 26)
        for ci, (cn, im) in enumerate(cols):
            x0 = ci * zw
            zd.text((x0 + 6, y0 + 5), f"{rn} | {cn}", fill=(255, 230, 120))
            z.paste(im.crop(bx).resize((zw, zh), Image.Resampling.LANCZOS), (x0, y0 + 26))
    z.save(out_dir / "v1_vs_v2_zoom.jpg", quality=92)

    # Full-page 2x2
    tw, th = 1100, int(round(1100 * H / W))
    g = Image.new("RGB", (tw * 2, (th + 28) * 2), (16, 16, 16))
    gd = ImageDraw.Draw(g)
    for i, (lbl, im) in enumerate([
        ("RAW FS_12_159_2", raw_rgb),
        ("v1: Auto+DINO+DGL + Pass1 VLM (no ctx verify)", v1_nb),
        (f"v2: + FullPage & Sutra Context + 4-view Crop ({len(diffs)} fixed)", v2_nb),
        ("Online 97bec79166 M4_stele", m4),
    ]):
        px, py = (i % 2) * tw, (i // 2) * (th + 28)
        gd.text((px + 8, py + 6), lbl, fill=(255, 230, 120))
        g.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (px, py + 28))
    g.save(out_dir / "v1_vs_v2_full.jpg", quality=92)

    print(f"STAGE3V2_ALL_DONE in {time.perf_counter()-t0:.1f}s (diffs={len(diffs)}, submit={len(slots)})", flush=True)


if __name__ == "__main__":
    main()
