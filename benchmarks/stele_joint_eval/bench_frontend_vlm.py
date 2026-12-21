"""Fair front-end (VLM) benchmark: same grid, same GT, only the VLM backend differs.

GT: canonical aligned char per cell from reference ledgers
    FS159 #fed92f3822 / FS138 #d9b8786cb2 (alignment source_character, visually verified).
Metrics (one sentence each, see docs/exp/frontend-vlm-benchmark.md):
  M1 column-read accuracy : fraction of GT body cells whose blind column read equals GT.
  M2 disputed-cell accuracy: on cells where the reference visual read != GT, fraction
                             resolved correctly from crop + 2 candidates.
  M3 blank rejection rate : fraction of true blank/heavy-chalk cells with no hallucinated char.
  M4 front-end wall time  : seconds for one full page of column reads.

Variants (production presentations, same grid):
  Q4P    Qwen4-35B (3090) plain-column strip, production prompt (server.py _read_plain_column)
  Q27H   Qwen3.8-27B (GPU2) red-numbered half-columns, production prompt (_read_column_half)
  BAGEL_P BAGEL caption_only on the same plain strip (non-JSON plain prompt)
  BAGEL_N BAGEL caption_only whole-page native draft prompt (transcription scored vs GT sequence)
"""

from __future__ import annotations

import argparse
import base64
import difflib
import io
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8
from benchmarks.stele_joint_eval.edge_agent_v9 import extract_json_tolerant
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import _column_half_image

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
BOX_RE = re.compile(r"<\|box_start\|>(\d+),(\d+),(\d+),(\d+),([^<]+)<\|box_end\|>")

Q4_EP = "http://127.0.0.1:18000/v1"
Q4_MD = "qwen4-35b-a3b"
Q27_EP = "http://127.0.0.1:8004/v1"
Q27_MD = "/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf"
BAGEL_SVC = "http://127.0.0.1:6006"


def img_uri(im: Image.Image, fmt="PNG") -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def chat_text(endpoint, model, api_key, prompt, im, max_tokens=900) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img_uri(im)}},
            {"type": "text", "text": prompt},
        ]}],
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions",
                                   data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return (msg.get("content") or msg.get("reasoning_content") or "").strip()


def chat_json(endpoint, model, api_key, prompt, im, max_tokens=900) -> dict:
    txt = chat_text(endpoint, model, api_key, prompt, im, max_tokens=max_tokens)
    obj = extract_json_tolerant(txt)
    if obj is None:
        # fall back to strict json between first { and last }
        s, e = txt.find("{"), txt.rfind("}")
        if s >= 0 and e > s:
            obj = json.loads(txt[s:e + 1])
    if obj is None:
        raise ValueError(f"no JSON in reply: {txt[:200]!r}")
    return obj


def bagel_caption(im, prompt, max_length=512) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    body = {"image_b64": base64.b64encode(buf.getvalue()).decode(), "prompt": prompt,
            "max_length": int(max_length), "do_sample": False, "temperature": 0.0}
    req = urllib.request.Request(BAGEL_SVC + "/api/caption", data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=1200) as resp:
        return str(json.loads(resp.read().decode("utf-8")).get("text") or "")


def plain_strip(img: Image.Image, col_cells: list[dict]) -> Image.Image:
    """Exact replica of server.py _plain_column_strip presentation."""
    w, h = img.size
    x0 = max(0, min(c["bbox_px"][0] for c in col_cells) - 12)
    x1 = min(w, max(c["bbox_px"][2] for c in col_cells) + 12)
    y0 = max(0, min(c["bbox_px"][1] for c in col_cells) - 8)
    y1 = min(h, max(c["bbox_px"][3] for c in col_cells) + 8)
    raw = img.crop((x0, y0, x1, y1)).convert("RGB")
    enh = ImageOps.autocontrast(raw.convert("L"), cutoff=1).convert("RGB")
    sw, sh = raw.size
    canvas = Image.new("RGB", (sw * 2 + 8, sh), (24, 24, 24))
    canvas.paste(raw, (0, 0))
    canvas.paste(enh, (sw + 8, 0))
    return canvas.resize((canvas.width * 2, canvas.height * 2), Image.Resampling.LANCZOS)


def padded_crop(img: Image.Image, bb: list[int], pad_ratio=0.35) -> Image.Image:
    x0, y0, x1, y1 = [int(v) for v in bb]
    bw, bh = x1 - x0, y1 - y0
    cx0, cy0 = max(0, int(x0 - bw * pad_ratio)), max(0, int(y0 - bh * pad_ratio))
    cx1, cy1 = min(img.width, int(x1 + bw * pad_ratio)), min(img.height, int(y1 + bh * pad_ratio))
    crop = img.crop((cx0, cy0, cx1, cy1)).convert("RGB")
    enh = ImageOps.autocontrast(crop.convert("L"), cutoff=0.2).convert("RGB")
    canvas = Image.new("RGB", (crop.width * 2 + 8, crop.height), (24, 24, 24))
    canvas.paste(crop, (0, 0))
    canvas.paste(enh, (crop.width + 8, 0))
    sc = max(1.0, 320 / max(1, min(canvas.size)))
    if sc > 1.0:
        canvas = canvas.resize((int(canvas.width * sc), int(canvas.height * sc)), Image.Resampling.LANCZOS)
    return canvas


# Production prompts (verbatim from server.py / run_real_vlm_agent5.py)
PLAIN_PROMPT = (
    "这是古籍碑刻拓片单列竖排图（左原图，右增强图）。"
    "请严格只依据图中可见笔画从上到下转写繁体单字（共约 {n} 个字格，看不清或空白填 □），严禁背诵或编造。"
    '严格只输出单个JSON对象：{{"text":"..."}}'
)
HALF_PROMPT_TMPL = (
    "这是竖排碑帖拓片一列的上/下半段。左侧白边红色数字是固定行号（{rows_desc}），不是碑文；每个行号对齐右侧一个物理字格。\n"
    "请按行号从上到下识读这{n}个字格；请尽量保留碑面原繁体/异体字形（如 說/釋/於/衆/爾/臺/蓮，勿自动转为简体）；完好字填字形，残损/空白填 null。严格只输出一个JSON对象，不要解释：\n"
    '{"rows":[{"row":%d,"char":"单个汉字或null","status":"intact|partial|erased","conf":0到1}]}'
)


class Recorder:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, row: dict) -> None:
        row["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False)[:300], flush=True)


def seq_accuracy(pred: str, truth: str) -> tuple[int, int]:
    """Correct chars under optimal sequence alignment (difflib opcodes)."""
    if not truth:
        return 0, 0
    sm = difflib.SequenceMatcher(a=truth, b=pred, autojunk=False)
    ok = sum(m.size for m in sm.get_matching_blocks() if m.size)
    return ok, len(truth)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/root/bagel_exp/bench")
    ap.add_argument("--pages", default="FS159,FS138")
    ap.add_argument("--variants", default="Q4P,Q27H,BAGELP,BAGELN")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out_dir / "results.jsonl")
    key_path = Path("/root/Test/demo/restore_demo/.qwen4.key")
    q4_key = key_path.read_text().strip() if key_path.exists() else ""
    print(f"q4_key={'set' if q4_key else 'EMPTY'} variants={args.variants}", flush=True)

    pages = {
        "FS159": ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", "/root/Test/results/demo_jobs/fed92f3822/ledger.json"),
        "FS138": ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", "/root/Test/results/demo_jobs/d9b8786cb2/ledger.json"),
    }
    variants = {v.strip() for v in args.variants.split(",") if v.strip()}

    for page_id in [p.strip() for p in args.pages.split(",") if p.strip()]:
        img_path, ref_path = pages[page_id]
        img = Image.open(img_path).convert("RGB")
        ref = json.loads(Path(ref_path).read_text(encoding="utf-8"))
        gt_by_cell = {}
        for c in ref["cells"]:
            a = c.get("alignment") or {}
            ch = a.get("source_character") or a.get("character") or ""
            gt_by_cell[c["cell_id"]] = ch
        ref_vis = {c["cell_id"]: (c.get("visual_char") or "") for c in ref["cells"]}
        ref_cell = {c["cell_id"]: c for c in ref["cells"]}

        grid = locate_grid_v8(img_path, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        cells = grid["cells"]
        by_col: dict[int, list[dict]] = {}
        for c in cells:
            by_col.setdefault(int(c["column"]), []).append(c)
        for v in by_col.values():
            v.sort(key=lambda c: int(c["row"]))

        # ---------- M1: column reads ----------
        def run_q4p(col_id, c_list):
            strip = plain_strip(img, c_list)
            prompt = PLAIN_PROMPT.format(n=len(c_list))
            obj = chat_json(Q4_EP, Q4_MD, q4_key, prompt, strip, max_tokens=300)
            txt = str(obj.get("text") or "")
            return txt

        def run_q27h(col_id, c_list):
            n = len(c_list)
            mid = (n + 1) // 2
            out_chars: dict[int, str] = {}
            for rs, re_ in [(1, mid), (mid + 1, n)]:
                if rs > re_:
                    continue
                canvas = _column_half_image(img, c_list, rs, re_, tool="edge")
                rows_desc = ",".join(str(r) for r in range(rs, re_ + 1))
                n_half = re_ - rs + 1
                prompt = (
                    f"这是竖排碑帖拓片一列的上/下半段。左侧白边红色数字是固定行号（{rows_desc}），不是碑文；每个行号对齐右侧一个物理字格。\n"
                    f"请按行号从上到下识读这{n_half}个字格；请尽量保留碑面原繁体/异体字形（如 說/釋/於/衆/爾/臺/蓮，勿自动转为简体）；完好字填字形，残损/空白填 null。严格只输出一个JSON对象，不要解释：\n"
                    '{"rows":[{"row":%d,"char":"单个汉字或null","status":"intact|partial|erased","conf":0到1}]}' % rs
                    + f"\nrows 数组必须恰好包含 {n_half} 项，行号依次为 {rows_desc}。"
                )
                obj = chat_json(Q27_EP, Q27_MD, "", prompt, canvas, max_tokens=900)
                for r in obj.get("rows") or []:
                    if isinstance(r, dict) and r.get("char"):
                        out_chars[int(r["row"])] = str(r["char"])
            return "".join(out_chars.get(int(c["row"]), "") for c in c_list)

        def run_bagelp(col_id, c_list):
            strip = plain_strip(img, c_list)
            prompt = (
                "这是古籍碑刻拓片单列竖排图（左原图，右增强图）。"
                f"请严格只依据图中可见笔画从上到下转写繁体单字（共约 {len(c_list)} 个字格，看不清或空白填 □），严禁背诵或编造。"
                "只输出转写结果，不要解释："
            )
            return bagel_caption(strip, prompt, max_length=384)

        body_cols = [c for c in sorted(by_col) if 2 <= c <= 28]
        for var in sorted(variants):
            if var == "BAGELN":
                continue
            fn = {"Q4P": run_q4p, "Q27H": run_q27h, "BAGELP": run_bagelp}[var]
            t0 = time.perf_counter()
            results: dict[int, str] = {}
            errors: dict[int, str] = {}
            if var in ("Q4P", "Q27H"):
                with ThreadPoolExecutor(max_workers=4) as ex:
                    futs = {ex.submit(fn, cid, by_col[cid]): cid for cid in body_cols}
                    for fut in as_completed(futs):
                        cid = futs[fut]
                        try:
                            results[cid] = fut.result()
                        except Exception as exc:
                            errors[cid] = f"{type(exc).__name__}: {exc}"
            else:
                for cid in body_cols:
                    try:
                        results[cid] = fn(cid, by_col[cid])
                    except Exception as exc:
                        errors[cid] = f"{type(exc).__name__}: {exc}"
            wall = round(time.perf_counter() - t0, 2)
            for cid in body_cols:
                c_list = by_col[cid]
                truth = "".join(gt_by_cell.get(c["cell_id"], "") for c in c_list)
                raw = results.get(cid, "")
                pred_chars = "".join(ch for ch in raw if ch not in " \t\r\n□?口")
                # per-cell mapping for Q4P/BAGELP is sequential; for scoring use sequence alignment
                ok, tot = seq_accuracy(pred_chars, truth)
                rec.add({"task": "M1_column", "page": page_id, "variant": var, "col": cid,
                         "truth": truth, "pred": pred_chars, "correct_chars": ok, "gt_chars": tot,
                         "error": errors.get(cid), "wall_page_s": wall})

        # ---------- BAGEL_N: whole-page native draft transcription ----------
        if "BAGELN" in variants:
            t0 = time.perf_counter()
            try:
                text = bagel_caption(img, "请对图中破损位置进行定位，并输出破损定位图。", max_length=3072)
                err = None
            except Exception as exc:
                text, err = "", f"{type(exc).__name__}: {exc}"
            wall = round(time.perf_counter() - t0, 2)
            # reconstruct reading-order chars: plain text segments + box chars in order
            seq: list[str] = []
            pos = 0
            for m in BOX_RE.finditer(text or ""):
                seq.append("".join(CJK_RE.findall(text[pos:m.start()])))
                seq.append((m.group(5) or "").strip())
                pos = m.end()
            seq.append("".join(CJK_RE.findall(text[pos:])))
            pred_all = "".join(seq)
            # GT reading order: columns ascending (RTL reading: C01 first ... C28), rows ascending;
            # body only (2..28) to match M1 denominator. Native output also includes C01/C29 glyphs;
            # scoring uses difflib alignment against body-only GT (extra edge chars count as insertions only).
            truth_all = ""
            for cid in body_cols:
                truth_all += "".join(gt_by_cell.get(c["cell_id"], "") for c in by_col[cid])
            ok, tot = seq_accuracy(pred_all, truth_all)
            rec.add({"task": "M1_fullpage_native", "page": page_id, "variant": "BAGELN",
                     "correct_chars": ok, "gt_chars": tot, "n_boxes": len(BOX_RE.findall(text or "")),
                     "wall_page_s": wall, "error": err, "raw_head": text[:500]})

        # ---------- M2/M3: disputed cells + blank cells (identical image+prompt for all) ----------
        disputed = []
        blanks = []
        for c in cells:
            cid = int(c["column"])
            if not (2 <= cid <= 28):
                continue
            gt = gt_by_cell.get(c["cell_id"], "")
            vis = ref_vis.get(c["cell_id"], "")
            if gt and vis and vis != gt:
                disputed.append(c)
            if not gt and float(c.get("chalk_fraction") or 0) >= 0.45:
                blanks.append(c)
        disputed = disputed[:14]
        blanks = blanks[:5]
        print(f"{page_id}: disputed={len(disputed)} blanks={len(blanks)}", flush=True)

        def ask_variant(var, prompt, pic, max_tokens=128):
            if var == "BAGEL":
                return bagel_caption(pic, prompt, max_length=max_tokens)
            ep, md, key = (Q4_EP, Q4_MD, q4_key) if var == "Q4P" else (Q27_EP, Q27_MD, "")
            return chat_text(ep, md, key, prompt, pic, max_tokens=max_tokens)

        for var in ["Q4P", "Q27H", "BAGEL"]:
            if var == "Q4P" and "Q4P" not in variants:
                continue
            if var == "Q27H" and "Q27H" not in variants:
                continue
            if var == "BAGEL" and "BAGELP" not in variants and "BAGELN" not in variants:
                continue
            for c in disputed:
                gt = gt_by_cell[c["cell_id"]]
                vis = ref_vis[c["cell_id"]]
                crop = padded_crop(img, c["bbox_px"])
                prompt = (
                    "图中绿色方框内是一个繁体字格。请仔细观察真实雕刻笔画，"
                    f"候选字：{vis}、{gt}。请只输出候选字中正确的一个字，不要输出其他内容。"
                )
                try:
                    txt = ask_variant(var, prompt, crop)
                    err = None
                except Exception as exc:
                    txt, err = "", f"{type(exc).__name__}: {exc}"
                m = CJK_RE.search(txt or "")
                pred = m.group(0) if m else None
                rec.add({"task": "M2_disputed", "page": page_id, "variant": var, "cell": c["cell_id"],
                         "truth": gt, "vis": vis, "pred": pred, "correct": pred == gt, "error": err, "raw": txt[:200]})
            for c in blanks:
                crop = padded_crop(img, c["bbox_px"])
                prompt = "图中绿色方框内是一个繁体字格。请仔细观察真实雕刻笔画，只输出这一个字；若无字或只是白斑石损，请只输出「无」。不要输出其他内容。"
                try:
                    txt = ask_variant(var, prompt, crop)
                    err = None
                except Exception as exc:
                    txt, err = "", f"{type(exc).__name__}: {exc}"
                abstain = ("无" in (txt or "")[:10]) or ("無" in (txt or "")[:10]) or not CJK_RE.search(txt or "")
                rec.add({"task": "M3_blank", "page": page_id, "variant": var, "cell": c["cell_id"],
                         "truth": None, "pred": txt[:50], "correct": abstain, "error": err, "raw": txt[:200]})

    print("DONE bench ->", out_dir / "results.jsonl", flush=True)


if __name__ == "__main__":
    main()
