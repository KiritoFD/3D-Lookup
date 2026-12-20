"""BAGEL (UniHIR HSR understanding expert) + our tools experiment.

Reuses the resident UniHIR model on GPU3 via POST /api/caption (caption_only)
and /api/pipeline_ar (image generation). NEVER touches GPU2 llama-server or
the CPU demo server (5000). All tool-side work (retrieval evidence, zoom
crops, box annotation, merge parsing) happens in this CPU client script.

Arms:
  A  native draft prompt on full page (caption_only, no DGL gen_image first)
  B  whole-column OCR: plain vs native-box vs plain+retrieval evidence
  C  single disputed-cell identification: plain crop / +candidates / +context
  D  swap-invariant L/R judge replication (BAGEL vs known Qwen27 results)
  E  HSR reflection loop on FS159 C27+C28 bottom-chalk region:
       E-text   : text-state only (redraw boxes on ORIGINAL crop each round)
       E-img    : image-state (regenerate via pipeline_ar each round, then reflect)
       each with / without retrieval evidence injection
Results are appended incrementally to results.jsonl so partials survive.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
SVC = "http://127.0.0.1:6006"
BOX_RE = re.compile(r"<\|box_start\|>(\d+),(\d+),(\d+),(\d+),([^<]+)<\|box_end\|>")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


def svc_post(path: str, body: dict, timeout: int = 900) -> dict:
    req = urllib.request.Request(
        SVC + path, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def img_b64(im: Image.Image) -> str:
    import base64

    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def bagel_caption(im: Image.Image, prompt: str, max_length: int = 512) -> tuple[str, float]:
    t0 = time.perf_counter()
    out = svc_post("/api/caption", {
        "image_b64": img_b64(im), "prompt": prompt,
        "max_length": int(max_length), "do_sample": False, "temperature": 0.0,
    }, timeout=1200)
    return str(out.get("text") or ""), float(out.get("wall_s") or (time.perf_counter() - t0))


def first_cjk(text: str) -> str | None:
    m = CJK_RE.search(text or "")
    return m.group(0) if m else None


def norm_char(s: str | None) -> str:
    if not s:
        return ""
    s = s.strip()
    return s[0] if s else ""


def char_ok(pred: str | None, truth: str | None) -> bool:
    if truth is None:
        return pred is None or pred == ""
    if not pred:
        return False
    # Traditional/simplified-insensitive-enough exact check after stripping punctuation
    p = CJK_RE.findall(pred)
    return bool(p) and p[0] == truth


class Recorder:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []

    def add(self, row: dict) -> None:
        row = dict(row)
        row.setdefault("ts", time.strftime("%Y-%m-%d %H:%M:%S"))
        self.rows.append(row)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False)[:400], flush=True)


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for fp in (
        "/root/Test/UniHIR/font/KaiXinSongA.ttf",
        str(REPO / "UniHIR" / "font" / "KaiXinSongA.ttf"),
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ):
        p = Path(fp)
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def annotate_region(
    base: Image.Image, crop_box: tuple[int, int, int, int],
    boxes_px: list[tuple[list[int], str]],
) -> Image.Image:
    """Draw blue boxes + chars (relative to crop) mimicking fusion_render annotated images."""
    crop = base.crop(crop_box).convert("RGB").copy()
    x0, y0, x1, y1 = crop_box
    ov = Image.new("RGBA", crop.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    for bb, ch in boxes_px:
        rx0, ry0, rx1, ry1 = bb[0] - x0, bb[1] - y0, bb[2] - x0, bb[3] - y0
        dr.rectangle([rx0, ry0, rx1, ry1], fill=(30, 80, 220, 70), outline=(40, 110, 255, 255), width=2)
        if ch:
            fs = max(10, int(min(rx1 - rx0, ry1 - ry0) * 0.8))
            f = load_font(fs)
            tb = dr.textbbox((0, 0), ch, font=f)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            dr.text(
                (rx0 + (rx1 - rx0 - tw) // 2 - tb[0], ry0 + (ry1 - ry0 - th) // 2 - tb[1]),
                ch, font=f, fill=(255, 255, 255, 255),
            )
    crop_rgba = crop.convert("RGBA")
    crop_rgba.alpha_composite(ov)
    return crop_rgba.convert("RGB")


def boxes_to_1000(boxes_px: list[tuple[list[int], str]], crop_box, img_w: int) -> str:
    x0, y0, x1, y1 = crop_box
    cw, chh = max(1, x1 - x0), max(1, y1 - y0)
    parts = []
    for bb, ch in boxes_px:
        nx1 = int(round((bb[0] - x0) / cw * 1000))
        ny1 = int(round((bb[1] - y0) / chh * 1000))
        nx2 = int(round((bb[2] - x0) / cw * 1000))
        ny2 = int(round((bb[3] - y0) / chh * 1000))
        parts.append(f"<|box_start|>{nx1},{ny1},{nx2},{ny2},{ch}<|box_end|>")
    return "".join(parts)


def parse_hsr_merge(state: dict[tuple[int, int, int, int], str], text: str) -> dict[tuple[int, int, int, int], str]:
    """Simplified replica of UniHIR merge_ocr_texts section handling (coords 0-1000 space)."""
    if "我没有发现" in text and "需要修改" in text:
        return dict(state)

    def section(name: str, nxt_names: list[str]) -> str:
        if name not in text:
            return ""
        seg = text.split(name, 1)[1]
        for nn in nxt_names:
            if nn in seg:
                seg = seg.split(nn, 1)[0]
        return seg

    names = ["以下的破损字符预测错误", "以下的破损位置需要新增框", "以下的框需要删除", "以下框的位置有偏移"]
    corr = {}
    for m in BOX_RE.finditer(section(names[0], names[1:])):
        c = norm_char(m.group(5))
        if c:
            corr[tuple(int(m.group(i)) for i in range(1, 5))] = c
    newb = {}
    for m in BOX_RE.finditer(section(names[1], names[2:])):
        c = norm_char(m.group(5))
        if c:
            newb[tuple(int(m.group(i)) for i in range(1, 5))] = c
    dels = [tuple(int(m.group(i)) for i in range(1, 5)) for m in BOX_RE.finditer(section(names[2], names[3:]))]
    poscorr = {}
    for m in BOX_RE.finditer(section(names[3], [])):
        c = norm_char(m.group(5))
        if c:
            poscorr[tuple(int(m.group(i)) for i in range(1, 5))] = c

    out = dict(state)
    # position offsets: keyed by NEW coord in original merge semantics; apply as replace-nearest is risky,
    # so treat offset entries as additions at new coords keeping char, and drop exact-old matches handled by parser upstream.
    for k, c in corr.items():
        if k in out:
            out[k] = c
    out.update(newb)
    for k in dels:
        out.pop(k, None)
    for k, c in poscorr.items():
        out[k] = c
    return out


def clean_sutra(raw: str) -> str:
    return "".join(ch for ch in raw if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf")


def find_window(clean: str, left_ctx: str, right_ctx: str, gap_len: int) -> str | None:
    """Find unique span left_ctx + [gap] + right_ctx in clean sutra; return masked window."""
    hits = []
    start = 0
    while True:
        i = clean.find(left_ctx, start)
        if i < 0:
            break
        j = i + len(left_ctx) + gap_len
        if clean[j:j + len(right_ctx)] == right_ctx:
            hits.append(i)
        start = i + 1
    if len(hits) != 1:
        return None
    i = hits[0]
    seg = clean[i:i + len(left_ctx) + gap_len + len(right_ctx)]
    return seg[:len(left_ctx)] + "□" * gap_len + seg[len(left_ctx) + gap_len:]


# ---------------------------------------------------------------------------
def padded_crop(im_full: Image.Image, bb: list[int], pad_ratio: float = 0.6, canvas: int = 640) -> Image.Image:
    x0, y0, x1, y1 = [int(v) for v in bb]
    px, py = int((x1 - x0) * pad_ratio), int((y1 - y0) * pad_ratio)
    cx0, cy0 = max(0, x0 - px), max(0, y0 - py)
    cx1, cy1 = min(im_full.width, x1 + px), min(im_full.height, y1 + py)
    crop = im_full.crop((cx0, cy0, cx1, cy1)).convert("RGB")
    dr = ImageDraw.Draw(crop)
    dr.rectangle([x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0], outline=(60, 245, 140), width=3)
    sc = canvas / max(1, max(crop.width, crop.height))
    return crop.resize((max(32, int(crop.width * sc)), max(32, int(crop.height * sc))), Image.Resampling.LANCZOS)


def task_cells(rec: Recorder, examples: dict, sutra_clean: str) -> None:
    """Single-cell identification arms (padded/enlarged crops, not tight crops)."""
    plain = "图中绿色方框内是一个繁体字格。请仔细观察框内真实雕刻笔画，只输出这一个字，不要输出其他内容。"
    native = "请对图中破损位置进行定位，并输出破损定位图。"
    for case in examples["cells"]:
        im = Image.open(case["image"]).convert("RGB")
        bb = case["bbox_px"]
        crop = padded_crop(im, bb)
        truth = case.get("truth")
        ctx = case.get("context")
        cands = case.get("candidates") or []
        arms = [
            ("plain", plain, crop, 64),
            ("native_box", native, crop, 1024),
        ]
        if cands:
            arms.append(("candidates", plain + f"\n候选字：{'、'.join(cands)}。请只输出候选字中正确的一个字。", crop, 64))
        if ctx:
            arms.append(("context", plain + f"\n它所在的经文上下文是：「{ctx}」（方框处就是要识别的字）。请只输出这一个字。", crop, 64))
            arms.append(("context_only_noimg", plain + f"\n它所在的经文上下文是：「{ctx}」（方框处就是要识别的字）。请只输出这一个字。", None, 64))
        for arm_name, prompt, pic, max_len in arms:
            if pic is None:
                # text-only ablation: still send a blank image (caption_only needs an image)
                pic = Image.new("RGB", (224, 224), (255, 255, 255))
            try:
                text, wall = bagel_caption(pic, prompt, max_length=max_len)
                err = None
            except Exception as exc:  # noqa: BLE001 - record and continue iterating
                text, wall, err = "", 0.0, f"{type(exc).__name__}: {exc}"
            pred = first_cjk(text)
            # box-format char if present takes precedence
            bm = BOX_RE.search(text or "")
            if bm:
                pred = norm_char(bm.group(5)) or pred
            rec.add({
                "task": "C_cell", "cell": case["cell_id"], "arm": arm_name, "truth": truth,
                "vis": case.get("vis"), "candidates": cands, "context": ctx,
                "correct": char_ok(pred, truth) if truth else (pred is None),
                "pred": pred, "wall_s": wall, "error": err, "raw": text[:500],
            })


def task_columns(rec: Recorder, examples: dict, sutra_clean: str) -> None:
    plain = "这是一列竖排繁体古籍文字。请按从上到下的顺序逐字转写，只输出转写结果，不要解释："
    native = "请对图中破损位置进行定位，并输出破损定位图。"
    for case in examples["columns"]:
        im = Image.open(case["image"]).convert("RGB")
        strip = im.crop(case["strip_px"])
        truth = case["truth"]
        arms = [("plain", plain, 512), ("native_box", native, 1024)]
        if case.get("evidence"):
            arms.append(("plain_evidence", plain + f"\n可参考的经文片段：「{case['evidence']}」（方框处为图中对应文字）。", 512))
        for arm_name, prompt, max_len in arms:
            try:
                text, wall = bagel_caption(strip, prompt, max_length=max_len)
                err = None
            except Exception as exc:  # noqa: BLE001
                text, wall, err = "", 0.0, f"{type(exc).__name__}: {exc}"
            bm = BOX_RE.findall(text or "")
            if bm and arm_name == "native_box":
                pred_text = "".join(norm_char(m[4]) for m in bm)
                # order boxes by y then x (column crop: single column)
                ordered = sorted(bm, key=lambda m: (int(m[1]), int(m[0])))
                pred_text = "".join(norm_char(m[4]) for m in ordered)
            else:
                pred_text = "".join(CJK_RE.findall(text or ""))
            n = max(len(truth), len(pred_text))
            acc = (sum(1 for a, b in zip(pred_text, truth) if a == b) / n) if n else 0.0
            rec.add({
                "task": "B_column", "col": case["id"], "arm": arm_name,
                "truth": truth, "pred": pred_text, "char_acc": round(acc, 4),
                "wall_s": wall, "error": err, "raw": text[:1200],
            })


def task_swap(rec: Recorder, examples: dict) -> None:
    for case in examples["swap"]:
        im = Image.open(case["image"]).convert("RGB")
        ba, bb = case["bbox_a"], case["bbox_b"]
        ch = case["ch"]
        pa = im.crop(ba).resize((max(64, int((ba[2] - ba[0]) * 2.8)), max(64, int((ba[3] - ba[1]) * 2.8))), Image.Resampling.LANCZOS)
        pb = im.crop(bb).resize((max(64, int((bb[2] - bb[0]) * 2.8)), max(64, int((bb[3] - bb[1]) * 2.8))), Image.Resampling.LANCZOS)

        def pair(p1, p2):
            out = Image.new("RGB", (p1.width + p2.width + 12, max(p1.height, p2.height) + 24), (20, 20, 20))
            d = ImageDraw.Draw(out)
            d.text((p1.width // 2 - 4, 4), "L", fill=(255, 220, 80))
            d.text((p1.width + 12 + p2.width // 2 - 4, 4), "R", fill=(255, 220, 80))
            out.paste(p1, (0, 24))
            out.paste(p2, (p1.width + 12, 24))
            return out

        prompts = {
            "json": f"左右两图 L 和 R 是同一拓片列相邻的两个字格。哪个字格更清晰地刻有繁体字「{ch}」？只输出JSON：{{\"choice\":\"L|R\"}}",
            "letter": f"左右两图 L 和 R 是同一拓片列相邻的两个字格。哪个字格更清晰地刻有繁体字「{ch}」？只输出字母 L 或 R。",
        }
        for pname, prompt in prompts.items():
            picks = []
            raws = []
            for p1, p2 in ((pa, pb), (pb, pa)):
                try:
                    text, wall = bagel_caption(pair(p1, p2), prompt, max_length=128)
                    err = None
                except Exception as exc:  # noqa: BLE001
                    text, wall, err = "", 0.0, str(exc)
                raws.append(text[:200])
                m = re.search(r"\b([LR])\b", text or "")
                picks.append(m.group(1) if m else "?")
            verdict = "A" if picks == ["L", "R"] else ("B" if picks == ["R", "L"] else f"BIAS({picks[0]},{picks[1]})")
            rec.add({
                "task": "D_swap", "pair": case["id"], "prompt": pname, "ch": ch,
                "expect": case.get("expect"), "picks": picks, "verdict": verdict, "raws": raws,
            })


HSR_PROMPT_HEAD = """请对当前页的破损检测结果进行精修。
已给定信息：
1. 破损检测图：在原图上叠加的当前模型预测破损蓝框。
2. 破损定位坐标和预测的字符：每个候选框的 <|box_start|>x1,y1,x2,y2,预测的破损字符<|box_end|>。

你的任务：
- 再次仔细"看图"，结合当前破损检测图、破损定位坐标和预测的字符，对检测结果进行全面精修。请重点完成以下工作：
1）观察破损检测图以及破损定位坐标，分析是否真正破损，若非破损字符，则需要把检测错误的框删除。
2）观察破损检测图以及破损定位坐标，在图像中存在明显破损但当前并没有其破损定位坐标，新增合适大小的框，并补充预测该处的破损字符。
3）观察破损检测图和利用OCR能力得到上下文内容，然后可以先预测这个片段出自于哪里，然后修正当前预测错误的破损字符。
4）观察破损检测图以及破损定位坐标，检查框的位置是否准确，如果框的位置有偏移，需要矫正框的位置。


破损定位坐标和预测的字符："""

HSR_FORMAT = """

请严格按以下格式输出，不要输出其它解释：
若无需修改，只输出：经过检查，我没有发现需要修改的地方。
否则按下列小节列出修改项：
以下的破损字符预测错误
（框格式 <|box_start|>x1,y1,x2,y2,字符<|box_end|>）

以下的破损位置需要新增框
（框格式 <|box_start|>x1,y1,x2,y2,字符<|box_end|>）

以下的框需要删除
（列出要删除的原框）

以下框的位置有偏移
（框格式 <|box_start|>x1,y1,x2,y2,字符<|box_end|>）"""


def task_hsr(rec: Recorder, examples: dict, sutra_clean: str, out_dir: Path) -> None:
    """FS159 C27+C28 region HSR loop: text-only vs regenerated-image rounds."""
    case = examples["hsr"]
    full = Image.open(case["image"]).convert("RGB")
    crop_box = tuple(case["crop_px"])
    state: dict[tuple[int, int, int, int], str] = {}
    truth_by_coord: dict[tuple[int, int, int, int], str] = {}
    for bb, init_ch, truth_ch in case["boxes"]:
        cw, chh = crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]
        key = (
            int(round((bb[0] - crop_box[0]) / cw * 1000)), int(round((bb[1] - crop_box[1]) / chh * 1000)),
            int(round((bb[2] - crop_box[0]) / cw * 1000)), int(round((bb[3] - crop_box[1]) / chh * 1000)),
        )
        state[key] = init_ch
        truth_by_coord[key] = truth_ch
    evidence = case.get("evidence") or ""

    def score(st: dict) -> float:
        ok = sum(1 for k, tch in truth_by_coord.items() if norm_char(st.get(k)) == tch)
        return ok / max(1, len(truth_by_coord))

    def state_boxes_px(st: dict) -> list[tuple[list[int], str]]:
        x0, y0, x1, y1 = crop_box
        cw, chh = x1 - x0, y1 - y0
        out = []
        for (nx1, ny1, nx2, ny2), ch in sorted(st.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            out.append(([int(x0 + nx1 / 1000 * cw), int(y0 + ny1 / 1000 * chh),
                          int(x0 + nx2 / 1000 * cw), int(y0 + ny2 / 1000 * chh)], ch))
        return out

    def box_list_text(st: dict) -> str:
        parts = []
        for (nx1, ny1, nx2, ny2), ch in sorted(st.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            parts.append(f"<|box_start|>{nx1},{ny1},{nx2},{ny2},{ch}<|box_end|>")
        return "".join(parts)

    for arm in ("text_only", "text_only_evidence", "gen_image", "gen_image_evidence"):
        st = dict(state)
        use_evidence = arm.endswith("evidence")
        use_gen = arm.startswith("gen_image")
        rounds = 2 if use_gen else 3
        gen_s = 0.0
        for rnd in range(1, rounds + 1):
            boxes_px = state_boxes_px(st)
            if use_gen and rnd > 1:
                # regenerate full-page image from CURRENT state via pipeline_ar, then crop
                # slots = static all-page boxes with region chars overridden by current state (nearest center)
                region_px = state_boxes_px(st)
                slots = []
                used_region = [False] * len(region_px)
                for bb0, ch0 in case["all_page_boxes"]:
                    cx0 = 0.5 * (bb0[0] + bb0[2]); cy0 = 0.5 * (bb0[1] + bb0[3])
                    ch_use = ch0
                    for ri, (rbb, rch) in enumerate(region_px):
                        rcx = 0.5 * (rbb[0] + rbb[2]); rcy = 0.5 * (rbb[1] + rbb[3])
                        if abs(rcx - cx0) < 40 and abs(rcy - cy0) < 40:
                            ch_use = rch
                            used_region[ri] = True
                            break
                    slots.append({
                        "cell_id": f"exp_{len(slots):03d}", "bbox": bb0, "cell_bbox": bb0, "glyph_bbox": bb0,
                        "recovered_character": ch_use, "disposition": "submit", "evidence_type": "submit_visual_text",
                    })
                try:
                    t0 = time.perf_counter()
                    ar = svc_post("/api/pipeline_ar", {
                        "image_b64": img_b64(full), "slots": slots, "dgl_mask_b64": None,
                        "edge_cols_bbox": [], "steps": 30, "seed": 42, "max_size": 2048, "pitch": 53.5,
                    }, timeout=1200)
                    gen_s += time.perf_counter() - t0
                    import base64 as _b64

                    gen_full = Image.open(io.BytesIO(_b64.b64decode(ar["M0_b64"]))).convert("RGB")
                    if gen_full.size != full.size:
                        gen_full = gen_full.resize(full.size, Image.Resampling.LANCZOS)
                    round_img = annotate_region(gen_full, crop_box, boxes_px)
                except Exception as exc:  # noqa: BLE001
                    rec.add({"task": "E_hsr", "arm": arm, "round": rnd, "error": f"gen_image failed: {exc}"})
                    round_img = annotate_region(full, crop_box, boxes_px)
            else:
                round_img = annotate_region(full, crop_box, boxes_px)
            round_img.save(out_dir / f"hsr_{arm}_r{rnd}_input.png")
            prompt = HSR_PROMPT_HEAD + box_list_text(st)
            if use_evidence and evidence:
                prompt += (
                    "\n\n外部检索证据（古籍数据库命中片段，仅供核对，方框为待定位置）："
                    f"\n{evidence}"
                )
            prompt += HSR_FORMAT
            try:
                text, wall = bagel_caption(round_img, prompt, max_length=1024)
                err = None
            except Exception as exc:  # noqa: BLE001
                text, wall, err = "", 0.0, f"{type(exc).__name__}: {exc}"
            before = score(st)
            st2 = parse_hsr_merge(st, text) if text else dict(st)
            after = score(st2)
            rec.add({
                "task": "E_hsr", "arm": arm, "round": rnd, "score_before": round(before, 4),
                "score_after": round(after, 4), "wall_s": wall, "gen_wall_s": round(gen_s, 2),
                "error": err, "raw": text[:1500],
                "state_text": box_list_text(st2)[:800],
            })
            if st2 == st:
                break
            st = st2


def task_fullpage(rec: Recorder, examples: dict) -> None:
    """Arm A: BAGEL native draft prompt on the whole page via caption_only (no DGL gen_image)."""
    for case in examples.get("fullpage", []):
        im = Image.open(case["image"]).convert("RGB")
        for arm_name, prompt, max_len in [
            ("native_draft", "请对图中破损位置进行定位，并输出破损定位图。", 3072),
        ]:
            try:
                text, wall = bagel_caption(im, prompt, max_length=max_len)
                err = None
            except Exception as exc:  # noqa: BLE001
                text, wall, err = "", 0.0, f"{type(exc).__name__}: {exc}"
            boxes = BOX_RE.findall(text or "")
            # SCORE vs truth boxes (page px) by nearest center in 0-1000 space
            W, H = im.size
            truth = case.get("truth_boxes") or []  # [[x1,y1,x2,y2,ch], ...] px
            matched = 0
            used = set()
            for bb in boxes:
                cx = (int(bb[0]) + int(bb[2])) / 2 / 1000 * W
                cy = (int(bb[1]) + int(bb[3])) / 2 / 1000 * H
                best_j, best_d = -1, 1e18
                for j, tb in enumerate(truth):
                    if j in used:
                        continue
                    tcx, tcy = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
                    d = (cx - tcx) ** 2 + (cy - tcy) ** 2
                    if d < best_d:
                        best_d, best_j = d, j
                if best_j >= 0 and best_d < 60 ** 2 and norm_char(bb[4]) == norm_char(truth[best_j][4]):
                    matched += 1
                    used.add(best_j)
            rec.add({
                "task": "A_fullpage", "id": case["id"], "arm": arm_name,
                "n_boxes": len(boxes), "n_truth": len(truth), "matched_char": matched,
                "wall_s": wall, "error": err, "raw_head": text[:600], "raw_tail": text[-600:],
            })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", required=True, help="JSON with cells/columns/swap/hsr cases")
    ap.add_argument("--sutra", default="/root/eval_work/data/guanfo_clean.txt")
    ap.add_argument("--out-dir", default="/root/bagel_exp")
    ap.add_argument("--tasks", default="C,B,D,E")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out_dir / "results.jsonl")
    examples = json.loads(Path(args.examples).read_text(encoding="utf-8"))
    sutra_clean = ""
    sp = Path(args.sutra)
    if sp.exists():
        sutra_clean = clean_sutra(sp.read_text(encoding="utf-8", errors="ignore"))
    tasks = {t.strip() for t in args.tasks.split(",") if t.strip()}
    print(f"tasks={tasks} sutra_chars={len(sutra_clean)}", flush=True)
    if "A" in tasks:
        task_fullpage(rec, examples)
    if "C" in tasks:
        task_cells(rec, examples, sutra_clean)
    if "B" in tasks:
        task_columns(rec, examples, sutra_clean)
    if "D" in tasks:
        task_swap(rec, examples)
    if "E" in tasks:
        task_hsr(rec, examples, sutra_clean, out_dir)
    print("DONE", len(rec.rows), "rows ->", rec.path, flush=True)


if __name__ == "__main__":
    main()
