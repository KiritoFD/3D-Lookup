"""Round-2 HSR integration: FULL-PAGE annotated image (training distribution).

Arms (FS159 C27+C28 region boxes, 24 boxes, 9 deliberately corrupted):
  A   native draft caption on full page (baseline, no tools)
  E2-text        : reflect on original full page + blue boxes, text-state loop x2
  E2-text-ev     : + retrieval evidence snippet in prompt
  E2-gen         : round2 image = pipeline_ar-regenerated full page + boxes
  E2-gen-ev      : gen + evidence
Forced 2 rounds in every arm (gen arms MUST regenerate even if round1 text unchanged).
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SVC = "http://127.0.0.1:6006"
import re

BOX_RE = re.compile(r"<\|box_start\|>(\d+),(\d+),(\d+),(\d+),([^<]+)<\|box_end\|>")


def svc_post(path, body, timeout=1200):
    req = urllib.request.Request(SVC + path, data=json.dumps(body).encode("utf-8"),
                                   headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def img_b64(im):
    import base64

    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def caption(im, prompt, max_length):
    t0 = time.perf_counter()
    out = svc_post("/api/caption", {"image_b64": img_b64(im), "prompt": prompt,
                                     "max_length": int(max_length), "do_sample": False, "temperature": 0.0})
    return str(out.get("text") or ""), float(out.get("wall_s") or (time.perf_counter() - t0))


def load_font(size):
    for fp in ("/root/Test/UniHIR/font/KaiXinSongA.ttf", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"):
        p = Path(fp)
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def annotate_full(base, boxes_px):
    """Blue boxes + chars on full page (mimic fusion_render)."""
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    for bb, ch in boxes_px:
        dr.rectangle(bb, fill=(30, 80, 220, 70), outline=(40, 110, 255, 255), width=3)
        if ch:
            fs = max(12, int(min(bb[2] - bb[0], bb[3] - bb[1]) * 0.75))
            f = load_font(fs)
            tb = dr.textbbox((0, 0), ch, font=f)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            dr.text((bb[0] + (bb[2] - bb[0] - tw) // 2 - tb[0],
                     bb[1] + (bb[3] - bb[1] - th) // 2 - tb[1]), ch, font=f, fill=(255, 255, 255, 255))
    out = base.convert("RGBA").copy()
    out.alpha_composite(ov)
    return out.convert("RGB")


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

HSR_FMT = """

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


def merge_state(state, text):
    """Parse HSR sections; also honor thought-style '没有发现破损字符预测错误' as no-correction signal."""
    if not text:
        return dict(state), "empty"
    if "经过检查，我没有发现需要修改的地方" in text:
        return dict(state), "no_change_declared"

    def section(name, nxts):
        if name not in text:
            return ""
        seg = text.split(name, 1)[1]
        for nn in nxts:
            if nn in seg:
                seg = seg.split(nn, 1)[0]
        return seg

    names = ["以下的破损字符预测错误", "以下的破损位置需要新增框", "以下的框需要删除", "以下框的位置有偏移"]
    out = dict(state)
    applied = []
    for m in BOX_RE.finditer(section(names[0], names[1:])):
        k = tuple(int(m.group(i)) for i in range(1, 5))
        c = (m.group(5) or "").strip()
        if c and k in out:
            out[k] = c
            applied.append(f"corr{k}={c}")
    for m in BOX_RE.finditer(section(names[1], names[2:])):
        k = tuple(int(m.group(i)) for i in range(1, 5))
        c = (m.group(5) or "").strip()
        if c:
            out[k] = c
            applied.append(f"add{k}={c}")
    for m in BOX_RE.finditer(section(names[2], names[3:])):
        k = tuple(int(m.group(i)) for i in range(1, 5))
        if k in out:
            del out[k]
            applied.append(f"del{k}")
    for m in BOX_RE.finditer(section(names[3], [])):
        k = tuple(int(m.group(i)) for i in range(1, 5))
        c = (m.group(5) or "").strip()
        if c:
            out[k] = c
            applied.append(f"pos{k}={c}")
    return out, (";".join(applied) if applied else "no_section_boxes_parsed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", required=True)
    ap.add_argument("--out-dir", default="/root/bagel_exp/e2")
    ap.add_argument("--skip-a", action="store_true", help="skip full-page native draft arm (already recorded)")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / "results.jsonl"

    def rec(row):
        row["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(rec_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False)[:500], flush=True)

    examples = json.loads(Path(args.examples).read_text(encoding="utf-8"))
    hsr = examples["hsr"]
    full = Image.open(hsr["image"]).convert("RGB")
    W, H = full.size

    # --- Arm A: full-page native draft baseline ---
    if not args.skip_a:
        try:
            text, wall = caption(full, "请对图中破损位置进行定位，并输出破损定位图。", 3072)
            err = None
        except Exception as exc:
            text, wall, err = "", 0.0, f"{type(exc).__name__}: {exc}"
        boxes = BOX_RE.findall(text or "")
        truth_boxes = examples["fullpage"][0]["truth_boxes"]
        matched = 0
        used = set()
        for bb in boxes:
            cx = (int(bb[0]) + int(bb[2])) / 2 / 1000 * W
            cy = (int(bb[1]) + int(bb[3])) / 2 / 1000 * H
            best_j, best_d = -1, 1e18
            for j, tb in enumerate(truth_boxes):
                if j in used:
                    continue
                d = (cx - 0.5 * (tb[0] + tb[2])) ** 2 + (cy - 0.5 * (tb[1] + tb[3])) ** 2
                if d < best_d:
                    best_d, best_j = d, j
            if best_j >= 0 and best_d < 60 ** 2 and (bb[4] or "").strip() == truth_boxes[best_j][4]:
                matched += 1
                used.add(best_j)
        rec({"task": "A_fullpage", "id": "FS159", "arm": "native_draft_caption_only",
             "n_boxes": len(boxes), "n_truth": len(truth_boxes), "matched_char": matched,
             "wall_s": wall, "error": err, "raw_head": text[:800], "raw_tail": text[-800:]})
        (out_dir / "A_native_draft.txt").write_text(text, encoding="utf-8")

    # --- E2 arms on region boxes, full-page annotated image ---
    # state in full-page 0-1000 coords
    def to1000(bb):
        return (int(round(bb[0] / W * 1000)), int(round(bb[1] / H * 1000)),
                int(round(bb[2] / W * 1000)), int(round(bb[3] / H * 1000)))

    init_state, truth_map = {}, {}
    for bb, init_ch, truth_ch in hsr["boxes"]:
        k = to1000(bb)
        init_state[k] = init_ch
        truth_map[k] = truth_ch

    def score(st):
        return sum(1 for k, tch in truth_map.items() if st.get(k) == tch) / max(1, len(truth_map))

    def state_to_px(st):
        out = []
        for (x1, y1, x2, y2), ch in sorted(st.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            out.append(([int(x1 / 1000 * W), int(y1 / 1000 * H), int(x2 / 1000 * W), int(y2 / 1000 * H)], ch))
        return out

    def box_text(st):
        return "".join(f"<|box_start|>{x1},{y1},{x2},{y2},{ch}<|box_end|>"
                       for (x1, y1, x2, y2), ch in sorted(st.items(), key=lambda kv: (kv[0][1], kv[0][0])))

    evidence = hsr.get("evidence") or ""
    for arm in ("text_only", "text_only_evidence", "gen_image", "gen_image_evidence"):
        st = dict(init_state)
        use_ev = arm.endswith("evidence")
        use_gen = arm.startswith("gen_image")
        gen_wall = 0.0
        base_img = full
        for rnd in (1, 2):
            if use_gen and rnd == 2:
                # regenerate full page from CURRENT state (all-page slots/static + region override)
                region_px = state_to_px(st)
                slots = []
                for bb0, ch0 in hsr["all_page_boxes"]:
                    cx0, cy0 = 0.5 * (bb0[0] + bb0[2]), 0.5 * (bb0[1] + bb0[3])
                    ch_use = ch0
                    for rbb, rch in region_px:
                        if abs(0.5 * (rbb[0] + rbb[2]) - cx0) < 40 and abs(0.5 * (rbb[1] + rbb[3]) - cy0) < 40:
                            ch_use = rch
                            break
                    slots.append({"cell_id": f"e2_{len(slots):03d}", "bbox": bb0, "cell_bbox": bb0,
                                  "glyph_bbox": bb0, "recovered_character": ch_use,
                                  "disposition": "submit", "evidence_type": "submit_visual_text"})
                try:
                    t0 = time.perf_counter()
                    import base64 as _b64

                    ar = svc_post("/api/pipeline_ar", {"image_b64": img_b64(full), "slots": slots,
                                                       "dgl_mask_b64": None, "edge_cols_bbox": [],
                                                       "steps": 30, "seed": 42, "max_size": 2048, "pitch": 53.5})
                    gen_wall += time.perf_counter() - t0
                    gen_full = Image.open(io.BytesIO(_b64.b64decode(ar["M0_b64"]))).convert("RGB")
                    if gen_full.size != full.size:
                        gen_full = gen_full.resize(full.size, Image.Resampling.LANCZOS)
                    base_img = gen_full
                    base_img.save(out_dir / f"E2_{arm}_gen_r2.png")
                except Exception as exc:
                    rec({"task": "E2_hsr", "arm": arm, "round": rnd, "error": f"gen_image failed: {exc}"})
                    base_img = full
            ann = annotate_full(base_img, state_to_px(st))
            ann.save(out_dir / f"E2_{arm}_r{rnd}_input.png")
            prompt = HSR_PROMPT_HEAD + box_text(st)
            if use_ev and evidence:
                prompt += f"\n\n外部检索证据（古籍数据库命中片段，仅供核对，方框为待定位置）：\n{evidence}"
            prompt += HSR_FMT
            try:
                text, wall = caption(ann, prompt, 2048)
                err = None
            except Exception as exc:
                text, wall, err = "", 0.0, f"{type(exc).__name__}: {exc}"
            before = score(st)
            st2, how = merge_state(st, text)
            after = score(st2)
            rec({"task": "E2_hsr", "arm": arm, "round": rnd, "score_before": round(before, 4),
                 "score_after": round(after, 4), "merge": how, "wall_s": wall,
                 "gen_wall_s": round(gen_wall, 2), "error": err, "raw": text[:2500]})
            st = st2
    print("DONE E2+A ->", rec_path, flush=True)


if __name__ == "__main__":
    main()
