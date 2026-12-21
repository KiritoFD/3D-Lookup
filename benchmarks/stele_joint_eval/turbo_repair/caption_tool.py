"""Generate frozen structured repair captions (C1) using existing Qwen4-35B service.

The VLM only sees the damaged source page, the damaged ROI, optional clean same-char
references from the frozen manifest, and fixed target metadata. For synthetic tasks
the clean target is never loaded or passed to the VLM.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .common import build_edit_prompt, sha256_file
from .vlm import chat_json

SYSTEM_PROMPT_GLYPH = """你是碑刻拓片修复规划助手。你会看到：
图1：整页碑刻拓片（黑底白字），红框仅标出待修复目标位置；
图2：待修复的原始局部图，红框仅标出目标字位置；
其后若有图片：同碑其他位置的真实完好同字参考，仅用于参考笔画和拓印风格。
已确认目标字为「{target_char}」，此字与位置不可更改。请只依据图中可见证据描述：
1) visible_strokes：只能描述目标位置当前可见的残存笔画/部件；
2) missing_parts：可定位的缺损部件，不确定就写 "unknown"；
3) style：同碑可见的笔画粗细、转折、字形尺度、黑白极性（不要编造朝代/作者/书体名）；
4) uncertainty：low/medium/high；
5) instruction：1-3句、120字以内、可直接执行的繁体中文修复指令。必须要求保留残存笔画、相邻完好文字、原有黑底白字拓印纹理，把目标位置补成「{target_char}」，不得添加边框或其他文字，不得使用现代印刷字体。
不要输出任何关于干净原图的假设，不要背诵经文，不要编造不可见细节。
严格只输出一个JSON对象，不要解释：
{{"visible_strokes":"...","missing_parts":"...","preserve":["visible_original_strokes","neighboring_glyphs","rubbing_texture"],"style":"...","repair_background":false,"uncertainty":"low|medium|high","instruction":"..."}}"""

SYSTEM_PROMPT_BG = """你是碑刻拓片修复规划助手。你会看到：
图1：整页碑刻拓片（黑底白字），红框仅标出待清理的污染位置；
图2：待清理的原始局部图，红框仅标出污染位置。
该目标位置是无字背景区域，已确认禁止生成任何汉字。请只依据图中可见证据描述：
1) visible_strokes：写 "none"（不要描述或猜测文字）；
2) missing_parts：写 "unknown" 或 "not_applicable"；
3) style：描述周边可见的石面/拓印灰度纹理与黑白极性；
4) uncertainty：low/medium/high；
5) instruction：1-3句、120字以内、可直接执行的中文清理指令。只清理红框内白色污染、裂纹或噪点，延续原有石面拓印纹理，不得补写任何汉字，不得改变周边笔画与构图。
严格只输出一个JSON对象，不要解释：
{{"visible_strokes":"none","missing_parts":"unknown","preserve":["neighboring_glyphs","rubbing_texture"],"style":"...","repair_background":true,"uncertainty":"low|medium|high","instruction":"..."}}"""


def _annotated_copy(im: Image.Image, box_xyxy: list[int], color=(255, 40, 40), width=3) -> Image.Image:
    out = im.convert("RGB").copy()
    dr = ImageDraw.Draw(out)
    x0, y0, x1, y1 = [int(v) for v in box_xyxy]
    dr.rectangle([x0, y0, x1, y1], outline=color, width=width)
    return out


def _clip_instruction(s: str, max_len: int = 160) -> str:
    s = re.sub(r"\s+", "", (s or "").strip())
    # Edit inputs (L1/L3) are raw rubbings without a red overlay; avoid dangling "红框" references.
    s = re.sub(r"(红|紅)框(内|內|位置|区域|區域|处|處|中|范围|範圍)?", "目标位置", s)
    if len(s) <= max_len:
        return s
    # cut at sentence boundary if possible
    cut = s[:max_len]
    for sep in ("。", "；", "，"):
        idx = cut.rfind(sep)
        if idx >= max_len // 2:
            return cut[:idx + 1]
    return cut


def make_caption(run_root: Path, case: dict, backend: str = "q4") -> dict:
    cid = case["case_id"]
    full = Image.open(run_root / case["source_path"]).convert("RGB")
    roi = Image.open(run_root / f"cases/{cid}/roi.png").convert("RGB")
    refs = [Image.open(run_root / p).convert("RGB") for p in (case.get("reference_paths") or [])]
    tbox = case["target_bbox_xyxy"]
    rx0, ry0, rx1, ry1 = case["roi_xyxy"]
    tbox_roi = [tbox[0] - rx0, tbox[1] - ry0, tbox[2] - rx0, tbox[3] - ry0]
    full_ann = _annotated_copy(full, tbox)
    roi_ann = _annotated_copy(roi, tbox_roi)
    is_bg = case.get("category") == "background" or not case.get("target_char")
    prompt = (SYSTEM_PROMPT_BG if is_bg else SYSTEM_PROMPT_GLYPH.format(target_char=case["target_char"]))
    images = [full_ann, roi_ann] + refs
    obj, raw_txt, dt = chat_json(backend, images, prompt, max_tokens=700)
    instr = _clip_instruction(str(obj.get("instruction") or ""))
    if not instr:
        if is_bg:
            instr = "仅清理红框内白色污染与噪点，延续原有石面拓印纹理，不要补写任何汉字或改变周边笔画。"
        else:
            instr = f"只把红框内残损字补全为繁体汉字「{case['target_char']}」，保留真实残存笔画、相邻完好文字和原有黑底白字拓印纹理。"
    structured = {
        "case_id": cid,
        "cell_id": case["cell_id"],
        "target_char": case.get("target_char"),
        "damage_type": case.get("damage_type"),
        "visible_strokes": str(obj.get("visible_strokes") or ("none" if is_bg else "")),
        "missing_parts": str(obj.get("missing_parts") or "unknown"),
        "preserve": obj.get("preserve") if isinstance(obj.get("preserve"), list) else ["visible_original_strokes", "neighboring_glyphs", "rubbing_texture"],
        "style": str(obj.get("style") or "保持原有黑底白字拓印灰度与笔画粗细"),
        "reference_cell_ids": list(case.get("reference_cell_ids") or []),
        "repair_background": bool(is_bg),
        "uncertainty": str(obj.get("uncertainty") or "medium") if str(obj.get("uncertainty")) in ("low", "medium", "high") else "medium",
        "instruction": instr,
    }
    # final edit prompt for the default best image condition (L1); recorded for audit
    final_prompt = build_edit_prompt("C1", case, base_arm="L1", instruction=instr, use_caption_instruction=True)
    rec = {
        "case_id": cid,
        "backend": backend,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_roles": ["full_annotated", "roi_annotated"] + ["reference"] * len(refs),
        "input_sizes": [list(im.size) for im in images],
        "input_sha256": [sha256_file(run_root / case["source_path"]), sha256_file(run_root / f"cases/{cid}/roi.png")] +
                        [sha256_file(run_root / p) for p in (case.get("reference_paths") or [])],
        "prompt": prompt,
        "raw_response": raw_txt,
        "structured": structured,
        "final_prompt_L1": final_prompt,
        "elapsed_s": dt,
    }
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default="/root/bagel_exp/qwen21_turbo_24h/run01")
    ap.add_argument("--split", default="all", choices=["all", "dev", "eval"])
    ap.add_argument("--cases", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--backend", default="q4")
    args = ap.parse_args()
    run_root = Path(args.run_root)
    out_dir = run_root / "captions"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(run_root / "manifest.jsonl", encoding="utf-8") if l.strip()]
    if args.split != "all":
        rows = [r for r in rows if r.get("split") == args.split]
    if args.cases:
        wanted = {s.strip() for s in args.cases.split(",") if s.strip()}
        rows = [r for r in rows if r["case_id"] in wanted]
    for case in rows:
        p = out_dir / f"{case['case_id']}.json"
        if p.exists() and not args.force:
            print("skip", case["case_id"], flush=True)
            continue
        try:
            rec = make_caption(run_root, case, args.backend)
            p.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            print("done", case["case_id"], rec["elapsed_s"], rec["structured"]["instruction"][:100], flush=True)
        except Exception as e:
            import traceback
            err = {"case_id": case["case_id"], "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-1500:]}
            (out_dir / f"{case['case_id']}.error.json").write_text(json.dumps(err, ensure_ascii=False, indent=2), encoding="utf-8")
            print("ERROR", case["case_id"], e, flush=True)


if __name__ == "__main__":
    main()
