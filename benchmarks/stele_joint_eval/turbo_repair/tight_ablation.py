"""Tight-ROI + inverted-input + direct-write ablation (no full page, no glyph references).

Prompt follows the user-requested recipe: give only the local inverted ROI (white bg,
black glyph), tell the model the target character, ask it to remove black dirt/damage
and write that character; then invert the output back before mask compositing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .common import box_1000, compose_roi_to_full, load_font, sha256_file
from .judge import auto_metrics, judge_output, overall_success
from .run_turbo import MODEL_DIR, model_revision, run_turbo_job, save_job_result


def build_tight_prompt(case: dict, size: int, bold: bool = False) -> str:
    tbox = case["target_bbox_xyxy"]
    rx0, ry0, rx1, ry1 = case["roi_xyxy"]
    rb = box_1000([tbox[0] - rx0, tbox[1] - ry0, tbox[2] - rx0, tbox[3] - ry0], (size, size))
    is_bg = case.get("category") == "background" or not case.get("target_char")
    if is_bg:
        if bold:
            return (
                "这是一张碑刻拓片的局部反色图（白底黑字）。"
                f"请大胆清理并整块重写图1坐标 [{rb[0]},{rb[1]},{rb[2]},{rb[3]}]（归一化 0-1000）的区域："
                "把该区域内所有黑色脏污、裂纹、噪点和残损痕迹彻底去掉，重写成自然连续的白底黑字石面拓印纹理；"
                "不要写任何汉字或笔画，周围原有文字不要动。输出与图1相同构图的图像。"
            )
        return (
            "这是一张碑刻拓片的局部反色图（白底黑字）。"
            f"目标位置（图1坐标 [{rb[0]},{rb[1]},{rb[2]},{rb[3]}]，归一化 0-1000）是无字背景。"
            "请清除该处的黑色脏污、裂纹和噪点，恢复与周边连续的白底黑字石面拓印纹理；"
            "不要写任何汉字或笔画，不要改动周围原有文字。输出与图1相同构图的图像。"
        )
    ch = case["target_char"]
    if bold:
        return (
            "这是一张碑刻拓片的局部反色图（白底黑字）。"
            f"请大胆重写图1坐标 [{rb[0]},{rb[1]},{rb[2]},{rb[3]}]（归一化 0-1000）的整块区域："
            f"先把该区域里的黑色脏污、残损旧笔画和噪点全部清洗掉，不要保留残损痕迹，"
            f"再在该位置清晰写出一个完整、笔画有力的繁体汉字「{ch}」，字形占满目标字格；"
            "保持周围原有文字、笔画粗细和石面拓印质感不变，白底黑字，不要添加边框。"
            "输出与图1相同构图的图像。"
        )
    return (
        "这是一张碑刻拓片的局部反色图（白底黑字）。"
        f"目标位置（图1坐标 [{rb[0]},{rb[1]},{rb[2]},{rb[3]}]，归一化 0-1000）的残损字应为繁体汉字「{ch}」。"
        f"请清除该处的黑色脏污、残损痕迹和多余笔画，并在该位置清晰写出繁体汉字「{ch}」；"
        "保留周围原有文字、笔画粗细和石面拓印纹理，保持白底黑字风格，不要添加边框。"
        "输出与图1相同构图的图像。"
    )


def build_tight_cases(run_root: Path, out_root: Path, cases: list[str], size: int, bold: bool = False) -> list[dict]:
    manifest = {json.loads(l)["case_id"]: json.loads(l) for l in open(run_root / "manifest.jsonl", encoding="utf-8") if l.strip()}
    tight_rows = []
    for cid in cases:
        orig = manifest[cid]
        src_full = Image.open(run_root / orig["source_path"]).convert("RGB")
        W, H = src_full.size
        tbox = [int(v) for v in orig["target_bbox_xyxy"]]
        cx, cy = (tbox[0] + tbox[2]) // 2, (tbox[1] + tbox[3]) // 2
        rx0 = max(0, min(W - size, cx - size // 2))
        ry0 = max(0, min(H - size, cy - size // 2))
        rx1, ry1 = rx0 + size, ry0 + size
        orx0, ory0, orx1, ory1 = [int(v) for v in orig["roi_xyxy"]]
        dx, dy = rx0 - orx0, ry0 - ory0
        assert 0 <= dx and 0 <= dy and dx + size <= (orx1 - orx0) and dy + size <= (ory1 - ory0), (cid, "tight ROI not inside manifest ROI")
        mask = np.asarray(Image.open(run_root / orig["edit_mask_path"]).convert("L"))[dy:dy + size, dx:dx + size]
        protect = np.asarray(Image.open(run_root / orig["protect_mask_path"]).convert("L"))[dy:dy + size, dx:dx + size]
        if bold:
            # Direct whole-cell overwrite: remove residual-ink holes inside the target block;
            # only neighbor glyph cells / outer paper outside the target block stay protected.
            tx0, ty0, tx1, ty1 = tbox[0] - rx0, tbox[1] - ry0, tbox[2] - rx0, tbox[3] - ry0
            target_block = np.zeros((size, size), dtype=bool)
            pad_b = 6
            target_block[max(0, ty0 - pad_b):min(size, ty1 + pad_b), max(0, tx0 - pad_b):min(size, tx1 + pad_b)] = True
            protect_b = (protect > 0) & ~target_block
            mask_b = target_block & ~protect_b
            mask = (mask_b.astype(np.uint8) * 255)
            protect = (protect_b.astype(np.uint8) * 255)
        tight_cid = f"{cid}_tight{size}" + ("_bold" if bold else "")
        cdir = out_root / "cases" / tight_cid
        cdir.mkdir(parents=True, exist_ok=True)
        roi = src_full.crop((rx0, ry0, rx1, ry1))
        roi.save(cdir / "roi.png")
        roi.save(cdir / "roi_clean.png")
        Image.fromarray(mask, mode="L").save(cdir / "mask.png")
        Image.fromarray(protect, mode="L").save(cdir / "protect.png")
        row = dict(orig)
        row.update({
            "case_id": tight_cid, "orig_case_id": cid,
            "source_path": orig["source_path"],
            "roi_xyxy": [rx0, ry0, rx1, ry1],
            "edit_mask_path": f"cases/{tight_cid}/mask.png",
            "protect_mask_path": f"cases/{tight_cid}/protect.png",
            "reference_cell_ids": [], "reference_paths": [],
            "tight_roi_size": size,
        })
        tight_rows.append(row)
    return tight_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default="/root/bagel_exp/qwen21_turbo_24h/run01")
    ap.add_argument("--cases", default="dev_partial_1,dev_partial_2,dev_severe_1,dev_severe_2,eval_partial_1,eval_severe_1")
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--out-res", type=int, default=512)
    ap.add_argument("--arm", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bold", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()
    run_root = Path(args.run_root)
    cases = [s.strip() for s in args.cases.split(",") if s.strip()]
    if not args.arm:
        args.arm = "L0_bold" if args.bold else "L0_tight"
    rows = build_tight_cases(run_root, run_root, cases, args.size, bold=args.bold)
    # write tight manifest (merge by case_id)
    mp = run_root / "tight_manifest.jsonl"
    existing = {}
    if mp.exists():
        for l in open(mp, encoding="utf-8"):
            if l.strip():
                r = json.loads(l); existing[r["case_id"]] = r
    for r in rows:
        existing[r["case_id"]] = r
    with open(mp, "w", encoding="utf-8") as f:
        for r in existing.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    import torch
    from diffusers import QwenImage21Pipeline
    pipe = QwenImage21Pipeline.from_pretrained(MODEL_DIR, dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()
    for row in rows:
        cid = row["case_id"]
        out_dir = run_root / "outputs" / cid / args.arm / str(args.seed)
        if (out_dir / "metrics.json").exists() and not args.force:
            print("skip existing", cid, flush=True)
            continue
        prompt = build_tight_prompt(row, args.size, bold=args.bold)
        try:
            res = run_turbo_job(pipe, run_root, row, "L0", args.seed, None, force_prompt=prompt,
                                out_arm=args.arm, roi_size=args.out_res, full_res=args.out_res,
                                invert_io=True, prompt_style="direct_tight",
                                feather=0 if args.overwrite else 4,
                                apply_tone_match=not args.overwrite)
            m = save_job_result(run_root, row, args.arm, args.seed, res, None,
                                extra_meta={"orig_case_id": row["orig_case_id"], "tight_roi_size": args.size,
                                            "tight_out_res": args.out_res, "no_full_page": True, "no_reference": True,
                                            "bold_rewrite": bool(args.bold), "direct_overwrite": bool(args.overwrite)})
            print(f"done {cid} status={m['status']} time={m['time_s']}s prompt={prompt[:80]}", flush=True)
        except Exception as e:
            import traceback
            print("ERROR", cid, type(e).__name__, e, traceback.format_exc()[-500:], flush=True)
    if args.judge:
        for row in rows:
            cid = row["case_id"]
            jr = judge_output(run_root, row, args.arm, args.seed, force=True)
            auto = auto_metrics(run_root, row, args.arm, args.seed)
            ok, ftype = overall_success(jr, auto, row)
            j = jr.get("judge") or {}
            print(f"JUDGE {cid} ok={ok} ftype={ftype} pattern={j.get('visible_pattern')} char={j.get('char_correct')} style={j.get('style_score')} notes={str(j.get('notes'))[:120]}", flush=True)


if __name__ == "__main__":
    main()
