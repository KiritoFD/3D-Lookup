"""ROI-size ablation (256 vs 512 vs 768) and T_local(N) routing curve."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from benchmarks.build_36h_manifest import INTACT_CHARS, _blue_box_condition, _corrupt
from benchmarks.run_36h_stage1 import _eval_row
from data.transforms import ExactImageTransform
from local_ar import _align_roi_tone, _match_source_palette, plan_rois
from utils import UniHIRInferencer, invert_image, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="examples/FS_12_159_2.jpg")
    parser.add_argument("--annotations", default="examples/FS_12_159_2.txt")
    parser.add_argument("--model", default="UniHIR")
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-timesteps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    clean_full = Image.open(args.image).convert("RGB")
    fw, fh = clean_full.size

    model, tok, vae, vt, vtg, vitt, ntid = load_model(args.model, residency="expert")
    inf = UniHIRInferencer(model, vae, tok, vt, vtg, vitt, ntid)

    # Part 1: 256 vs 512 vs 768 on char_medium & bg_medium
    roi_rows = []
    target_box = INTACT_CHARS[1]  # "佛"
    cx_char = (target_box["x1"] + target_box["x2"]) // 2
    cy_char = (target_box["y1"] + target_box["y2"]) // 2

    m_char_full = Image.new("L", (fw, fh), 0)
    ImageDraw.Draw(m_char_full).rectangle((target_box["x1"], target_box["y1"], target_box["x2"], target_box["y2"]), fill=255)
    dmg_char_full = _corrupt(clean_full, m_char_full, seed=43)

    bg_cx, bg_cy = fw - 768 - 24 + 320, 24 + 320
    m_bg_full = Image.new("L", (fw, fh), 0)
    ImageDraw.Draw(m_bg_full).rectangle((bg_cx - 25, bg_cy - 25, bg_cx + 25, bg_cy + 25), fill=255)
    dmg_bg_full = _corrupt(clean_full, m_bg_full, seed=46)

    for size in (256, 512, 768):
        transform = ExactImageTransform(size, 16)
        for case_name, cx, cy, m_full, dmg_full, is_char in (
            ("char_medium", cx_char, cy_char, m_char_full, dmg_char_full, True),
            ("bg_medium", bg_cx, bg_cy, m_bg_full, dmg_bg_full, False),
        ):
            rx1 = min(max(0, cx - size // 2), fw - size)
            ry1 = min(max(0, cy - size // 2), fh - size)
            box = (rx1, ry1, rx1 + size, ry1 + size)
            clean_roi = np.asarray(clean_full.crop(box))
            dmg_roi_pil = dmg_full.crop(box)
            dmg_roi_int = invert_image(dmg_roi_pil)
            m_roi_pil = m_full.crop(box)
            if is_char:
                anno = [(target_box["x1"] - rx1, target_box["y1"] - ry1, target_box["x2"] - rx1, target_box["y2"] - ry1, target_box["char"])]
                cond = inf.anno_render.create_comparison_image(dmg_roi_int, anno)
            else:
                cond = _blue_box_condition(dmg_roi_int, m_roi_pil)

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            gen_int = inf.run_ar_conditioned_image(
                cond, generation_size=(size, size), vae_transform=transform,
                num_timesteps=args.num_timesteps, seed=args.seed,
                inpaint_source_image=dmg_roi_int, inpaint_mask_image=m_roi_pil, inpaint_mask_mode="dilated",
            ).convert("RGB")
            torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / (1 << 30)
            matched = _match_source_palette(dmg_roi_int, gen_int)
            aligned = _align_roi_tone(dmg_roi_int, matched, m_roi_pil)
            comp_rgb = invert_image(Image.composite(aligned, dmg_roi_int, m_roi_pil))
            comp_rgb.save(out_root / f"{case_name}_roi{size}.png")
            case_meta = {"case_id": case_name, "damage_type": "character" if is_char else "background", "damage_scale": "medium", "mask_pixels": int((np.asarray(m_roi_pil) > 0).sum())}
            row = _eval_row(case_meta, f"roi_{size}", np.asarray(comp_rgb), clean_roi, np.asarray(dmg_roi_pil), np.asarray(m_roi_pil), sec, peak)
            roi_rows.append(row)
            print(f"[roi-size] {json.dumps(row)}", flush=True)

    # Part 2: T_local(N) curve on FS_12_159_2 (roi_size=768, context=96 -> 9 ROIs; and 512 -> 20 ROIs)
    text_merge = Path(args.annotations).read_text(encoding="utf-8")
    internal = invert_image(clean_full)
    plan768 = plan_rois(internal.size, text_merge, roi_size=768, context=96, mode="local", annotation_renderer=inf.anno_render)
    per_roi_sec = []
    for idx, task in enumerate(plan768.tasks):
        crop = internal.crop(task.crop_xyxy)
        annos = [(b.x1, b.y1, b.x2, b.y2, b.char) for b in task.boxes_local_px]
        cond = inf.anno_render.create_comparison_image(crop, annos)
        tr = ExactImageTransform(task.generation_size[0], 16)
        t0 = time.perf_counter()
        _ = inf.run_ar_conditioned_image(cond, generation_size=task.generation_size, vae_transform=tr, num_timesteps=args.num_timesteps, seed=args.seed + idx)
        torch.cuda.synchronize()
        per_roi_sec.append({"roi_id": task.roi_id, "size": task.generation_size[0], "seconds": round(time.perf_counter() - t0, 2)})

    curve = []
    mean_s = float(np.mean([r["seconds"] for r in per_roi_sec]))
    for n in (1, 2, 4, 8, 9, 16, 20):
        est = sum(r["seconds"] for r in per_roi_sec[:n]) if n <= len(per_roi_sec) else n * mean_s
        curve.append({"N": n, "estimated_local_seconds": round(est, 2), "full_ar_seconds": 707.1})

    summary = {"roi_size_ablation": roi_rows, "per_roi_768": per_roi_sec, "t_local_curve": curve}
    (out_root / "roi_ablation_and_curve.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[curve] {json.dumps(curve)}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("UNIHIR_SDPA_BACKENDS", "efficient,math")
    os.environ.setdefault("UNIHIR_SDPA_QUERY_CHUNK", "128")
    main()
