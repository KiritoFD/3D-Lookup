"""Fast Standalone Gate 3 2-Seed Retry on Already-Saved Stage3-v4a `raw_256` Outputs (~9 min).

Fixes the `eval_crops` coordinate bug (full-page `(gx1,gy1)` vs crop-local `(bx1-gx1, by1-gy1)`)
that caused 0/438 upgrades in the initial `Stage3-v4b` pass, WITHOUT re-running the 53-min `v4a` DiT!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

for p in (
    "/root/Test",
    "/root/bagel_exp/qimg21-pkgs",
    "/root/bagel_exp/hsr50_bf16_1224/code",
    "/root/bagel_exp/ggl_exp/hsr50_e2e_qwen256",
):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

import numpy as np
import torch
from PIL import Image

import run_qwen256_eval as rq
from benchmarks.stele_joint_eval.degradation_sim.qwen21_pipeline_restore import composite_outputs
from benchmarks.stele_joint_eval.run_hirbench_stage3 import _trad_eq
from benchmarks.stele_joint_eval.stage3_v4_e2e import AUTO, HSR_IMG, LORA_256, ResidentRegModel

MODEL_DIR = Path("/root/models/Qwen-Image-2.1-Turbo")
TE_DIR = Path("/root/models/Qwen3-VL-NoViT")


def main() -> None:
    root = Path("/root/bagel_exp/ggl_exp/stage3_v4_full_d0_vol")
    pack_root = root / "inputs_vol_strict_ge2"
    out_gen = root / "out_vol_strict_ge2_v4a"
    out_retry = root / "out_vol_strict_ge2_v4b_retry_fixed"
    out_retry.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    t0 = time.perf_counter()

    pids = sorted(p.name for p in pack_root.iterdir() if p.is_dir() and (p / "qwen_input/conditions.json").exists())
    bundles = []
    for pid in pids:
        pdir = pack_root / pid
        gray = np.asarray(Image.open(HSR_IMG / pid / "page.png").convert("L"), dtype=np.uint8)
        conds = json.loads((pdir / "qwen_input/conditions.json").read_text(encoding="utf-8"))
        cinfo_list = json.loads((pdir / "qwen_input/crops_info.json").read_text(encoding="utf-8"))
        b_slots, crop_paths, crops_info, prompts = [], [], [], []
        for c, ci in zip(conds, cinfo_list, strict=True):
            b_slots.append({
                "cell_id": c["cell_id"], "target_bbox": c["glyph_bbox"], "edit_bbox": c["edit_bbox"],
                "damage_bin": c["damage_bin"], "char": c["char"],
            })
            crop_paths.append(pdir / "qwen_input" / c["crop_rel"])
            crops_info.append(tuple(ci))
            prompts.append(c["prompt"])
        bundles.append({"page_id": pid, "raw_gray": gray, "slots": b_slots, "crop_paths": crop_paths, "crops_info": crops_info, "prompts": prompts})

    # 1. Identify severe / missed slots from already-saved v4a nb_blend.png
    rm = ResidentRegModel(str(AUTO / "dist/reg_model"), str(AUTO / "ckpt/dic_31524.txt"), gpu_index=0)
    retry_items = []
    try:
        rm.start()
        for bi, b in enumerate(bundles):
            pid = b["page_id"]
            im_nb = np.asarray(Image.open(out_gen / "pages" / pid / "nb_blend.png").convert("L"), dtype=np.uint8)
            h, w = im_nb.shape
            cand_idxs = [si for si, s in enumerate(b["slots"]) if s["damage_bin"] == "severe"]
            if not cand_idxs:
                continue
            crops = []
            for si in cand_idxs:
                x, y, u, v = [int(round(val)) for val in b["slots"][si]["target_bbox"]]
                x, y, u, v = max(0, x), max(0, y), min(w, u), min(h, v)
                crops.append(255 - im_nb[y:v, x:u])
            chars, probs = rm.recognize_crops(crops, bs=32)
            for si, c_top, p_top in zip(cand_idxs, chars, probs, strict=True):
                s = b["slots"][si]
                tgt = s["char"]
                if not _trad_eq(c_top[0], tgt):
                    p_tgt = max((float(tp) for tc, tp in zip(c_top, p_top) if _trad_eq(tc, tgt)), default=0.0)
                    retry_items.append({
                        "bi": bi, "si": si, "pid": pid, "cid": s["cell_id"],
                        "tgt": tgt, "orig_p_tgt": p_tgt,
                        "crop_path": b["crop_paths"][si], "prompt": b["prompts"][si],
                    })
    finally:
        rm.cleanup()

    print(f"[Gate 3 Fixed] Triggered {len(retry_items)} severe self-check retries (from {len(pids)} pages)...", flush=True)
    upgraded = {}
    if retry_items:
        r_prompts = [r["prompt"] for r in retry_items]
        r_crops = [r["crop_path"] for r in retry_items]
        prefix_hs, ipm_prefix, suf_hs_list, _ = rq.encode_novit_suffixes(r_prompts, TE_DIR, device)
        torch.cuda.empty_cache()
        cond_all, lh, lw, _ = rq.vae_encode_all(r_crops, MODEL_DIR, device)
        cand_seeds = {}
        for sd in (101, 202):
            out_all, _ = rq.dit_denoise_all(
                cond_all, lh, lw, prefix_hs, ipm_prefix, suf_hs_list,
                MODEL_DIR, LORA_256, 32.0, device, dit_bs=16, seed=sd,
            )
            cand_seeds[sd], _ = rq.vae_decode_all(out_all, lh, lw, MODEL_DIR, device)
            del out_all
            torch.cuda.empty_cache()
        del cond_all, suf_hs_list
        torch.cuda.empty_cache()

        rm = ResidentRegModel(str(AUTO / "dist/reg_model"), str(AUTO / "ckpt/dic_31524.txt"), gpu_index=0)
        try:
            rm.start()
            for sd in (101, 202):
                eval_crops = []
                for ri, im_256 in zip(retry_items, cand_seeds[sd], strict=True):
                    b = bundles[ri["bi"]]
                    ci = b["crops_info"][ri["si"]]
                    gx1, gy1, _, _, side = ci[0], ci[1], ci[2], ci[3], ci[4]
                    bx1, by1, bx2, by2 = [int(round(val)) for val in b["slots"][ri["si"]]["target_bbox"]]
                    lx1, ly1 = max(0, bx1 - gx1), max(0, by1 - gy1)
                    lx2, ly2 = min(side, bx2 - gx1), min(side, by2 - gy1)
                    im_s = im_256.convert("L").resize((side, side), Image.BICUBIC)
                    eval_crops.append(255 - np.asarray(im_s, dtype=np.uint8)[ly1:ly2, lx1:lx2])
                chars, probs = rm.recognize_crops(eval_crops, bs=32)
                for ri, im_256, c_top, p_top in zip(retry_items, cand_seeds[sd], chars, probs, strict=True):
                    tgt = ri["tgt"]
                    p_tgt = max((float(tp) for tc, tp in zip(c_top, p_top) if _trad_eq(tc, tgt)), default=0.0)
                    top1_ok = _trad_eq(c_top[0], tgt)
                    k = (ri["pid"], ri["cid"])
                    prev_sc = upgraded[k][0] if k in upgraded else (0, ri["orig_p_tgt"])
                    cur_sc = (1 if top1_ok else 0, p_tgt)
                    if cur_sc > prev_sc and (top1_ok or p_tgt >= ri["orig_p_tgt"] + 0.15):
                        upgraded[k] = (cur_sc, im_256)
        finally:
            rm.cleanup()

    print(f"[Gate 3 Fixed] Upgraded {len(upgraded)} / {len(retry_items)} slots!", flush=True)
    for b in bundles:
        pid = b["page_id"]
        restored_pil = []
        for s in b["slots"]:
            k = (pid, s["cell_id"])
            im = upgraded[k][1] if k in upgraded else Image.open(out_gen / "raw_256" / pid / f"{s['cell_id']}.png").convert("RGB")
            restored_pil.append(im)
        p_out = out_retry / "pages" / pid
        p_out.mkdir(parents=True, exist_ok=True)
        out_box, out_nb = composite_outputs(b["raw_gray"], b["slots"], b["crops_info"], restored_pil)
        Image.fromarray(out_box, mode="L").save(p_out / "box_blend.png")
        Image.fromarray(out_nb, mode="L").save(p_out / "nb_blend.png")

    sc = rq.score_pages(bundles, out_retry)
    sc["n_retried"] = len(retry_items)
    sc["n_upgraded"] = len(upgraded)
    sc["wall_s"] = round(time.perf_counter() - t0, 1)
    (out_retry / "score.json").write_text(json.dumps(sc, indent=2, ensure_ascii=False), encoding="utf-8")
    o = sc["ocr"]
    print(
        f"=== [Stage3-v4b FIXED Retry] damaged={o['damaged']['nb_blend_pct']:.2f}% "
        f"(L={o['light']['nb_blend_pct']:.2f}% M={o['medium']['nb_blend_pct']:.2f}% S={o['severe']['nb_blend_pct']:.2f}%) "
        f"| intact={o['intact']['nb_blend_pct']:.2f}% all={o['all']['nb_blend_pct']:.2f}% ({sc['wall_s']}s) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
