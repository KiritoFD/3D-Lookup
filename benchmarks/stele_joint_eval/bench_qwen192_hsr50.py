"""Exact HSR50 50-Page Benchmark for Qwen-Image 192^2 BF16 r=32 (vs 256^2 & UniHIR AR).

Evaluates `run_192_128k_bf16_r32/lora_epoch_04.safetensors` directly on the EXACT saved
`Stage3-v4` (`vol_strict_ge2`, zero det_model, zero UniHIR) 50-page `HSR50` inputs (4,852 slots),
using `size=192` VAE encode/decode (144 DiT tokens vs 256 tokens at 256^2) and official
unchanged `hsr50_score.py` scoring (`score_pages`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

for p in (
    "/root/Test",
    "/root/bagel_exp/qimg21-pkgs",
    "/root/bagel_exp/ggl_exp/hsr50_e2e_qwen256",
    "/root/bagel_exp/hsr50_bf16_1224/code",
):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

import numpy as np
import torch
from PIL import Image

import run_qwen256_eval as rq
from benchmarks.stele_joint_eval.degradation_sim.qwen21_pipeline_restore import composite_outputs

MODEL_DIR = Path("/root/models/Qwen-Image-2.1-Turbo")
TE_DIR = Path("/root/models/Qwen3-VL-NoViT")
HSR_IMG = Path("/root/bagel_exp/hsr50_bf16_1224/image_inputs")
DEFAULT_LORA = Path("/root/bagel_exp/qwen21_compress/run_192_128k_bf16_r32/lora_epoch_04.safetensors")
DEFAULT_PACK = Path("/root/bagel_exp/ggl_exp/stage3_v4_full_d0_vol/inputs_vol_strict_ge2")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--lora", type=Path, default=DEFAULT_LORA)
    ap.add_argument("--pack-root", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--out-dir", type=Path, default=Path("/root/bagel_exp/ggl_exp/hsr50_qwen192_s3v4"))
    ap.add_argument("--dit-bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    t_all = time.perf_counter()

    pids = sorted(p.name for p in args.pack_root.iterdir() if p.is_dir() and (p / "qwen_input/conditions.json").exists())
    bundles = []
    for pid in pids:
        pdir = args.pack_root / pid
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
            crops_info.append((int(ci["gx1"]), int(ci["gy1"]), int(ci["gx2"]), int(ci["gy2"]), int(ci["side"])))
            prompts.append(c["prompt"])
        bundles.append({"page_id": pid, "raw_gray": gray, "slots": b_slots, "crop_paths": crop_paths, "crops_info": crops_info, "prompts": prompts})

    prompts = [p for b in bundles for p in b["prompts"]]
    crops = [c for b in bundles for c in b["crop_paths"]]
    print(f"[Qwen {args.size}^2 HSR50] pages={len(pids)} slots={len(prompts)} dit_bs={args.dit_bs} lora={args.lora.name}", flush=True)

    img_tok_count = (args.size // 32) ** 2
    prefix_hs, ipm_prefix, suf_hs_list, t1 = rq.encode_novit_suffixes(prompts, TE_DIR, device, img_tok_count=img_tok_count)
    cond_all, lh, lw, t2 = rq.vae_encode_all(crops, MODEL_DIR, device, size=args.size, vae_bs=64)
    out_all, t3 = rq.dit_denoise_all(
        cond_all, lh, lw, prefix_hs, ipm_prefix, suf_hs_list,
        MODEL_DIR, args.lora, 32.0, device, dit_bs=args.dit_bs, seed=args.seed,
    )
    del cond_all, suf_hs_list
    torch.cuda.empty_cache()
    restored, t4 = rq.vae_decode_all(out_all, lh, lw, MODEL_DIR, device, vae_bs=64)
    del out_all
    torch.cuda.empty_cache()

    t_gen_s = time.perf_counter() - t_all
    pos = 0
    for b in bundles:
        n = len(b["slots"])
        r_sub = restored[pos : pos + n]
        pos += n
        pid = b["page_id"]
        raw_dir = args.out_dir / "raw" / pid
        raw_dir.mkdir(parents=True, exist_ok=True)
        for s, im in zip(b["slots"], r_sub, strict=True):
            im.save(raw_dir / f"{s['cell_id']}.png")
        pdir = args.out_dir / "pages" / pid
        pdir.mkdir(parents=True, exist_ok=True)
        out_box, out_nb = composite_outputs(b["raw_gray"], b["slots"], b["crops_info"], r_sub)
        Image.fromarray(out_box, mode="L").save(pdir / "box_blend.png")
        Image.fromarray(out_nb, mode="L").save(pdir / "nb_blend.png")

    sc = rq.score_pages(bundles, args.out_dir)
    res = {
        "size": args.size,
        "lora": str(args.lora),
        "n_pages": len(pids),
        "n_slots": len(prompts),
        "gen_wall_s": round(t_gen_s, 2),
        "gen_s_per_page": round(t_gen_s / max(1, len(pids)), 2),
        "t_te": t1,
        "t_vae_enc": t2,
        "t_dit": t3,
        "t_vae_dec": t4,
        "ocr": sc["ocr"],
    }
    (args.out_dir / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    o = sc["ocr"]
    print(
        f"=== [Stage3-v4 + Qwen {args.size}^2] gen={res['gen_s_per_page']:.2f}s/p | "
        f"damaged={o['damaged']['nb_blend_pct']:.2f}% "
        f"(L={o['light']['nb_blend_pct']:.2f}% M={o['medium']['nb_blend_pct']:.2f}% S={o['severe']['nb_blend_pct']:.2f}%) "
        f"| intact={o['intact']['nb_blend_pct']:.2f}% all={o['all']['nb_blend_pct']:.2f}% ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
