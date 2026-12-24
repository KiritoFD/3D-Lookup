"""Stage 3: Pure-BF16 side-by-side evaluation (base vs LoRA) for InternVL-U."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg-pkgs")
sys.path.insert(0, "/root/bagel_exp/InternVL-U")
sys.path.insert(0, "/root/Test")

import numpy as np
import torch
from PIL import Image, ImageDraw

from internvlu import InternVLUPipeline
from benchmarks.stele_joint_eval.degradation_sim.internvlu_lora_utils import (
    apply_lora_to_bf16_model,
    enable_fast_sdpa_for_decoder,
    enable_vlm_sdpa_if_needed,
)
from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import (
    build_stele_prompt,
)


def pick_eval_rows(data_root: Path, n_eval: int = 8) -> list[dict]:
    rows = [json.loads(l) for l in open(data_root / "index_val.jsonl", encoding="utf-8") if l.strip()]
    picks = []
    # Mix seen/unseen and tiers
    for target_bin in ("light", "medium", "severe", "none"):
        for seen in (True, False):
            cand = next(
                (r for r in rows if r["damage_bin"] == target_bin and r.get("char_seen_in_train", True) == seen and r not in picks),
                None,
            )
            if cand is not None:
                picks.append(cand)
            if len(picks) >= n_eval:
                return picks[:n_eval]
    for r in rows:
        if r not in picks:
            picks.append(r)
        if len(picks) >= n_eval:
            break
    return picks


def img_l1_psnr(pred: Image.Image, tgt: Image.Image) -> tuple[float, float]:
    a = np.asarray(pred.convert("L"), dtype=np.float32) / 255.0
    b = np.asarray(tgt.convert("L"), dtype=np.float32) / 255.0
    l1 = float(np.abs(a - b).mean())
    mse = float(((a - b) ** 2).mean())
    psnr = 99.0 if mse < 1e-10 else float(-10.0 * np.log10(mse))
    return round(l1, 4), round(psnr, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/InternVL-U")
    ap.add_argument("--lora-path", required=True)
    ap.add_argument("--data-root", default="/root/bagel_exp/stele_degradation_sim/stele_sim_v3_simkai_sw1_128k")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--n-eval", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--all-cfg", type=float, default=4.5)
    ap.add_argument("--part-cfg", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--scale-mult", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)
    rows = pick_eval_rows(data_root, args.n_eval)

    t0 = time.time()
    pipe = InternVLUPipeline.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16)
    enable_vlm_sdpa_if_needed(pipe)
    enable_fast_sdpa_for_decoder(pipe.generation_decoder.decoder)
    pipe.to(args.device)

    @torch.no_grad()
    def run_all(tag: str):
        outs = []
        for idx, meta in enumerate(rows):
            d = data_root / "samples" / meta["split"] / meta["sample_id"]
            dam = Image.open(d / "damaged.png").convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
            prompt = build_stele_prompt(meta, is_train=False)
            im = pipe(
                prompt=prompt,
                image=dam,
                generation_mode="image",
                height=args.size,
                width=args.size,
                num_inference_steps=args.steps,
                all_cfg_scale=args.all_cfg,
                part_cfg_scale=args.part_cfg,
                generator=torch.Generator(device=args.device).manual_seed(args.seed + idx),
            ).images[0]
            outs.append(im)
        print(f"Ran {tag} ({len(outs)} imgs, elapsed={time.time()-t0:.1f}s)", flush=True)
        return outs

    base_imgs = run_all("base")
    n_merged = apply_lora_to_bf16_model(
        pipe.generation_decoder.decoder, args.lora_path, alpha=args.alpha, scale_mult=args.scale_mult
    )
    print(f"Merged {n_merged} LoRA layers from {args.lora_path}", flush=True)
    lora_imgs = run_all("lora")

    cell = 256
    sheet = Image.new("RGB", (4 * cell, len(rows) * (cell + 20) + 20), (16, 18, 22))
    dr = ImageDraw.Draw(sheet)
    for ci, lbl in enumerate(("damaged", "base", "lora", "clean")):
        dr.text((ci * cell + 6, 3), lbl, fill=(255, 232, 130))

    metrics = []
    for ri, (meta, bim, lim) in enumerate(zip(rows, base_imgs, lora_imgs)):
        d = data_root / "samples" / meta["split"] / meta["sample_id"]
        dam = Image.open(d / "damaged.png").convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
        cln = Image.open(d / "clean.png").convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
        bl1, bp = img_l1_psnr(bim, cln)
        ll1, lp = img_l1_psnr(lim, cln)
        metrics.append({
            "sample_id": meta["sample_id"],
            "char": meta["character"],
            "bin": meta["damage_bin"],
            "seen": bool(meta.get("char_seen_in_train", True)),
            "loc": meta.get("generator_params", {}).get("loc_mode", ""),
            "base_l1": bl1, "base_psnr": bp,
            "lora_l1": ll1, "lora_psnr": lp,
        })
        y = 20 + ri * (cell + 20)
        for ci, im in enumerate((dam, bim, lim, cln)):
            sheet.paste(im.resize((cell - 2, cell - 2), Image.Resampling.BILINEAR), (ci * cell + 1, y))
        dr.text(
            (6, y + cell - 1),
            f"{meta['sample_id']} {meta['damage_bin']} seen={int(meta.get('char_seen_in_train', True))} "
            f"base={bp}dB lora={lp}dB",
            fill=(230, 230, 230),
        )

    sheet.save(out_dir / "compare_base_vs_lora.jpg", quality=92)
    summary = {
        "n_eval": len(rows),
        "base_psnr_mean": round(float(np.mean([m["base_psnr"] for m in metrics])), 2),
        "lora_psnr_mean": round(float(np.mean([m["lora_psnr"] for m in metrics])), 2),
        "base_l1_mean": round(float(np.mean([m["base_l1"] for m in metrics])), 4),
        "lora_l1_mean": round(float(np.mean([m["lora_l1"] for m in metrics])), 4),
        "per_sample": metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("EVAL DONE:\n" + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
