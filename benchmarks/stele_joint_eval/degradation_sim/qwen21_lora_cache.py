"""Stage 1: Pre-encode & cache Qwen-Image-2.1-Turbo VAE latents + Qwen3-VL prompt embeddings
for a stratified native-256 subset of stele_sim_v2_3tier_32k.

Because text_encoder (17GB) and vae (645MB) are encoded once and freed before Stage 2,
Stage 2 only needs the quantized transformer (~7.2GB) on GPU 0 (16.8GB free).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg21-pkgs")
sys.path.insert(0, "/root/Test")

import numpy as np
import torch
from PIL import Image
from diffusers import QwenImage21Pipeline

from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import build_stele_prompt


def pick_stratified(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Prefer native 256x256 samples, stratified across damage_bin (none/light/medium/severe)."""
    rng = random.Random(seed)
    nat = [r for r in rows if int(r.get("resolution", 0)) == 256]
    pool = nat if len(nat) >= n else rows
    by_bin = {}
    for r in pool:
        by_bin.setdefault(r.get("damage_bin", "medium"), []).append(r)
    for k in by_bin:
        rng.shuffle(by_bin[k])
    out = []
    # balanced across light/medium/severe with ~10% intact
    quotas = {"none": max(2, int(round(n * 0.08))), "light": int(round(n * 0.30)),
              "medium": int(round(n * 0.32))}
    quotas["severe"] = n - sum(quotas.values())
    for b, q in quotas.items():
        out.extend(by_bin.get(b, [])[:q])
    if len(out) < n:
        used = {r["sample_id"] for r in out}
        rest = [r for r in pool if r["sample_id"] not in used]
        rng.shuffle(rest)
        out.extend(rest[:n - len(out)])
    rng.shuffle(out)
    return out[:n]


def encode_vae_packed(pipe: QwenImage21Pipeline, pil_img: Image.Image, device: torch.device,
                      dtype: torch.dtype) -> tuple[torch.Tensor, int, int]:
    # AutoencoderKLQwenImage21 expects 4-channel RGBA input (alpha=255 -> +1.0)
    arr = np.asarray(pil_img.convert("RGBA"), dtype=np.float32) / 255.0
    t = torch.from_numpy(arr * 2.0 - 1.0).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)  # (1,4,1,H,W)
    t = t.to(device=device, dtype=dtype)
    # Match AutoencoderKLQwenImage21 convention: (B, C, T, H, W)
    with torch.no_grad():
        lat = pipe.vae.encode(t).latent_dist.mode()
        mean = torch.tensor(pipe.vae.config.latents_mean, device=lat.device, dtype=lat.dtype).view(1, -1, 1, 1, 1)
        std = torch.tensor(pipe.vae.config.latents_std, device=lat.device, dtype=lat.dtype).view(1, -1, 1, 1, 1)
        lat = (lat - mean) / std
        B, C, T, lh, lw = lat.shape
        packed = lat.squeeze(2).view(B, C, lh * lw).transpose(1, 2)  # (1, lh*lw, 64)
    return packed.cpu().to(torch.bfloat16), int(lh), int(lw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/Qwen-Image-2.1-Turbo")
    ap.add_argument("--data-root", default="/root/bagel_exp/stele_degradation_sim/stele_sim_v2_3tier_32k")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-train", type=int, default=192)
    ap.add_argument("--n-val", type=int, default=12)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "val").mkdir(parents=True, exist_ok=True)

    data_root = Path(args.data_root)
    tr_rows = [json.loads(l) for l in open(data_root / "index_train.jsonl", encoding="utf-8") if l.strip()]
    va_rows = [json.loads(l) for l in open(data_root / "index_val.jsonl", encoding="utf-8") if l.strip()]
    tr_sel = pick_stratified(tr_rows, args.n_train, args.seed)
    va_sel = pick_stratified(va_rows, args.n_val, args.seed + 1)
    print(f"Selected train={len(tr_sel)} val={len(va_sel)} size={args.size}", flush=True)

    t0 = time.time()
    print(f"Loading QwenImage21Pipeline (sequential_cpu_offload) from {args.model_dir}...", flush=True)
    # Only need vae + text_encoder + processor; load full pipe then offload
    pipe = QwenImage21Pipeline.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16)
    # Drop transformer weights immediately to save RAM/time!
    pipe.transformer = None
    torch.cuda.empty_cache()
    pipe.vae.to("cuda:0", dtype=torch.bfloat16)
    pipe.vae.eval()

    # Phase 1: fast VAE encoding of all images on GPU 0 (645MB!)
    print("Phase 1: VAE encoding...", flush=True)
    rng = random.Random(args.seed)
    manifest = {"train": [], "val": [], "size": args.size}
    for split, sel in (("train", tr_sel), ("val", va_sel)):
        for i, meta in enumerate(sel):
            d = data_root / "samples" / meta["split"] / meta["sample_id"]
            dam_im = Image.open(d / "damaged.png").convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
            cln_im = Image.open(d / "clean.png").convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
            msk_im = Image.open(d / "damage_mask_2d.png").convert("L")
            cond_lat, lh, lw = encode_vae_packed(pipe, dam_im, torch.device("cuda:0"), torch.bfloat16)
            tgt_lat, _, _ = encode_vae_packed(pipe, cln_im, torch.device("cuda:0"), torch.bfloat16)
            msk_lat = np.asarray(msk_im.resize((lw, lh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            prompt = build_stele_prompt(meta, rng=rng, is_train=(split == "train"))
            rec_path = out_dir / split / f"{i:05d}.pt"
            torch.save({
                "sample_id": meta["sample_id"],
                "char": meta.get("character", ""),
                "damage_bin": meta.get("damage_bin", ""),
                "appearance_types": meta.get("appearance_types", []),
                "depth_level": meta.get("geometry", {}).get("depth_level", "unknown"),
                "prompt": prompt,
                "cond_lat": cond_lat.squeeze(0),       # (lh*lw, 64)
                "tgt_lat": tgt_lat.squeeze(0),         # (lh*lw, 64)
                "mask_lat": torch.from_numpy(msk_lat.reshape(-1)).to(torch.float32),
                "lh": lh, "lw": lw,
            }, rec_path)
            manifest[split].append(str(rec_path))
        print(f"  VAE done {split}: {len(sel)} ({time.time()-t0:.1f}s)", flush=True)

    # Free VAE before loading 17GB Qwen3-VL text encoder
    pipe.vae.to("cpu")
    torch.cuda.empty_cache()

    # Phase 2: Qwen3-VL multimodal encoding (prompt + damaged image)
    print("Phase 2: Qwen3-VL encoding (accelerate sequential offload on cuda:0)...", flush=True)
    from accelerate import cpu_offload_with_hook
    # Put text_encoder via sequential layer offload directly on cuda:0
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline
    pipe.enable_sequential_cpu_offload(gpu_id=0)

    t1 = time.time()
    total = len(manifest["train"]) + len(manifest["val"])
    done = 0
    for split in ("train", "val"):
        for rpath in manifest[split]:
            item = torch.load(rpath, map_location="cpu", weights_only=False)
            meta_s = None
            sid = item["sample_id"]
            d = data_root / "samples" / split / sid
            dam_im = Image.open(d / "damaged.png").convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
            with torch.no_grad():
                pe, pem, ipm = pipe._get_qwen_prompt_embeds(
                    prompt=[item["prompt"]],
                    image=[dam_im],
                    device=torch.device("cuda:0"),
                )
            item["prompt_embeds"] = pe.squeeze(0).cpu().to(torch.bfloat16)
            item["prompt_embeds_mask"] = pem.squeeze(0).cpu().to(torch.bool)
            item["image_pad_mask"] = ipm.squeeze(0).cpu().to(torch.bool)
            torch.save(item, rpath)
            done += 1
            if done % 10 == 0 or done == 1 or done == total:
                el = time.time() - t1
                print(f"  VL encode {done}/{total} ({el/done:.2f}s/item, elapsed={el:.1f}s)", flush=True)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"CACHE DONE: {total} items -> {out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
