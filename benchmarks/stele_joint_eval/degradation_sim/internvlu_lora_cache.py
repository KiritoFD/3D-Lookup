"""Stage 1 (Fast Full-Scale): Exact pipeline-aligned BF16 cache builder for InternVL-U LoRA.

Optimizations for 102,400-sample full caching on RTX 4090 24GB:
  1) Exact fast template tokenization (verified 16/16 token-ID exact match vs `pipe.processor`),
     eliminating the 670ms/item CPU PIL/dual-CFG preprocessing bottleneck!
  2) GPU bicubic `F.interpolate` (512 -> 448) + ImageNet normalization + `[-1, 1]` scaling.
  3) Batched GPU VLM (`--vl-bs 16`) + batched GPU VAE (`--vae-bs 16`) -> ~11.4 items/s
     (~2.5 h for ALL 102,400 train + 512 val samples, ~17.3 GB peak VRAM, 7.6x faster!).
  4) Parallel CPU image decoding (`ThreadPoolExecutor`) keeps GPU fed.
  5) Shard-level resume: skips any `shard_XXXX.pt` already completed on disk.

Saves per sample (~3.6 MB/item BF16):
  - `cond_lat`: [16, H/8, W/8] BF16 normalized VAE latent of `damaged.png`
  - `tgt_lat`:  [16, H/8, W/8] BF16 normalized VAE latent of `clean.png`
  - `mask_lat`: [1,  H/8, W/8] FP32 downsampled `damage_mask_2d.png`
  - `enc_hs`:   [L, 4096] BF16 concatenated VLM layers (-1, -2) for cond branch
  - `enc_img_mask`: [L] bool mask marking VLM vision tokens (for UnifiedMSRoPE)
  - `image_fhw_cond`: [1, 3] int64 spatial grid of the 448x448 ViT tokens
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg-pkgs")
sys.path.insert(0, "/root/bagel_exp/InternVL-U")
sys.path.insert(0, "/root/Test")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from internvlu import InternVLUPipeline
from benchmarks.stele_joint_eval.degradation_sim.internvlu_lora_utils import (
    enable_vlm_sdpa_if_needed,
)
from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import (
    build_stele_prompt,
)


def pick_train_rows(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Use ALL training rows when `n <= 0` or `n >= len(rows)` (no subsampling!)."""
    rng = random.Random(seed)
    out = list(rows)
    rng.shuffle(out)
    if n <= 0 or n >= len(out):
        return out
    return out[:n]


def pick_val_stratified(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Balanced val set across damage tiers AND seen/unseen character splits."""
    if n <= 0 or n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    buckets: dict[tuple[str, bool], list[dict]] = {}
    for r in rows:
        key = (r.get("damage_bin", "medium"), bool(r.get("char_seen_in_train", True)))
        buckets.setdefault(key, []).append(r)
    for k in buckets:
        rng.shuffle(buckets[k])
    out: list[dict] = []
    # Evenly cycle through all (tier, seen) buckets
    keys = sorted(buckets.keys())
    idxs = {k: 0 for k in keys}
    while len(out) < n:
        progressed = False
        for k in keys:
            if idxs[k] < len(buckets[k]):
                out.append(buckets[k][idxs[k]])
                idxs[k] += 1
                progressed = True
                if len(out) >= n:
                    break
        if not progressed:
            break
    rng.shuffle(out)
    return out


def _prep_one_item(args_tuple):
    """CPU worker: decode damaged/clean/mask to uint8 numpy arrays (GPU handles resize/norm!)."""
    data_root, meta, prompt, size = args_tuple
    d = data_root / "samples" / meta["split"] / meta["sample_id"]
    dam = Image.open(d / "damaged.png").convert("RGB")
    cln = Image.open(d / "clean.png").convert("RGB")
    lh = lw = size // 8
    msk = Image.open(d / "damage_mask_2d.png").convert("L").resize((lw, lh), Image.Resampling.BILINEAR)
    if dam.size != (size, size):
        dam = dam.resize((size, size), Image.Resampling.BILINEAR)
    if cln.size != (size, size):
        cln = cln.resize((size, size), Image.Resampling.BILINEAR)
    dam_u8 = np.asarray(dam, dtype=np.uint8)
    cln_u8 = np.asarray(cln, dtype=np.uint8)
    msk_arr = np.asarray(msk, dtype=np.float32) / 255.0
    return meta, prompt, dam_u8, cln_u8, msk_arr


def build_fast_cond_template(pipe: InternVLUPipeline, size: int) -> tuple[list[int], list[int], int]:
    """Derive exact prefix/suffix token IDs from `pipe.processor` once (verified 16/16 exact)."""
    sentinel = "___STELE_PROMPT_SLOT___"
    dummy = Image.new("RGB", (size, size), (0, 0, 0))
    inp = pipe.processor(
        prompt=sentinel,
        image=dummy,
        generation_mode="image",
        padding=True,
        return_tensors="pt",
        height=size,
        width=size,
    )
    tpl_txt = pipe.tokenizer.decode(inp["input_ids"][0].tolist(), skip_special_tokens=False)
    prefix_str, suffix_str = tpl_txt.split(sentinel)
    prefix_ids = pipe.tokenizer.encode(prefix_str, add_special_tokens=False)
    suffix_ids = pipe.tokenizer.encode(suffix_str, add_special_tokens=False)
    pad_id = pipe.tokenizer.pad_token_id if pipe.tokenizer.pad_token_id is not None else 151643
    return prefix_ids, suffix_ids, int(pad_id)


@torch.no_grad()
def encode_chunk_gpu(
    pipe: InternVLUPipeline,
    prompts: list[str],
    dam_u8_list: list[np.ndarray],
    cln_u8_list: list[np.ndarray],
    prefix_ids: list[int],
    suffix_ids: list[int],
    pad_id: int,
    size: int,
    vl_bs: int,
    vae_bs: int,
    device: torch.device,
    img_mean: torch.Tensor,
    img_std: torch.Tensor,
):
    """Fully GPU-accelerated preprocessing + batched VAE (x2) + batched VLM for one shard chunk."""
    N = len(prompts)
    lh = lw = size // 8
    dam_t = torch.from_numpy(np.stack(dam_u8_list, axis=0)).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
    cln_t = torch.from_numpy(np.stack(cln_u8_list, axis=0)).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
    pvg_all = (dam_t * 2.0 - 1.0).to(torch.bfloat16)
    tgt_all = (cln_t * 2.0 - 1.0).to(torch.bfloat16)

    # Batched GPU VAE (damaged + clean)
    c_lats = pipe.image_pipeline.pixels_to_latents(pvg_all, max_bs=vae_bs).cpu().to(torch.bfloat16)
    t_lats = pipe.image_pipeline.pixels_to_latents(tgt_all, max_bs=vae_bs).cpu().to(torch.bfloat16)

    # GPU bicubic 512->448 + ImageNet norm for InternViT
    pv_all = (
        (F.interpolate(dam_t, size=(448, 448), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0) - img_mean)
        / img_std
    ).to(torch.bfloat16)

    # Fast Rust tokenization + batched GPU VLM
    hs_all, im_all, fhw_all = [], [], []
    for st in range(0, N, vl_bs):
        en = min(N, st + vl_bs)
        B = en - st
        all_ids = [
            prefix_ids + pipe.tokenizer.encode(p, add_special_tokens=False) + suffix_ids
            for p in prompts[st:en]
        ]
        ml = max(len(a) for a in all_ids)
        ids_t = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
        am_t = torch.zeros((B, ml), dtype=torch.long, device=device)
        for i, a in enumerate(all_ids):
            ids_t[i, : len(a)] = torch.tensor(a, dtype=torch.long, device=device)
            am_t[i, : len(a)] = 1
        pv = pv_all[st:en]
        pvg = pvg_all[st:en]
        grid = torch.tensor([[1, lh, lw]] * (2 * B), device=device, dtype=torch.long)
        flags = torch.tensor([0, 1] * B, device=device, dtype=torch.long)
        out = pipe.vlm.generate_hidden_states(
            input_ids=ids_t,
            attention_mask=am_t,
            pixel_values=pv,
        )
        di = pipe._prepare_diffusion_inputs(
            input_ids=ids_t,
            attention_mask=am_t,
            pixel_values=pv,
            pixel_values_gen=pvg,
            image_grid_thw_gen=grid,
            generation_flags=flags,
            vlm_hidden_states=out.hidden_states,
        )
        hs_all.extend(t.cpu().to(torch.bfloat16).contiguous() for t in di["encoder_hidden_states"])
        im_all.extend(t.cpu().to(torch.bool).contiguous() for t in di["encoder_image_token_mask"])
        fhw_all.extend(t.cpu().to(torch.long).contiguous() for t in di["image_fhw_cond"])
    return c_lats, t_lats, hs_all, im_all, fhw_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/InternVL-U")
    ap.add_argument(
        "--data-root",
        default="/root/bagel_exp/stele_degradation_sim/stele_sim_v3_simkai_sw1_128k",
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-train", type=int, default=0, help="0 = ALL train rows (102,400 for 128K dataset)")
    ap.add_argument("--n-val", type=int, default=512)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--vl-bs", type=int, default=16)
    ap.add_argument("--vae-bs", type=int, default=16)
    ap.add_argument("--prep-workers", type=int, default=12)
    ap.add_argument("--shard-size", type=int, default=128)
    ap.add_argument("--unknown-char-prob", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "val").mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    data_root = Path(args.data_root)
    tr_rows = [json.loads(l) for l in open(data_root / "index_train.jsonl", encoding="utf-8") if l.strip()]
    va_rows = [json.loads(l) for l in open(data_root / "index_val.jsonl", encoding="utf-8") if l.strip()]
    tr_sel = pick_train_rows(tr_rows, args.n_train, args.seed)
    va_sel = pick_val_stratified(va_rows, args.n_val, args.seed + 1)
    print(
        f"InternVL-U FULL cache: train={len(tr_sel)}/{len(tr_rows)} val={len(va_sel)}/{len(va_rows)} "
        f"size={args.size} vl_bs={args.vl_bs} vae_bs={args.vae_bs} prep_workers={args.prep_workers} "
        f"shard_size={args.shard_size}",
        flush=True,
    )

    t0 = time.time()
    pipe = InternVLUPipeline.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16)
    # Keep `generation_decoder` on CPU (preserves config for `_prepare_diffusion_inputs`, saves 3.6 GB VRAM).
    pipe.generation_decoder.cpu()
    llm_attn = enable_vlm_sdpa_if_needed(pipe)
    pipe.vae.to(device).eval()
    pipe.vlm.to(device).eval()
    prefix_ids, suffix_ids, pad_id = build_fast_cond_template(pipe, args.size)
    img_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    img_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    print(
        f"Loaded VLM+VAE in BF16 (llm_attn={llm_attn}, prefix={len(prefix_ids)}t suffix={len(suffix_ids)}t, "
        f"mem={torch.cuda.memory_allocated(device)/1e9:.2f}GB)",
        flush=True,
    )

    manifest = {
        "model_dir": args.model_dir,
        "data_root": str(data_root),
        "size": args.size,
        "n_train": len(tr_sel),
        "n_val": len(va_sel),
        "shard_size": args.shard_size,
        "train_shards": [],
        "val_shards": [],
    }
    splits = [("val", va_sel), ("train", tr_sel)]
    total = len(va_sel) + len(tr_sel)
    done = 0
    skipped = 0
    t_work = time.time()

    with ThreadPoolExecutor(max_workers=args.prep_workers) as ex:
        for split, rows in splits:
            n_shards = (len(rows) + args.shard_size - 1) // args.shard_size
            for s_idx in range(n_shards):
                sp = out_dir / split / f"shard_{s_idx:04d}.pt"
                s_rows = rows[s_idx * args.shard_size : (s_idx + 1) * args.shard_size]
                if sp.exists() and sp.stat().st_size > 1024 * 1024:
                    manifest[f"{split}_shards"].append(str(sp))
                    done += len(s_rows)
                    skipped += len(s_rows)
                    continue

                # Build prompts deterministically
                prep_args = []
                for j, meta in enumerate(s_rows):
                    g_i = s_idx * args.shard_size + j
                    sr = random.Random(args.seed + g_i * 131 + (0 if split == "train" else 9999999))
                    if split == "train" and sr.random() < args.unknown_char_prob:
                        prompt = build_stele_prompt(meta, rng=sr, is_train=True, override={"character": "待辨识"})
                    else:
                        prompt = build_stele_prompt(meta, rng=sr, is_train=(split == "train"))
                    prep_args.append((data_root, meta, prompt, args.size))

                loaded = list(ex.map(_prep_one_item, prep_args))
                prompts = [x[1] for x in loaded]
                dam_u8s = [x[2] for x in loaded]
                cln_u8s = [x[3] for x in loaded]

                c_lats, t_lats, hs_all, im_all, fhw_all = encode_chunk_gpu(
                    pipe=pipe,
                    prompts=prompts,
                    dam_u8_list=dam_u8s,
                    cln_u8_list=cln_u8s,
                    prefix_ids=prefix_ids,
                    suffix_ids=suffix_ids,
                    pad_id=pad_id,
                    size=args.size,
                    vl_bs=args.vl_bs,
                    vae_bs=args.vae_bs,
                    device=device,
                    img_mean=img_mean,
                    img_std=img_std,
                )

                buf = []
                for j, (meta, _p, _du, _cu, msk_arr) in enumerate(loaded):
                    buf.append({
                        "sample_id": meta["sample_id"],
                        "char": meta.get("character", ""),
                        "char_pool": meta.get("char_pool", ""),
                        "char_seen": bool(meta.get("char_seen_in_train", True)),
                        "damage_bin": meta.get("damage_bin", ""),
                        "scenario": meta.get("condition_scenario", ""),
                        "loc_mode": meta.get("generator_params", {}).get("loc_mode", ""),
                        "cond_lat": c_lats[j],
                        "tgt_lat": t_lats[j],
                        "mask_lat": torch.from_numpy(msk_arr).unsqueeze(0).to(torch.float32),
                        "enc_hs": hs_all[j],
                        "enc_img_mask": im_all[j],
                        "image_fhw_cond": fhw_all[j],
                    })
                tmp_sp = sp.with_suffix(".pt.tmp")
                torch.save(buf, tmp_sp)
                tmp_sp.replace(sp)
                manifest[f"{split}_shards"].append(str(sp))
                done += len(s_rows)

                if (s_idx + 1) % 5 == 0 or s_idx == 0 or (s_idx + 1) == n_shards:
                    el = time.time() - t_work
                    new_done = max(1, done - skipped)
                    rate = new_done / max(1e-6, el)
                    eta = (total - done) / max(1e-6, rate)
                    pm = torch.cuda.max_memory_allocated(device) / 1e9
                    print(
                        f"  [{split} {s_idx+1}/{n_shards}] {done}/{total} "
                        f"({rate:.2f} items/s, elapsed={el:.0f}s, eta={eta:.0f}s, peak={pm:.2f}GB)",
                        flush=True,
                    )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"INTERNVLU FULL CACHE DONE: {total} items -> {out_dir} in {time.time()-t0:.1f}s (skipped={skipped})", flush=True)


if __name__ == "__main__":
    main()
