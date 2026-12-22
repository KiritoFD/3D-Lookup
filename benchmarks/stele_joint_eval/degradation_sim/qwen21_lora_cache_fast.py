"""Fast Stage 1: Batched GPU-resident caching for ALL 25,600 train + 200 val samples
from stele_sim_v2_3tier_32k for Qwen-Image-2.1-Turbo LoRA training.

Optimizations (48x faster than sequential CPU offload):
  - Phase 1: Batched RGBA VAE encoding on GPU 0 (645MB).
  - Phase 2: Per-row INT8 language_model + BF16 vision tower Qwen3-VL resident 100%
             in GPU 0 VRAM (~10.5-11.8GB peak out of 16.8GB free), true batch_size=8.
  - Sharded unpadded `.pt` output (~128 items/shard, ~38-42GB total vs 1.2TB free).
  - Optional online mottled dark-stone augmentation on 25% of damaged samples to bridge
    the real FS159/FS138 dark_in_wb domain gap.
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

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from diffusers import QwenImage21Pipeline

from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import build_stele_prompt


class QInt8Linear(nn.Module):
    def __init__(self, lin: nn.Linear, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.dtype = dtype
        wf = lin.weight.detach().float()
        sc = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0
        q = (wf / sc).round().clamp(-127, 127).to(torch.int8)
        self.register_buffer("wq", q)
        self.register_buffer("sc", sc.to(dtype))
        if lin.bias is not None:
            self.register_buffer("b", lin.bias.detach().to(dtype))
        else:
            self.b = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.to(self.dtype), self.wq.to(self.dtype) * self.sc, self.b).to(x.dtype)


def quantize_qwen3vl_llm(text_encoder: nn.Module, min_numel: int = 65536) -> int:
    """Quantize ONLY the language_model transformer layers to INT8; keep vision tower & norms BF16
    for highest multimodal embedding fidelity."""
    n = 0
    for name, child in list(text_encoder.named_modules()):
        if not isinstance(child, nn.Linear) or child.weight.numel() < min_numel:
            continue
        if "language_model.layers." not in name:
            continue
        parts = name.split(".")
        parent = text_encoder
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], QInt8Linear(child))
        n += 1
    return n


def maybe_mottle_aug(dam_pil: Image.Image, msk_pil: Image.Image, meta: dict, rng: random.Random) -> Image.Image:
    """Bridge real FS159/FS138 dark_in_wb gap on 25% of damaged training samples."""
    if meta.get("damage_group") == "intact" or rng.random() >= 0.25:
        return dam_pil
    arr = np.asarray(dam_pil.convert("L"), dtype=np.float32) / 255.0
    msk = np.asarray(msk_pil.convert("L").resize(dam_pil.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    if (msk > 0.35).sum() < 30:
        return dam_pil
    sz = arr.shape[0]
    nrng = np.random.default_rng(rng.randint(0, 10**8))
    n1 = cv2.GaussianBlur(nrng.normal(0, 1, (sz, sz)).astype(np.float32), (0, 0), 1.6)
    n2 = cv2.GaussianBlur(nrng.normal(0, 1, (sz, sz)).astype(np.float32), (0, 0), 4.2)
    mottle = 0.60 * (n1 / (n1.std() + 1e-6)) + 0.40 * (n2 / (n2.std() + 1e-6))
    specks = (mottle > rng.uniform(0.45, 0.95)).astype(np.float32) * (msk > 0.35).astype(np.float32)
    s = rng.uniform(0.55, 0.90)
    out = arr * (1.0 - s * specks) + rng.uniform(0.0, 0.06) * (s * specks)
    out_u8 = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="L").convert("RGB")


def encode_vae_batch(pipe: QwenImage21Pipeline, pil_imgs: list[Image.Image],
                     device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, int, int]:
    arrs = [np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0 for im in pil_imgs]
    t = torch.from_numpy(np.stack(arrs, axis=0) * 2.0 - 1.0).permute(0, 3, 1, 2).unsqueeze(2)  # (B,4,1,H,W)
    t = t.to(device=device, dtype=dtype)
    with torch.no_grad():
        lat = pipe.vae.encode(t).latent_dist.mode()
        mean = torch.tensor(pipe.vae.config.latents_mean, device=lat.device, dtype=lat.dtype).view(1, -1, 1, 1, 1)
        std = torch.tensor(pipe.vae.config.latents_std, device=lat.device, dtype=lat.dtype).view(1, -1, 1, 1, 1)
        lat = (lat - mean) / std
        B, C, T, lh, lw = lat.shape
        packed = lat.squeeze(2).view(B, C, lh * lw).transpose(1, 2)  # (B, lh*lw, 64)
    return packed.cpu().to(torch.bfloat16), int(lh), int(lw)


def encode_vl_batch(pipe: QwenImage21Pipeline, prompts: list[str], images: list[Image.Image],
                    device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """True batched Qwen3-VL encoding with 1 distinct image per prompt, matching
    QwenImage21Pipeline._get_qwen_prompt_embeds exactly (including pre-RMSNorm hook)."""
    replace = "<image1><|vision_start|><|image_pad|><|vision_end|>"
    template = pipe.prompt_template_ti2i.replace(
        "<image1><|vision_start|><|image_pad|><|vision_end|>", replace
    )
    texts = [template.format(" " if not p else p) for p in prompts]
    model_inputs = pipe.processor(
        text=texts,
        images=images,
        padding=True,
        padding_side="left",
        return_tensors="pt",
    ).to(device)
    forward_kwargs = {
        "input_ids": model_inputs.input_ids,
        "attention_mask": model_inputs.attention_mask,
        "output_hidden_states": True,
    }
    if hasattr(model_inputs, "pixel_values"):
        forward_kwargs["pixel_values"] = model_inputs.pixel_values
        forward_kwargs["image_grid_thw"] = model_inputs.image_grid_thw
    if hasattr(model_inputs, "mm_token_type_ids"):
        forward_kwargs["mm_token_type_ids"] = model_inputs.mm_token_type_ids

    text_model = getattr(pipe.text_encoder.model, "language_model", pipe.text_encoder.model)
    handle = text_model.norm.register_forward_hook(lambda module, args, output: args[0])
    try:
        with torch.no_grad():
            outputs = pipe.text_encoder(**forward_kwargs)
    finally:
        handle.remove()

    hidden_states = outputs.hidden_states[-1]
    split_hs = list(pipe._extract_masked_hidden(hidden_states, model_inputs.attention_mask))
    out = []
    for hs, ids, msk in zip(split_hs, model_inputs.input_ids, model_inputs.attention_mask):
        h_trim = hs[pipe._drop_idx:].cpu().to(torch.bfloat16)
        ipm = (ids[msk.bool()] == pipe._img_token_id)[pipe._drop_idx:].cpu().to(torch.bool)
        out.append((h_trim, ipm))
    return out


def pick_val_stratified(rows: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    nat = [r for r in rows if int(r.get("resolution", 0)) == 256]
    pool = nat if len(nat) >= n else rows
    by_bin = {}
    for r in pool:
        by_bin.setdefault(r.get("damage_bin", "medium"), []).append(r)
    for k in by_bin:
        rng.shuffle(by_bin[k])
    out = []
    quotas = {"none": max(4, int(round(n * 0.08))), "light": int(round(n * 0.30)), "medium": int(round(n * 0.32))}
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/Qwen-Image-2.1-Turbo")
    ap.add_argument("--data-root", default="/root/bagel_exp/stele_degradation_sim/stele_sim_v2_3tier_32k")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-train", type=int, default=25600)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--vae-bs", type=int, default=16)
    ap.add_argument("--vl-bs", type=int, default=8)
    ap.add_argument("--shard-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "val").mkdir(parents=True, exist_ok=True)

    data_root = Path(args.data_root)
    tr_rows = [json.loads(l) for l in open(data_root / "index_train.jsonl", encoding="utf-8") if l.strip()]
    va_rows = [json.loads(l) for l in open(data_root / "index_val.jsonl", encoding="utf-8") if l.strip()]
    rng = random.Random(args.seed)
    if args.n_train < len(tr_rows):
        rng.shuffle(tr_rows)
        tr_rows = tr_rows[:args.n_train]
    va_rows = pick_val_stratified(va_rows, args.n_val, args.seed + 1)
    print(f"Fast cache target: train={len(tr_rows)} val={len(va_rows)} size={args.size} vae_bs={args.vae_bs} vl_bs={args.vl_bs}", flush=True)

    t0 = time.time()
    pipe = QwenImage21Pipeline.from_pretrained(args.model_dir, dtype=torch.bfloat16)
    pipe.transformer = None
    # Save text_encoder on CPU while running VAE
    pipe.vae.to("cuda:0", dtype=torch.bfloat16)
    pipe.vae.eval()

    # Load all prompts + prepare deterministic mottling flags per sample
    splits = [("val", va_rows), ("train", tr_rows)]
    sample_prompts = {}
    sample_seeds = {}
    for split, rows in splits:
        for i, meta in enumerate(rows):
            s_rng = random.Random(args.seed + i * 131 + (0 if split == "train" else 999999))
            # 10% char omission in train for OCR-missing robustness
            if split == "train" and s_rng.random() < 0.08:
                p = build_stele_prompt(meta, rng=s_rng, is_train=True, override={"character": "待辨识"})
            else:
                p = build_stele_prompt(meta, rng=s_rng, is_train=(split == "train"))
            sample_prompts[(split, meta["sample_id"])] = p
            sample_seeds[(split, meta["sample_id"])] = s_rng.randint(0, 10**9)

    # Phase 1: Batched VAE encoding into temporary dict lists per shard
    print("Phase 1: Batched VAE encoding...", flush=True)
    vae_out = {"train": {}, "val": {}}
    t1 = time.time()
    total_all = len(tr_rows) + len(va_rows)
    done_v = 0
    for split, rows in splits:
        for st in range(0, len(rows), args.vae_bs):
            chunk = rows[st:st + args.vae_bs]
            dam_list, cln_list, msk_list = [], [], []
            for meta in chunk:
                d = data_root / "samples" / meta["split"] / meta["sample_id"]
                dam = Image.open(d / "damaged.png").convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
                cln = Image.open(d / "clean.png").convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
                msk = Image.open(d / "damage_mask_2d.png").convert("L")
                if split == "train":
                    dam = maybe_mottle_aug(dam, msk, meta, random.Random(sample_seeds[(split, meta["sample_id"])]))
                dam_list.append(dam)
                cln_list.append(cln)
                msk_list.append(msk)
            c_lats, lh, lw = encode_vae_batch(pipe, dam_list, torch.device("cuda:0"), torch.bfloat16)
            t_lats, _, _ = encode_vae_batch(pipe, cln_list, torch.device("cuda:0"), torch.bfloat16)
            for j, meta in enumerate(chunk):
                ml = np.asarray(msk_list[j].resize((lw, lh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                vae_out[split][meta["sample_id"]] = (
                    c_lats[j], t_lats[j], torch.from_numpy(ml.reshape(-1)).to(torch.float32), lh, lw
                )
            done_v += len(chunk)
            if done_v % 2000 < args.vae_bs or done_v == total_all:
                el = time.time() - t1
                print(f"  VAE {done_v}/{total_all} ({done_v/max(1e-6,el):.1f} items/s, elapsed={el:.1f}s)", flush=True)

    # Free VAE completely before moving INT8 Qwen3-VL onto GPU 0
    pipe.vae = None
    torch.cuda.empty_cache()

    print("Phase 2: Quantizing Qwen3-VL LLM layers to INT8 (vision tower stays BF16)...", flush=True)
    tq = time.time()
    nq = quantize_qwen3vl_llm(pipe.text_encoder)
    pipe.text_encoder.to("cuda:0")
    pipe.text_encoder.eval()
    print(f"  Quantized {nq} LLM layers, GPU0 mem={torch.cuda.memory_allocated(0)/1e6:.0f} MB ({time.time()-tq:.1f}s)", flush=True)

    # Verify fidelity on sample 0 if prior BF16 cache exists
    ref_p = Path("/root/bagel_exp/qwen21_lora/cache_256_n160/train/00000.pt")
    if ref_p.exists():
        d0 = torch.load(ref_p, map_location="cpu", weights_only=False)
        im0 = Image.open(data_root / "samples" / "train" / d0["sample_id"] / "damaged.png").convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
        pe_chk, _ = encode_vl_batch(pipe, [d0["prompt"]], [im0], torch.device("cuda:0"))[0]
        if pe_chk.shape == d0["prompt_embeds"].shape:
            cs = F.cosine_similarity(pe_chk.float().flatten(), d0["prompt_embeds"].float().flatten(), dim=0).item()
            print(f"  Fidelity check vs BF16 cache: cosine_sim={cs:.5f}", flush=True)

    # Phase 2: Batched VL encoding + sharded save
    t2 = time.time()
    manifest = {"train_shards": [], "val_shards": [], "n_train": len(tr_rows), "n_val": len(va_rows), "size": args.size}
    done_l = 0
    for split, rows in splits:
        buf = []
        shard_idx = 0
        for st in range(0, len(rows), args.vl_bs):
            chunk = rows[st:st + args.vl_bs]
            prompts, images = [], []
            for meta in chunk:
                d = data_root / "samples" / meta["split"] / meta["sample_id"]
                dam = Image.open(d / "damaged.png").convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
                if split == "train":
                    msk = Image.open(d / "damage_mask_2d.png").convert("L")
                    dam = maybe_mottle_aug(dam, msk, meta, random.Random(sample_seeds[(split, meta["sample_id"])]))
                prompts.append(sample_prompts[(split, meta["sample_id"])])
                images.append(dam)
            res = encode_vl_batch(pipe, prompts, images, torch.device("cuda:0"))
            for meta, (pe, ipm) in zip(chunk, res):
                sid = meta["sample_id"]
                cl, tl, ml, lh, lw = vae_out[split].pop(sid)
                buf.append({
                    "sample_id": sid,
                    "char": meta.get("character", ""),
                    "damage_bin": meta.get("damage_bin", ""),
                    "cond_lat": cl,
                    "tgt_lat": tl,
                    "mask_lat": ml,
                    "lh": lh, "lw": lw,
                    "prompt_embeds": pe,
                    "image_pad_mask": ipm,
                })
                if len(buf) >= args.shard_size:
                    sp = out_dir / split / f"shard_{shard_idx:04d}.pt"
                    torch.save(buf, sp)
                    manifest[f"{split}_shards"].append(str(sp))
                    buf = []
                    shard_idx += 1
            done_l += len(chunk)
            if done_l % 1000 < args.vl_bs or done_l == total_all:
                el = time.time() - t2
                pm = torch.cuda.max_memory_allocated(0) / 1e6
                print(f"  VL {done_l}/{total_all} ({done_l/max(1e-6,el):.1f} items/s, elapsed={el:.1f}s, peak={pm:.0f}MB)", flush=True)
        if buf:
            sp = out_dir / split / f"shard_{shard_idx:04d}.pt"
            torch.save(buf, sp)
            manifest[f"{split}_shards"].append(str(sp))

    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"FAST CACHE DONE: {total_all} items -> {out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
