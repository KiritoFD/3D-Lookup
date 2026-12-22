"""Stage 1 (V3): Exact pipeline-aligned cache builder for Qwen-Image-2.1-Turbo LoRA.

Fixes over V2 cache:
  1) Uses V3 fracture-floor dataset directly (no fake V2 mottle overlay hack).
  2) Defaults to native `512x512` (32x32=1024 latent tokens vs coarse 16x16 at 256).
  3) Matches `pipeline_qwenimage21.py` bit-for-bit:
       - RGBA fed to VAE
       - RGBA composited over white fed to Qwen3-VL
       - pre-RMSNorm hidden_states[-1] hook
       - left-padding during VL forward, trimmed after `_drop_idx`
  4) Upsamples `intact` samples (~10% share) for sharp identity preservation.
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


def flatten_for_vl(im: Image.Image) -> Image.Image:
    if im.mode == "RGBA":
        white = Image.new("RGB", im.size, (255, 255, 255))
        white.paste(im, mask=im.getchannel("A"))
        return white
    return im.convert("RGB")


def encode_vae_batch(pipe: QwenImage21Pipeline, pil_imgs: list[Image.Image],
                     device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, int, int]:
    arrs = [np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0 for im in pil_imgs]
    t = torch.from_numpy(np.stack(arrs, axis=0) * 2.0 - 1.0).permute(0, 3, 1, 2).unsqueeze(2)
    t = t.to(device=device, dtype=dtype)
    with torch.no_grad():
        lat = pipe.vae.encode(t).latent_dist.mode()
        mean = torch.tensor(pipe.vae.config.latents_mean, device=lat.device, dtype=lat.dtype).view(1, -1, 1, 1, 1)
        std = torch.tensor(pipe.vae.config.latents_std, device=lat.device, dtype=lat.dtype).view(1, -1, 1, 1, 1)
        lat = (lat - mean) / std
        B, C, T, lh, lw = lat.shape
        packed = lat.squeeze(2).view(B, C, lh * lw).transpose(1, 2)
    return packed.cpu().to(torch.bfloat16), int(lh), int(lw)


def encode_vl_batch(pipe: QwenImage21Pipeline, prompts: list[str], images: list[Image.Image],
                    device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    replace = "<image1><|vision_start|><|image_pad|><|vision_end|>"
    template = pipe.prompt_template_ti2i.replace(
        "<image1><|vision_start|><|image_pad|><|vision_end|>", replace
    )
    texts = [template.format(" " if not p else p) for p in prompts]
    vl_imgs = [flatten_for_vl(im) for im in images]
    model_inputs = pipe.processor(
        text=texts,
        images=vl_imgs,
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


def pick_stratified(rows: list[dict], n: int, seed: int, intact_frac: float = 0.10,
                    prefer_256: bool = True) -> list[dict]:
    rng = random.Random(seed)
    nat = [r for r in rows if int(r.get("resolution", 0)) == 256] if prefer_256 else []
    pool = nat if len(nat) >= int(n * 0.9) else rows
    by_bin = {}
    for r in pool:
        by_bin.setdefault(r.get("damage_bin", "medium"), []).append(r)
    for k in by_bin:
        rng.shuffle(by_bin[k])
    q_none = max(4, int(round(n * intact_frac)))
    q_light = int(round((n - q_none) * 0.32))
    q_med = int(round((n - q_none) * 0.36))
    q_sev = n - q_none - q_light - q_med
    out = []
    for b, q in (("none", q_none), ("light", q_light), ("medium", q_med), ("severe", q_sev)):
        cand = by_bin.get(b, [])
        if not cand:
            continue
        if len(cand) >= q:
            out.extend(cand[:q])
        else:
            # Upsample scarce intact samples cleanly
            reps = (q // len(cand)) + 1
            out.extend((cand * reps)[:q])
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
    ap.add_argument("--data-root", default="/root/bagel_exp/stele_degradation_sim/stele_sim_v3_32k")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=80)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--vae-bs", type=int, default=8)
    ap.add_argument("--vl-bs", type=int, default=4)
    ap.add_argument("--shard-size", type=int, default=64)
    ap.add_argument("--intact-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "val").mkdir(parents=True, exist_ok=True)

    data_root = Path(args.data_root)
    tr_rows = [json.loads(l) for l in open(data_root / "index_train.jsonl", encoding="utf-8") if l.strip()]
    va_rows = [json.loads(l) for l in open(data_root / "index_val.jsonl", encoding="utf-8") if l.strip()]
    tr_sel = pick_stratified(tr_rows, args.n_train, args.seed, intact_frac=args.intact_frac)
    va_sel = pick_stratified(va_rows, args.n_val, args.seed + 1, intact_frac=args.intact_frac)
    print(f"V3 cache target: train={len(tr_sel)} val={len(va_sel)} size={args.size} "
          f"vae_bs={args.vae_bs} vl_bs={args.vl_bs}", flush=True)

    t0 = time.time()
    pipe = QwenImage21Pipeline.from_pretrained(args.model_dir, dtype=torch.bfloat16)
    pipe.transformer = None
    pipe.vae.to("cuda:0", dtype=torch.bfloat16)
    pipe.vae.eval()

    splits = [("val", va_sel), ("train", tr_sel)]
    prompts_map = {}
    for split, rows in splits:
        for i, meta in enumerate(rows):
            sr = random.Random(args.seed + i * 131 + (0 if split == "train" else 999999))
            if split == "train" and sr.random() < 0.08:
                p = build_stele_prompt(meta, rng=sr, is_train=True, override={"character": "待辨识"})
            else:
                p = build_stele_prompt(meta, rng=sr, is_train=(split == "train"))
            prompts_map[(split, i)] = p

    print("Phase 1: Batched RGBA VAE encoding...", flush=True)
    vae_out = {"train": {}, "val": {}}
    total_all = len(tr_sel) + len(va_sel)
    done_v = 0
    t1 = time.time()
    for split, rows in splits:
        for st in range(0, len(rows), args.vae_bs):
            chunk = rows[st:st + args.vae_bs]
            dam_list, cln_list, msk_list = [], [], []
            for meta in chunk:
                d = data_root / "samples" / meta["split"] / meta["sample_id"]
                dam = Image.open(d / "damaged.png").convert("RGBA").resize((args.size, args.size), Image.Resampling.BILINEAR)
                cln = Image.open(d / "clean.png").convert("RGBA").resize((args.size, args.size), Image.Resampling.BILINEAR)
                msk = Image.open(d / "damage_mask_2d.png").convert("L")
                dam_list.append(dam)
                cln_list.append(cln)
                msk_list.append(msk)
            c_lats, lh, lw = encode_vae_batch(pipe, dam_list, torch.device("cuda:0"), torch.bfloat16)
            t_lats, _, _ = encode_vae_batch(pipe, cln_list, torch.device("cuda:0"), torch.bfloat16)
            for j, meta in enumerate(chunk):
                ml = np.asarray(msk_list[j].resize((lw, lh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                vae_out[split][st + j] = (
                    c_lats[j], t_lats[j], torch.from_numpy(ml.reshape(-1)).to(torch.float32), lh, lw
                )
            done_v += len(chunk)
            if done_v % 500 < args.vae_bs or done_v == total_all:
                el = time.time() - t1
                print(f"  VAE {done_v}/{total_all} ({done_v/max(1e-6,el):.1f} items/s, elapsed={el:.1f}s)", flush=True)

    pipe.vae = None
    torch.cuda.empty_cache()

    print("Phase 2: INT8 Qwen3-VL LLM (vision tower BF16) encoding...", flush=True)
    nq = quantize_qwen3vl_llm(pipe.text_encoder)
    pipe.text_encoder.to("cuda:0")
    pipe.text_encoder.eval()
    print(f"  Quantized {nq} LLM layers, GPU0 mem={torch.cuda.memory_allocated(0)/1e6:.0f} MB", flush=True)

    t2 = time.time()
    manifest = {"train_shards": [], "val_shards": [], "n_train": len(tr_sel), "n_val": len(va_sel),
                "size": args.size, "data_root": str(data_root)}
    done_l = 0
    for split, rows in splits:
        buf = []
        shard_idx = 0
        for st in range(0, len(rows), args.vl_bs):
            chunk = rows[st:st + args.vl_bs]
            prompts, images = [], []
            for j, meta in enumerate(chunk):
                d = data_root / "samples" / meta["split"] / meta["sample_id"]
                dam = Image.open(d / "damaged.png").convert("RGBA").resize((args.size, args.size), Image.Resampling.BILINEAR)
                prompts.append(prompts_map[(split, st + j)])
                images.append(dam)
            res = encode_vl_batch(pipe, prompts, images, torch.device("cuda:0"))
            for j, (meta, (pe, ipm)) in enumerate(zip(chunk, res)):
                cl, tl, ml, lh, lw = vae_out[split].pop(st + j)
                buf.append({
                    "sample_id": meta["sample_id"],
                    "char": meta.get("character", ""),
                    "damage_bin": meta.get("damage_bin", ""),
                    "scenario": meta.get("condition_scenario", ""),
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
            if done_l % 250 < args.vl_bs or done_l == total_all:
                el = time.time() - t2
                pm = torch.cuda.max_memory_allocated(0) / 1e6
                print(f"  VL {done_l}/{total_all} ({done_l/max(1e-6,el):.1f} items/s, elapsed={el:.1f}s, peak={pm:.0f}MB)", flush=True)
        if buf:
            sp = out_dir / split / f"shard_{shard_idx:04d}.pt"
            torch.save(buf, sp)
            manifest[f"{split}_shards"].append(str(sp))

    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"V3 CACHE DONE: {total_all} items -> {out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
