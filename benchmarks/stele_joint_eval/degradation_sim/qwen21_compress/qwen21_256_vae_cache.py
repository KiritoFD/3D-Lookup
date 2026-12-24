"""Fast compact VAE-only cache builder for 256x256 (128K Stele V3 dataset).

At 256x256 (16x16 = 256 latent tokens, C=64 BF16):
  - `cond_lat + tgt_lat + mask_lat` = ~66 KB / sample
  - ALL 102,400 train + 256 val = ONLY ~6.8 GB total disk (zero I/O stall!)
  - Stores compact metadata (char, bbox, damage_bin) so the online visionless
    `Qwen3-VL-NoViT` TE can build compact prompts dynamically every epoch!
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg21-pkgs")
sys.path.insert(0, "/root/Test")

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLQwenImage21
from PIL import Image


def _load_sample_arrays(args_tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    data_root, meta, size = args_tuple
    d = data_root / "samples" / meta["split"] / meta["sample_id"]
    dam = Image.open(d / "damaged.png").convert("RGBA")
    cln = Image.open(d / "clean.png").convert("RGBA")
    if dam.size != (size, size):
        dam = dam.resize((size, size), Image.Resampling.BILINEAR)
    if cln.size != (size, size):
        cln = cln.resize((size, size), Image.Resampling.BILINEAR)
    dam_a = np.asarray(dam, dtype=np.uint8)
    cln_a = np.asarray(cln, dtype=np.uint8)

    # Damage mask in [0, 1] (fallback to |dam - cln| if mask.png absent)
    mp = d / "mask.png"
    if mp.exists():
        mk = Image.open(mp).convert("L")
        if mk.size != (size, size):
            mk = mk.resize((size, size), Image.Resampling.BILINEAR)
        mk_a = np.asarray(mk, dtype=np.float32) / 255.0
    else:
        mk_a = np.clip(np.abs(dam_a[..., 0].astype(np.float32) - cln_a[..., 0].astype(np.float32)) / 255.0 * 3.0, 0.0, 1.0)

    info = {
        "sample_id": meta["sample_id"],
        "split": meta["split"],
        "character": meta.get("character", ""),
        "damage_bin": meta.get("damage_bin", "medium"),
        "damage_group": meta.get("damage_group", ""),
        "resolution": int(meta.get("resolution", size)),
        "bbox": (meta.get("layout", {}).get("target_bbox_xyxy_cond")
                 or meta.get("layout", {}).get("target_bbox_xyxy") or []),
        "seen": int(bool(meta.get("char_seen_in_train", True))),
    }
    return dam_a, cln_a, mk_a, info


@torch.no_grad()
def _encode_batch(vae, mean, std, arrs_u8: list[np.ndarray], device: torch.device) -> tuple[torch.Tensor, int, int]:
    t = torch.from_numpy(np.stack(arrs_u8, axis=0)).to(device=device, dtype=torch.bfloat16)
    t = (t / 127.5 - 1.0).permute(0, 3, 1, 2).unsqueeze(2)
    lat = vae.encode(t).latent_dist.mode()
    lat = (lat - mean) / std
    B, C, _T, lh, lw = lat.shape
    packed = lat.squeeze(2).view(B, C, lh * lw).transpose(1, 2).contiguous()
    return packed.cpu().to(torch.bfloat16), int(lh), int(lw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/Qwen-Image-2.1-Turbo")
    ap.add_argument("--data-root", default="/root/bagel_exp/stele_degradation_sim/stele_sim_v3_simkai_sw1_128k")
    ap.add_argument("--out-dir", default="/root/bagel_exp/qwen21_compress/vae_cache_256_128k")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--n-train", type=int, default=0, help="0 = ALL train rows (102,400)")
    ap.add_argument("--n-val", type=int, default=256)
    ap.add_argument("--vae-bs", type=int, default=64)
    ap.add_argument("--shard-size", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "val").mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)
    device = torch.device("cuda:0")

    tr_rows = [json.loads(l) for l in open(data_root / "index_train.jsonl", encoding="utf-8") if l.strip()]
    va_rows = [json.loads(l) for l in open(data_root / "index_val.jsonl", encoding="utf-8") if l.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(tr_rows)
    if args.n_train > 0:
        tr_rows = tr_rows[:args.n_train]

    # Balanced val subset (mix tiers + seen/unseen)
    rng_v = random.Random(args.seed + 1)
    by_b = {}
    for r in va_rows:
        by_b.setdefault((r.get("damage_bin", "medium"), int(bool(r.get("char_seen_in_train", True)))), []).append(r)
    for v in by_b.values():
        rng_v.shuffle(v)
    va_sel = []
    keys = sorted(by_b.keys())
    while len(va_sel) < min(args.n_val, len(va_rows)):
        progressed = False
        for k in keys:
            if by_b[k] and len(va_sel) < args.n_val:
                va_sel.append(by_b[k].pop())
                progressed = True
        if not progressed:
            break

    print(f"Building VAE-only cache: train={len(tr_rows)} val={len(va_sel)} size={args.size} vae_bs={args.vae_bs} shard={args.shard_size}", flush=True)
    vae = AutoencoderKLQwenImage21.from_pretrained(args.model_dir, subfolder="vae", dtype=torch.bfloat16).to(device).eval()
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)

    manifest = {"size": args.size, "data_root": str(data_root), "n_train": len(tr_rows), "n_val": len(va_sel), "train_shards": [], "val_shards": []}
    t0 = time.perf_counter()
    ex = ThreadPoolExecutor(max_workers=args.workers)

    for split, rows in (("val", va_sel), ("train", tr_rows)):
        shard_buf = []
        shard_idx = 0
        lh_rec = lw_rec = None
        done = 0
        t_sp = time.perf_counter()
        for st in range(0, len(rows), args.vae_bs):
            sub = rows[st : st + args.vae_bs]
            loaded = list(ex.map(_load_sample_arrays, [(data_root, m, args.size) for m in sub]))
            dam_l = [x[0] for x in loaded]
            cln_l = [x[1] for x in loaded]
            mk_l = [x[2] for x in loaded]
            info_l = [x[3] for x in loaded]
            c_lat, lh, lw = _encode_batch(vae, mean, std, dam_l, device)
            t_lat, _, _ = _encode_batch(vae, mean, std, cln_l, device)
            lh_rec, lw_rec = lh, lw
            mk_t = torch.from_numpy(np.stack(mk_l, axis=0)).unsqueeze(1)
            mk_lat = F.interpolate(mk_t, size=(lh, lw), mode="area").squeeze(1).view(len(sub), lh * lw).to(torch.float16)
            for i in range(len(sub)):
                shard_buf.append({
                    "cond_lat": c_lat[i],
                    "tgt_lat": t_lat[i],
                    "mask_lat": mk_lat[i],
                    "lh": lh,
                    "lw": lw,
                    **info_l[i],
                })
            done += len(sub)
            if len(shard_buf) >= args.shard_size or done == len(rows):
                sp = out_dir / split / f"shard_{shard_idx:04d}.pt"
                torch.save(shard_buf, sp)
                manifest[f"{split}_shards"].append(str(sp))
                shard_buf = []
                shard_idx += 1
            if done % (args.vae_bs * 64) == 0 or done == len(rows):
                el = time.perf_counter() - t_sp
                rate = done / max(1e-6, el)
                eta = (len(rows) - done) / max(1e-6, rate)
                print(f"  [{split}] {done:6d}/{len(rows)} ({rate:6.1f} imgs/s, ETA={eta:5.1f}s, lh={lh_rec}x{lw_rec})", flush=True)

    ex.shutdown(wait=True)
    manifest["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"VAE_CACHE_DONE in {manifest['elapsed_s']}s -> {out_dir}/manifest.json", flush=True)


if __name__ == "__main__":
    main()
