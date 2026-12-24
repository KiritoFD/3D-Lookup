"""Stage 1 (Compact VAE-Only Cache): Cache normalized InternVL-U VAE latents (~26 GB for 102.4K!).

Stores NO VLM hidden states (`enc_hs`, which caused ~340 GB disk bloat & writeback stalls).
During training, `internvlu_lora_train_online.py` runs frozen VLM (4.70 GB BF16, sdpa)
online at ~44 items/s, enabling fresh dynamic prompt randomization every epoch!

Per sample (~260 KB BF16, vs ~3.6 MB full cache = 14x smaller!):
  - `cond_lat`: [16, H/8, W/8] BF16 normalized VAE latent of `damaged.png`
  - `tgt_lat`:  [16, H/8, W/8] BF16 normalized VAE latent of `clean.png`
  - `mask_u8`:  [H/8, W/8] uint8 downsampled `damage_mask_2d.png`
  - `meta`:     compact dict (for dynamic prompt generation & seen/unseen eval)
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
sys.path.insert(0, "/root/Test")

import numpy as np
import torch
from diffusers import AutoencoderKLQwenImage
from PIL import Image


def pick_train_rows(rows: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = list(rows)
    rng.shuffle(out)
    if n <= 0 or n >= len(out):
        return out
    return out[:n]


def pick_val_stratified(rows: list[dict], n: int, seed: int) -> list[dict]:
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


def _compact_meta(m: dict) -> dict:
    return {
        "sample_id": m["sample_id"],
        "split": m["split"],
        "character": m.get("character", ""),
        "char_pool": m.get("char_pool", ""),
        "char_seen_in_train": bool(m.get("char_seen_in_train", True)),
        "damage_bin": m.get("damage_bin", ""),
        "damage_group": m.get("damage_group", ""),
        "condition_scenario": m.get("condition_scenario", ""),
        "physical_damage_types": m.get("physical_damage_types", []),
        "appearance_types": m.get("appearance_types", []),
        "appearance_types_cond": m.get("appearance_types_cond", m.get("appearance_types", [])),
        "severity": m.get("severity", {}),
        "geometry": m.get("geometry", {}),
        "layout": {
            "target_bbox_xyxy": m.get("layout", {}).get("target_bbox_xyxy"),
            "target_bbox_xyxy_cond": m.get("layout", {}).get("target_bbox_xyxy_cond"),
        },
        "resolution": m.get("resolution", 128),
        "loc_mode": m.get("generator_params", {}).get("loc_mode", ""),
    }


def _load_one(args_t):
    data_root, meta, size = args_t
    d = data_root / "samples" / meta["split"] / meta["sample_id"]
    dam = Image.open(d / "damaged.png").convert("RGB")
    cln = Image.open(d / "clean.png").convert("RGB")
    lh = lw = size // 8
    msk = Image.open(d / "damage_mask_2d.png").convert("L").resize((lw, lh), Image.Resampling.BILINEAR)
    if dam.size != (size, size):
        dam = dam.resize((size, size), Image.Resampling.BILINEAR)
    if cln.size != (size, size):
        cln = cln.resize((size, size), Image.Resampling.BILINEAR)
    return _compact_meta(meta), np.asarray(dam, dtype=np.uint8), np.asarray(cln, dtype=np.uint8), np.asarray(msk, dtype=np.uint8)


@torch.no_grad()
def encode_vae_batched(
    vae: AutoencoderKLQwenImage,
    u8_list: list[np.ndarray],
    lat_mean: torch.Tensor,
    lat_std: torch.Tensor,
    vae_bs: int,
    device: torch.device,
) -> torch.Tensor:
    outs = []
    for st in range(0, len(u8_list), vae_bs):
        arr = np.stack(u8_list[st : st + vae_bs], axis=0)
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=device, dtype=torch.bfloat16)
        x = (x / 127.5) - 1.0
        x = x.unsqueeze(2)  # [B, 3, 1, H, W]
        lat = vae.encode(x).latent_dist.mode()
        z = ((lat - lat_mean) / lat_std).squeeze(2)
        outs.append(z.cpu().to(torch.bfloat16))
    return torch.cat(outs, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/InternVL-U")
    ap.add_argument("--data-root", default="/root/bagel_exp/stele_degradation_sim/stele_sim_v3_simkai_sw1_128k")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-train", type=int, default=0, help="0 = ALL train rows (102,400)")
    ap.add_argument("--n-val", type=int, default=512)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--vae-bs", type=int, default=32)
    ap.add_argument("--prep-workers", type=int, default=16)
    ap.add_argument("--shard-size", type=int, default=256)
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
        f"InternVL-U VAE-ONLY cache: train={len(tr_sel)}/{len(tr_rows)} val={len(va_sel)}/{len(va_rows)} "
        f"size={args.size} vae_bs={args.vae_bs} shard_size={args.shard_size}",
        flush=True,
    )

    t0 = time.time()
    vae = AutoencoderKLQwenImage.from_pretrained(args.model_dir, subfolder="vae", torch_dtype=torch.bfloat16)
    vae.to(device).eval()
    z_dim = vae.config.z_dim
    lat_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.bfloat16).view(1, z_dim, 1, 1, 1)
    lat_std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.bfloat16).view(1, z_dim, 1, 1, 1)
    print(f"Loaded VAE only in BF16 (mem={torch.cuda.memory_allocated(device)/1e9:.2f}GB)", flush=True)

    manifest = {
        "cache_type": "vae_only",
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
    done = skipped = 0
    t_work = time.time()

    with ThreadPoolExecutor(max_workers=args.prep_workers) as ex:
        for split, rows in splits:
            n_shards = (len(rows) + args.shard_size - 1) // args.shard_size
            for s_idx in range(n_shards):
                sp = out_dir / split / f"shard_{s_idx:04d}.pt"
                s_rows = rows[s_idx * args.shard_size : (s_idx + 1) * args.shard_size]
                if sp.exists() and sp.stat().st_size > 256 * 1024:
                    manifest[f"{split}_shards"].append(str(sp))
                    done += len(s_rows)
                    skipped += len(s_rows)
                    continue

                loaded = list(ex.map(_load_one, [(data_root, m, args.size) for m in s_rows]))
                dam_u8 = [x[1] for x in loaded]
                cln_u8 = [x[2] for x in loaded]
                c_lats = encode_vae_batched(vae, dam_u8, lat_mean, lat_std, args.vae_bs, device)
                t_lats = encode_vae_batched(vae, cln_u8, lat_mean, lat_std, args.vae_bs, device)

                buf = []
                for j, (cm, _du, _cu, mu8) in enumerate(loaded):
                    buf.append({
                        "meta": cm,
                        "cond_lat": c_lats[j],
                        "tgt_lat": t_lats[j],
                        "mask_u8": torch.from_numpy(mu8.copy()),
                    })
                tmp_sp = sp.with_suffix(".pt.tmp")
                torch.save(buf, tmp_sp)
                tmp_sp.replace(sp)
                manifest[f"{split}_shards"].append(str(sp))
                done += len(s_rows)

                if (s_idx + 1) % 10 == 0 or s_idx == 0 or (s_idx + 1) == n_shards:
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
    print(f"VAE-ONLY CACHE DONE: {total} items -> {out_dir} in {time.time()-t0:.1f}s (skipped={skipped})", flush=True)


if __name__ == "__main__":
    main()
