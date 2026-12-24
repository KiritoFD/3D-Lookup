"""One-shot pure-BF16 cache builder for Qwen-Image-2.1-Turbo 256x256 (128K Stele V3):
  1) VAE-only cache (`cond_lat + tgt_lat + mask_lat`, ~6.8 GB for 102.4K + 256 val)
  2) Exact Prefix-Split `Qwen3-VL-NoViT` pure-BF16 `P0_full` TE cache:
       - Shared 146-token prefix (82 tokens after `drop_idx=64`) stored ONCE (~0.7 MB)!
       - Per-sample suffix (~109 tokens, [L_suf, 4096] BF16) computed via Exact Prefix KV-Cache
         at ~85 prompts/s (~20 min, ~91 GB instead of ~160 GB — 43% smaller disk footprint!).
       - Zero approximation, zero ViT, zero DeepStack, zero lm_head, 100% pure BF16!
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
from safetensors.torch import load_file
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import build_stele_prompt


def _load_sample_arrays(args_tuple):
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
    mp = d / "mask.png"
    if mp.exists():
        mk = Image.open(mp).convert("L")
        if mk.size != (size, size):
            mk = mk.resize((size, size), Image.Resampling.BILINEAR)
        mk_a = np.asarray(mk, dtype=np.float32) / 255.0
    else:
        mk_a = np.clip(np.abs(dam_a[..., 0].astype(np.float32) - cln_a[..., 0].astype(np.float32)) / 255.0 * 3.0, 0.0, 1.0)
    return dam_a, cln_a, mk_a


@torch.no_grad()
def _vae_encode(vae, mean, std, arrs_u8, device):
    t = torch.from_numpy(np.stack(arrs_u8, axis=0)).to(device=device, dtype=torch.bfloat16)
    t = (t / 127.5 - 1.0).permute(0, 3, 1, 2).unsqueeze(2)
    lat = vae.encode(t).latent_dist.mode()
    lat = (lat - mean) / std
    B, C, _T, lh, lw = lat.shape
    return lat.squeeze(2).view(B, C, lh * lw).transpose(1, 2).contiguous().cpu().to(torch.bfloat16), int(lh), int(lw)


def _clone_pkv(base, bs: int) -> DynamicCache:
    c = DynamicCache()
    for li, layer in enumerate(base.layers):
        c.update(
            layer.keys.expand(bs, -1, -1, -1).contiguous(),
            layer.values.expand(bs, -1, -1, -1).contiguous(),
            li,
        )
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/Qwen-Image-2.1-Turbo")
    ap.add_argument("--te-novit-dir", default="/root/models/Qwen3-VL-NoViT")
    ap.add_argument("--data-root", default="/root/bagel_exp/stele_degradation_sim/stele_sim_v3_simkai_sw1_128k")
    ap.add_argument("--out-dir", default="/root/bagel_exp/qwen21_compress/cache_256_128k_bf16_p0")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--n-train", type=int, default=0, help="0 = ALL train rows (102,400)")
    ap.add_argument("--n-val", type=int, default=256)
    ap.add_argument("--vae-bs", type=int, default=64)
    ap.add_argument("--te-bs", type=int, default=16)
    ap.add_argument("--shard-size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--reuse-vae-pt", default="", help="Optional path to saved {train/val: (c, t, m, lh, lw)} dict to skip Phase 1")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "val").mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    size = int(args.size)
    img_tok_count = (size // 16) * (size // 16) // 4

    tr_rows = [json.loads(l) for l in open(data_root / "index_train.jsonl", encoding="utf-8") if l.strip()]
    va_rows = [json.loads(l) for l in open(data_root / "index_val.jsonl", encoding="utf-8") if l.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(tr_rows)
    if args.n_train > 0:
        tr_rows = tr_rows[:args.n_train]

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

    print(f"Building pure-BF16 256² cache: train={len(tr_rows)} val={len(va_sel)} size={size} img_tok={img_tok_count}", flush=True)
    t_all = time.perf_counter()

    # Build exact P0_full prompts
    prompts = {"val": [], "train": []}
    for split, rows in (("val", va_sel), ("train", tr_rows)):
        for i, m in enumerate(rows):
            sr = random.Random(args.seed + i * 131 + (0 if split == "train" else 999999))
            if split == "train" and sr.random() < 0.05:
                p = build_stele_prompt(m, rng=sr, is_train=True, override={"character": "待辨识"})
            else:
                p = build_stele_prompt(m, rng=sr, is_train=(split == "train"))
            prompts[split].append(p)

    # --- Phase 1: Pure BF16 VAE encoding (or instant reuse!) ---
    if args.reuse_vae_pt and Path(args.reuse_vae_pt).exists():
        print(f"\n[Phase 1/2] Reusing saved VAE cache from {args.reuse_vae_pt}...", flush=True)
        vae_data = torch.load(args.reuse_vae_pt, map_location="cpu", weights_only=False)
        for split in ("val", "train"):
            assert vae_data[split][0].shape[0] == (len(va_sel) if split == "val" else len(tr_rows)), f"VAE count mismatch for {split}"
            print(f"  Loaded VAE [{split}]: cond={tuple(vae_data[split][0].shape)} lh={vae_data[split][3]} lw={vae_data[split][4]}", flush=True)
    else:
        print("\n[Phase 1/2] VAE encoding (pure BF16)...", flush=True)
        vae = AutoencoderKLQwenImage21.from_pretrained(args.model_dir, subfolder="vae", dtype=torch.bfloat16).to(device).eval()
        mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
        ex = ThreadPoolExecutor(max_workers=args.workers)

        vae_data = {}
        t1 = time.perf_counter()
        for split, rows in (("val", va_sel), ("train", tr_rows)):
            cs, ts, ms = [], [], []
            lh_r = lw_r = 0
            for st in range(0, len(rows), args.vae_bs):
                sub = rows[st : st + args.vae_bs]
                loaded = list(ex.map(_load_sample_arrays, [(data_root, m, size) for m in sub]))
                cl, lh, lw = _vae_encode(vae, mean, std, [x[0] for x in loaded], device)
                tl, _, _ = _vae_encode(vae, mean, std, [x[1] for x in loaded], device)
                lh_r, lw_r = lh, lw
                mk_t = torch.from_numpy(np.stack([x[2] for x in loaded], axis=0)).unsqueeze(1)
                ml = F.interpolate(mk_t, size=(lh, lw), mode="area").squeeze(1).view(len(sub), lh * lw).to(torch.float16)
                cs.append(cl); ts.append(tl); ms.append(ml)
                done = st + len(sub)
                if done % (args.vae_bs * 128) == 0 or done == len(rows):
                    el = time.perf_counter() - t1
                    rate = done / max(1e-6, el) if split == "train" else 0.0
                    eta = (len(rows) - done) / max(1e-6, rate) if rate > 0 else 0.0
                    print(f"  VAE [{split}] {done:6d}/{len(rows)} ({rate:5.1f} imgs/s, ETA={eta:5.1f}s)", flush=True)
            vae_data[split] = (torch.cat(cs, 0), torch.cat(ts, 0), torch.cat(ms, 0), lh_r, lw_r)
            if split == "val":
                t1 = time.perf_counter()
        ex.shutdown(wait=True)
        del vae
        torch.cuda.empty_cache()

    # --- Phase 2: Pure BF16 Qwen3-VL-NoViT Exact Prefix KV-Cache ---
    print("\n[Phase 2/2] Qwen3-VL-NoViT Exact Prefix KV-Cache encoding (pure BF16)...", flush=True)
    te_dir = Path(args.te_novit_dir)
    meta_te = json.loads((te_dir / "config_novit.json").read_text(encoding="utf-8"))
    tcfg = Qwen3VLTextConfig(**meta_te["text_config"])
    with torch.device("meta"):
        lm = Qwen3VLTextModel(tcfg)
    lm.load_state_dict(load_file(str(te_dir / "model_novit.safetensors"), device="cpu"), strict=True, assign=True)
    lm.rotary_emb = type(lm.rotary_emb)(config=lm.config)  # FP32 inv_freq!
    lm.to(device).eval()

    tok = AutoTokenizer.from_pretrained(str(te_dir))
    pad_id = int(tok.pad_token_id or 151643)
    img_tok_id = int(meta_te["image_token_id"])
    # Match `QwenImage21Pipeline.prompt_template_ti2i` BIT-FOR-BIT (NOT Qwen-Image-2.0!):
    sys_prompt = "Comprehend and analyze the provided prompt."
    sys_str = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
    drop_idx = len(tok.encode(sys_str, add_special_tokens=False))
    tpl_head = f"{sys_str}<|im_start|>user\n<image1>"
    tail_str = "<|im_end|>\n<|im_start|>assistant\n"
    # Shared exact prefix ends right before variable text (works for BOTH intact & damaged prompts!)
    head_ids = tok.encode(tpl_head, add_special_tokens=False)
    img_span = [int(meta_te["vision_start_token_id"])] + [img_tok_id] * img_tok_count + [int(meta_te["vision_end_token_id"])]
    shared_prefix_ids = head_ids + img_span
    pref_len = len(shared_prefix_ids)
    ipm_prefix = torch.tensor([t == img_tok_id for t in shared_prefix_ids[drop_idx:]], dtype=torch.bool)
    print(f"  Template verified: drop_idx={drop_idx} head_len={len(head_ids)} pref_len={pref_len} after_drop={pref_len - drop_idx} img_tok={int(ipm_prefix.sum())}", flush=True)
    assert drop_idx == 14, f"Expected drop_idx=14 for Qwen-Image-2.1, got {drop_idx}"
    assert int(ipm_prefix.sum()) == img_tok_count

    # Pre-encode shared prefix ONCE (with FP32 rotary_emb + exact pre-RMSNorm hook)
    pref_t = torch.tensor([shared_prefix_ids], dtype=torch.long, device=device)
    pref_emb = lm.embed_tokens(pref_t).masked_fill((pref_t == img_tok_id).unsqueeze(-1), 0.0)
    with torch.no_grad():
        hd = lm.norm.register_forward_hook(lambda _m, a, _o: a[0])
        p_out = lm(inputs_embeds=pref_emb, attention_mask=torch.ones_like(pref_t), use_cache=True, output_hidden_states=True)
        hd.remove()
    shared_prefix_hs = p_out.hidden_states[-1][0, drop_idx:].cpu().to(torch.bfloat16).contiguous()
    base_pkv = p_out.past_key_values
    # Save shared prefix tensor ONCE (~0.6 MB!)
    torch.save({
        "prefix_hs": shared_prefix_hs, "ipm_prefix": ipm_prefix,
        "pref_len": pref_len, "drop_idx": drop_idx,
        "sys_prompt": sys_prompt, "tpl_head": tpl_head, "tail_str": tail_str,
    }, out_dir / "shared_prefix.pt")
    print(f"  Saved shared_prefix.pt: hs={tuple(shared_prefix_hs.shape)} ipm_img={int(ipm_prefix.sum())}", flush=True)

    # Parity check exact Prefix-KV vs full forward (both B=1 and right-padded B=4!)
    test_sufs = [tok.encode(prompts["val"][i] + tail_str, add_special_tokens=False) for i in range(min(4, len(prompts["val"])))]
    Bt = len(test_sufs)
    max_ts = max(len(s) for s in test_sufs)
    t_full = torch.full((Bt, pref_len + max_ts), pad_id, dtype=torch.long, device=device)
    t_suf = torch.full((Bt, max_ts), pad_id, dtype=torch.long, device=device)
    fm_t = torch.zeros((Bt, pref_len + max_ts), dtype=torch.long, device=device)
    fm_t[:, :pref_len] = 1
    for i, s in enumerate(test_sufs):
        t_full[i, :pref_len] = pref_t[0]
        t_full[i, pref_len : pref_len + len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        t_suf[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        fm_t[i, pref_len : pref_len + len(s)] = 1
    pos_suf = torch.arange(pref_len, pref_len + max_ts, device=device).unsqueeze(0).expand(Bt, -1)
    with torch.no_grad():
        hd = lm.norm.register_forward_hook(lambda _m, a, _o: a[0])
        yf = lm(inputs_embeds=lm.embed_tokens(t_full).masked_fill((t_full == img_tok_id).unsqueeze(-1), 0.0),
                attention_mask=fm_t, use_cache=False, output_hidden_states=True).hidden_states[-1]
        ys = lm(input_ids=t_suf, attention_mask=fm_t, position_ids=pos_suf,
                cache=_clone_pkv(base_pkv, Bt), use_cache=False, output_hidden_states=True).hidden_states[-1]
        hd.remove()
    diffs, cos_vals = [], []
    for i, s in enumerate(test_sufs):
        a = yf[i, pref_len : pref_len + len(s)].float()
        b = ys[i, : len(s)].float()
        diffs.append((a - b).abs())
        cos_vals.append(float(F.cosine_similarity(a, b, dim=-1).mean().item()))
    pref_diff_max = float(max(d.max().item() for d in diffs))
    pref_diff_mean = float(sum(d.mean().item() for d in diffs) / Bt)
    pref_cos = float(sum(cos_vals) / Bt)
    print(f"  PREFIX-KV parity check (B={Bt}, right-padded): max_abs={pref_diff_max:.4f} mean_abs={pref_diff_mean:.6f} cos={pref_cos:.6f}", flush=True)
    # Also verify prefix itself matches yf[0, drop_idx:pref_len]
    pfx_d = float((yf[0, drop_idx:pref_len].float() - shared_prefix_hs.to(device).float()).abs().max().item())
    print(f"  PREFIX-HS parity check: max_abs={pfx_d:.4f}", flush=True)
    if pref_cos < 0.999 or pref_diff_mean > 0.5:
        raise RuntimeError(f"PREFIX-KV parity FAILED: mean_abs={pref_diff_mean}, cos={pref_cos}")

    manifest = {
        "size": size, "data_root": str(data_root), "te_dir": str(te_dir),
        "n_train": len(tr_rows), "n_val": len(va_sel),
        "sys_prompt": sys_prompt, "drop_idx": drop_idx, "pref_len": pref_len,
        "img_tok_count": img_tok_count,
        "shared_prefix": str(out_dir / "shared_prefix.pt"),
        "train_shards": [], "val_shards": [],
    }

    for split, rows in (("val", va_sel), ("train", tr_rows)):
        c_all, t_all_lat, m_all, lh, lw = vae_data[split]
        plist = prompts[split]
    # Tokenize suffixes once on CPU (super fast!)
        sufs = [tok.encode(p + tail_str, add_special_tokens=False) for p in plist]
        if split == "train":
            lens = [len(s) for s in sufs]
            print(f"  TE [{split}] suffix len stats: min={min(lens)} p50={sorted(lens)[len(lens)//2]} p99={sorted(lens)[int(len(lens)*0.99)]} max={max(lens)}", flush=True)
        shard_buf = []
        shard_idx = 0
        t2 = time.perf_counter()
        # Process in batches sorted locally by length? Wait: keep order shuffled, small pad overhead (~4-8 tok)!
        for st in range(0, len(rows), args.te_bs):
            ed = min(len(rows), st + args.te_bs)
            B = ed - st
            sub_s = sufs[st:ed]
            max_sl = max(len(x) for x in sub_s)
            suf_t = torch.full((B, max_sl), pad_id, dtype=torch.long, device=device)
            fm = torch.zeros((B, pref_len + max_sl), dtype=torch.long, device=device)
            fm[:, :pref_len] = 1
            for i, s in enumerate(sub_s):
                suf_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                fm[i, pref_len : pref_len + len(s)] = 1
            pos_ids = torch.arange(pref_len, pref_len + max_sl, device=device).unsqueeze(0).expand(B, -1)
            with torch.no_grad():
                hd = lm.norm.register_forward_hook(lambda _m, a, _o: a[0])
                hs_s = lm(
                    input_ids=suf_t, attention_mask=fm, position_ids=pos_ids,
                    cache=_clone_pkv(base_pkv, B), use_cache=False, output_hidden_states=True,
                ).hidden_states[-1].cpu().to(torch.bfloat16)
                hd.remove()
            for i in range(B):
                idx = st + i
                sl = len(sub_s[i])
                # CRITICAL: .clone() detaches each tensor from the giant shared parent storage!
                shard_buf.append({
                    "cond_lat": c_all[idx].clone(),
                    "tgt_lat": t_all_lat[idx].clone(),
                    "mask_lat": m_all[idx].clone(),
                    "suf_pe": hs_s[i, :sl].clone(),
                    "lh": lh, "lw": lw,
                    "damage_bin": rows[idx].get("damage_bin", "medium"),
                    "sample_id": rows[idx]["sample_id"],
                })
            if len(shard_buf) >= args.shard_size or ed == len(rows):
                sp = out_dir / split / f"shard_{shard_idx:04d}.pt"
                torch.save(shard_buf, sp)
                if shard_idx == 0:
                    sb = sp.stat().st_size
                    print(f"  Shard sanity [{split}]: {sp.name} = {sb/1e6:.1f} MB ({len(shard_buf)} items)", flush=True)
                    assert sb < 1_500_000_000, f"Storage leak detected! {sp.name} is {sb/1e9:.2f} GB"
                manifest[f"{split}_shards"].append(str(sp))
                shard_buf = []
                shard_idx += 1
            if ed % (args.te_bs * 128) == 0 or ed == len(rows):
                el = time.perf_counter() - t2
                rate = ed / max(1e-6, el)
                eta = (len(rows) - ed) / max(1e-6, rate)
                print(f"  TE [{split}] {ed:6d}/{len(rows)} ({rate:5.1f} prompts/s, ETA={eta:5.1f}s)", flush=True)

    manifest["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"ALL_CACHE_DONE in {manifest['elapsed_s']}s -> {out_dir}/manifest.json", flush=True)


if __name__ == "__main__":
    main()
