"""Stage 2 (VAE-Cached + Online VLM): Pure-BF16 LoRA trainer for InternVL-U.

Best of both worlds on a single RTX 4090 (24 GB):
  - Loads compact VAE-only cache (~26 GB total for ALL 102,400 train + 512 val samples —
    14x smaller than caching 370 GB of VLM hidden states, zero disk write stalls!).
  - Runs frozen VLM (Qwen3-1.7B + InternViT, 4.70 GB BF16, `sdpa`) ONLINE in `torch.no_grad()`
    using the exact fast template tokenizer (16/16 verified match vs `pipe.processor`) and
    GPU bicubic `448x448` resize.
  - Dynamic prompt randomization on every epoch (`unknown_char_prob`, `text_drop_prob`).
  - Trains `generation_decoder` (`3.81 GB` BF16, Rank-64 dual-stream attn LoRA, `fast_sdpa=20`)
    with shifted logit-normal flow matching (`flow_shift=3.0`, `timestep = sigma * 1000.0`).
  - Full checkpoint/resume support (`state_latest.pt`, `state_step_XXXXX.pt`, `--total-steps`).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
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
    ATTN_LORA_SUFFIXES,
    ATTN_MLP_LORA_SUFFIXES,
    enable_fast_sdpa_for_decoder,
    enable_vlm_sdpa_if_needed,
    inject_bf16_lora,
    sample_shifted_logit_normal_sigmas,
    save_lora_safetensors,
)
from benchmarks.stele_joint_eval.degradation_sim.internvlu_lora_cache import (
    build_fast_cond_template,
)
from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import (
    build_stele_prompt,
)


def _load_dam_448(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if im.size != (448, 448):
        im = im.resize((448, 448), Image.Resampling.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


class VaeShardStreamer:
    def __init__(self, shard_paths: list[str], data_root: Path, seed: int = 42, prefetch_shards: int = 4):
        self.shard_paths = list(shard_paths)
        self.data_root = data_root
        self.rng = random.Random(seed)
        self.pool: list[dict] = []
        self.order: list[str] = []
        self.idx = 0
        self.prefetch_shards = prefetch_shards

    def state_dict(self) -> dict:
        return {
            "order": list(self.order),
            "idx": int(self.idx),
            "rng_state": self.rng.getstate(),
        }

    def load_state_dict(self, sd: dict) -> None:
        self.order = list(sd.get("order", []))
        self.idx = int(sd.get("idx", 0))
        if "rng_state" in sd:
            self.rng.setstate(sd["rng_state"])
        self.pool = []

    def _refill(self):
        if self.idx >= len(self.order):
            self.order = list(self.shard_paths)
            self.rng.shuffle(self.order)
            self.idx = 0
        take = self.order[self.idx : self.idx + self.prefetch_shards]
        self.idx += len(take)
        new_items: list[dict] = []
        for p in take:
            new_items.extend(torch.load(p, map_location="cpu", weights_only=False))
        self.rng.shuffle(new_items)
        self.pool.extend(new_items)

    def next_batch(self, bs: int) -> list[dict]:
        while len(self.pool) < bs:
            self._refill()
        batch = self.pool[:bs]
        del self.pool[:bs]
        return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/InternVL-U")
    ap.add_argument("--cache-dir", required=True, help="VAE-only cache dir (manifest.json)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--with-mlp", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=24000)
    ap.add_argument("--total-steps", type=int, default=0)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--flow-shift", type=float, default=3.0)
    ap.add_argument("--mask-weight", type=float, default=0.6)
    ap.add_argument("--x0-l1-weight", type=float, default=0.15)
    ap.add_argument("--intact-weight", type=float, default=1.5)
    ap.add_argument("--unknown-char-prob", type=float, default=0.06)
    ap.add_argument("--text-drop-prob", type=float, default=0.08)
    ap.add_argument("--grad-checkpointing", action="store_true", default=False)
    ap.add_argument("--no-grad-checkpointing", action="store_true")
    ap.add_argument("--io-workers", type=int, default=8)
    ap.add_argument("--resume", default="")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--save-state-every", type=int, default=1000)
    ap.add_argument("--keep-state-at", default="12000,16000,20000,24000")
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)

    manifest = json.loads((Path(args.cache_dir) / "manifest.json").read_text(encoding="utf-8"))
    data_root = Path(manifest["data_root"])
    size = int(manifest["size"])
    lh = lw = size // 8
    val_items: list[dict] = []
    for p in manifest["val_shards"]:
        val_items.extend(torch.load(p, map_location="cpu", weights_only=False))
    print(f"VAE-only Cache: n_train={manifest['n_train']} n_val={len(val_items)} size={size} data={data_root}", flush=True)

    t0 = time.time()
    pipe = InternVLUPipeline.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16)
    # Drop VAE completely during training (all latents are cached!)
    pipe.vae.cpu()
    llm_attn = enable_vlm_sdpa_if_needed(pipe)
    prefix_ids, suffix_ids, pad_id = build_fast_cond_template(pipe, size)
    pipe.vlm.to(device).eval()
    for p in pipe.vlm.parameters():
        p.requires_grad_(False)

    gen_dec = pipe.generation_decoder
    n_sdpa = enable_fast_sdpa_for_decoder(gen_dec.decoder)
    suffixes = ATTN_MLP_LORA_SUFFIXES if args.with_mlp else ATTN_LORA_SUFFIXES
    lora_names = inject_bf16_lora(
        gen_dec.decoder,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        target_suffixes=suffixes,
    )
    gen_dec.to(device)
    use_gc = bool(args.grad_checkpointing and not args.no_grad_checkpointing)
    if use_gc:
        gen_dec.decoder.gradient_checkpointing = True
        gen_dec.decoder._gradient_checkpointing_func = partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
    else:
        gen_dec.decoder.gradient_checkpointing = False

    img_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    img_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    lora_params = [p for p in gen_dec.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in lora_params)
    print(
        f"Online VLM ({llm_attn}) + BF16 LoRA ({len(lora_names)} layers, rank={args.rank}, "
        f"trainable={n_train/1e6:.2f}M, gc={use_gc}, fast_sdpa={n_sdpa}) "
        f"mem={torch.cuda.memory_allocated(device)/1e9:.2f}GB ({time.time()-t0:.1f}s)",
        flush=True,
    )

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=args.weight_decay, fused=True)
    schedule_steps = int(args.total_steps) if args.total_steps > 0 else int(args.max_steps)
    keep_state_steps = {int(x) for x in args.keep_state_at.split(",") if x.strip()}

    def lr_mult(s: int) -> float:
        if s < args.warmup_steps:
            return float(s + 1) / float(max(1, args.warmup_steps))
        p = float(s - args.warmup_steps) / float(max(1, schedule_steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult)
    val_sigmas = [0.95, 0.80, 0.55, 0.30]
    io_pool = ThreadPoolExecutor(max_workers=args.io_workers)

    @torch.no_grad()
    def encode_online_cond(items: list[dict], is_train: bool, text_drop_prob: float):
        B = len(items)
        paths = [data_root / "samples" / it["meta"]["split"] / it["meta"]["sample_id"] / "damaged.png" for it in items]
        dam_u8 = list(io_pool.map(_load_dam_448, paths))
        dam_f = torch.from_numpy(np.stack(dam_u8, axis=0)).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
        pv = ((dam_f - img_mean) / img_std).to(torch.bfloat16)

        prompts = []
        drop_flags = []
        for it in items:
            m = it["meta"]
            if is_train and random.random() < args.unknown_char_prob:
                p = build_stele_prompt(m, rng=random, is_train=True, override={"character": "待辨识"})
            else:
                p = build_stele_prompt(m, rng=(random if is_train else None), is_train=is_train)
            prompts.append(p)
            drop_flags.append(bool(text_drop_prob > 0.0 and random.random() < text_drop_prob))

        all_ids = [prefix_ids + pipe.tokenizer.encode(p, add_special_tokens=False) + suffix_ids for p in prompts]
        ml = max(len(a) for a in all_ids)
        ids_t = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
        am_t = torch.zeros((B, ml), dtype=torch.long, device=device)
        for i, a in enumerate(all_ids):
            ids_t[i, : len(a)] = torch.tensor(a, dtype=torch.long, device=device)
            am_t[i, : len(a)] = 1

        out = pipe.vlm.generate_hidden_states(input_ids=ids_t, attention_mask=am_t, pixel_values=pv)
        # Dummy pvg tensor shape only needed by `_prepare_diffusion_inputs` when passing cond_lat via cache.
        cond_lats_stack = torch.stack([it["cond_lat"] for it in items], dim=0).to(device, dtype=torch.bfloat16)
        grid = torch.tensor([[1, lh, lw]] * (2 * B), device=device, dtype=torch.long)
        flags = torch.tensor([0, 1] * B, device=device, dtype=torch.long)
        # Build diffusion inputs without touching pixel_values_gen (we replace conditional_input with cached VAE latents!).
        vlm_hs = [out.hidden_states[i].view(B, ml, -1) for i in gen_dec.config.vlm_select_layer]
        vlm_hs = torch.cat(vlm_hs, dim=-1)
        state_mask = pipe._prepare_hidden_state_mask(
            input_ids=ids_t, attention_mask=am_t, generation_flags=flags, padding_type="pad"
        )
        selected = ids_t == pipe.vlm.img_context_token_id
        enc_hs_list = []
        enc_im_list = []
        for i, s in enumerate(state_mask):
            hs_i = vlm_hs[s]
            im_i = selected[s]
            if drop_flags[i]:
                hs_i = hs_i.clone()
                hs_i[~im_i] = 0.0
            enc_hs_list.append(hs_i)
            enc_im_list.append(im_i)

        fhw_list = [torch.tensor([[1, 16, 16]], device=device, dtype=torch.long) for _ in range(B)]
        orig_max = gen_dec.config.max_sequence_length
        tight_len = ((max(t.shape[0] for t in enc_hs_list) + 15) // 16) * 16
        gen_dec.config.max_sequence_length = min(orig_max, tight_len)
        try:
            enc_hs_pad, enc_attn_mask, enc_img_mask_pad = gen_dec.prepare_forward_input(
                enc_hs_list, encoder_image_token_mask=enc_im_list
            )
        finally:
            gen_dec.config.max_sequence_length = orig_max

        cond_list = [cond_lats_stack[i : i + 1] for i in range(B)]
        tgt_lat = torch.stack([it["tgt_lat"] for it in items], dim=0).to(device, dtype=torch.bfloat16)
        msk_lat = torch.stack([it["mask_u8"] for it in items], dim=0).unsqueeze(1).to(device, dtype=torch.float32) / 255.0
        is_intact = torch.tensor(
            [1.0 if it["meta"].get("damage_bin") == "none" else 0.0 for it in items],
            device=device, dtype=torch.float32,
        ).view(B, 1, 1, 1)
        return cond_list, tgt_lat, msk_lat, is_intact, enc_hs_pad, enc_attn_mask, enc_img_mask_pad, fhw_list

    def _lora_state_dict():
        sd = {}
        for name, mod in gen_dec.decoder.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                sd[f"{name}.lora_A"] = mod.lora_A.detach().cpu()
                sd[f"{name}.lora_B"] = mod.lora_B.detach().cpu()
        return sd

    def _load_lora_state_dict(sd: dict):
        with torch.no_grad():
            for name, mod in gen_dec.decoder.named_modules():
                if hasattr(mod, "lora_A") and f"{name}.lora_A" in sd:
                    mod.lora_A.copy_(sd[f"{name}.lora_A"].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                    mod.lora_B.copy_(sd[f"{name}.lora_B"].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))

    def save_full_state(path: Path, cur_step: int, streamer_obj: VaeShardStreamer):
        tmp = path.with_suffix(".pt.tmp")
        torch.save({
            "step": int(cur_step),
            "schedule_steps": int(schedule_steps),
            "rank": args.rank,
            "alpha": args.alpha,
            "with_mlp": args.with_mlp,
            "lora": _lora_state_dict(),
            "opt": opt.state_dict(),
            "lr_sched": lr_sched.state_dict(),
            "streamer": streamer_obj.state_dict(),
            "py_rng": random.getstate(),
            "np_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device),
        }, tmp)
        tmp.replace(path)

    @torch.no_grad()
    def eval_val_loss():
        gen_dec.eval()
        fm_losses, x0_losses = [], []
        gen = torch.Generator(device=device).manual_seed(42)
        eval_bs = min(max(1, args.batch_size), max(1, len(val_items)))
        for st in range(0, len(val_items), eval_bs):
            sub = val_items[st : st + eval_bs]
            cond_list, tgt_lat, _, _, enc_hs, enc_am, enc_im, fhw_list = encode_online_cond(
                sub, is_train=False, text_drop_prob=0.0
            )
            B = tgt_lat.shape[0]
            for s in val_sigmas:
                noise = torch.randn(tgt_lat.shape, generator=gen, device=device, dtype=torch.float32)
                ts = torch.full((B,), s * 1000.0, device=device, dtype=torch.bfloat16)
                zt = ((1.0 - s) * tgt_lat.float() + s * noise).to(torch.bfloat16)
                v_tgt = noise - tgt_lat.float()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    vp = gen_dec.decoder(
                        zt, encoder_hidden_states=enc_hs, encoder_attention_mask=enc_am,
                        encoder_image_token_mask=enc_im, image_fhw_cond=fhw_list,
                        timestep=ts, conditional_input=cond_list, padding_type="pad", return_dict=False,
                    )[0]
                vp_f = vp.float()
                fm_losses.append(float(((vp_f - v_tgt) ** 2).mean().item()))
                x0_hat = zt.float() - s * vp_f
                x0_losses.append(float((x0_hat - tgt_lat.float()).abs().mean().item()))
        gen_dec.train()
        return round(float(np.mean(fm_losses)), 5), round(float(np.mean(x0_losses)), 5)

    streamer = VaeShardStreamer(manifest["train_shards"], data_root=data_root, seed=args.seed)
    step = 0
    if args.resume:
        rp = Path(args.resume)
        print(f"RESUMING from {rp} ...", flush=True)
        ckpt = torch.load(rp, map_location="cpu", weights_only=False)
        _load_lora_state_dict(ckpt["lora"])
        opt.load_state_dict(ckpt["opt"])
        lr_sched.load_state_dict(ckpt["lr_sched"])
        if "streamer" in ckpt:
            streamer.load_state_dict(ckpt["streamer"])
        if "py_rng" in ckpt:
            random.setstate(ckpt["py_rng"])
        if "np_rng" in ckpt:
            np.random.set_state(ckpt["np_rng"])
        if "torch_rng" in ckpt:
            torch.set_rng_state(ckpt["torch_rng"])
        if "cuda_rng" in ckpt:
            torch.cuda.set_rng_state(ckpt["cuda_rng"], device)
        step = int(ckpt["step"])
        print(f"RESUMED at step={step} lr={opt.param_groups[0]['lr']:.7f}", flush=True)

    log_f = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")
    if step == 0:
        v0, x0_0 = eval_val_loss()
        print(f"EVAL step=0 val_fm_mse={v0:.5f} val_x0_l1={x0_0:.5f}", flush=True)
        log_f.write(json.dumps({"eval_step": 0, "val_fm_mse": v0, "val_x0_l1": x0_0}) + "\n")
        log_f.flush()

    gen_dec.train()
    opt.zero_grad(set_to_none=True)
    micro = 0
    loss_acc = fm_acc = x0_acc = 0.0
    t_train = time.time()
    start_step = step

    while step < args.max_steps:
        items = streamer.next_batch(args.batch_size)
        cond_list, tgt_lat, msk_lat, is_intact, enc_hs, enc_am, enc_im, fhw_list = encode_online_cond(
            items, is_train=True, text_drop_prob=args.text_drop_prob
        )
        B = tgt_lat.shape[0]
        sigma = sample_shifted_logit_normal_sigmas(B, device, flow_shift=args.flow_shift)
        ts = (sigma * 1000.0).to(torch.bfloat16)
        s_bc = sigma.view(B, 1, 1, 1)
        noise = torch.randn(tgt_lat.shape, device=device, dtype=torch.float32)
        zt_f = (1.0 - s_bc) * tgt_lat.float() + s_bc * noise
        zt = zt_f.to(torch.bfloat16)
        v_tgt = noise - tgt_lat.float()

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            vp = gen_dec.decoder(
                zt, encoder_hidden_states=enc_hs, encoder_attention_mask=enc_am,
                encoder_image_token_mask=enc_im, image_fhw_cond=fhw_list,
                timestep=ts, conditional_input=cond_list, padding_type="pad", return_dict=False,
            )[0]
            vp_f = vp.float()
            fm_err = (vp_f - v_tgt) ** 2
            w = is_intact * args.intact_weight + (1.0 - is_intact) * (1.0 + args.mask_weight * msk_lat)
            loss_fm = (fm_err * w).mean()
            x0_hat = zt_f - s_bc * vp_f
            x0_w = (1.0 - s_bc).clamp(min=0.05) * w
            loss_x0 = ((x0_hat - tgt_lat.float()).abs() * x0_w).mean()
            loss = (loss_fm + args.x0_l1_weight * loss_x0) / args.grad_accum

        loss.backward()
        loss_acc += float(loss.item() * args.grad_accum)
        fm_acc += float(fm_err.mean().item())
        x0_acc += float((x0_hat - tgt_lat.float()).abs().mean().item())
        micro += 1

        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            lr_sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_every == 0 or step == start_step + 1:
                el = time.time() - t_train
                done_steps = max(1, step - start_step)
                denom = args.log_every * args.grad_accum if step > start_step + 1 else args.grad_accum
                sps = done_steps / max(1e-6, el)
                eta_h = (args.max_steps - step) / max(1e-6, sps) / 3600.0
                rec = {
                    "step": step,
                    "imgs": step * args.batch_size * args.grad_accum,
                    "loss": round(loss_acc / denom, 5),
                    "fm_mse": round(fm_acc / denom, 5),
                    "x0_l1": round(x0_acc / denom, 5),
                    "lr": round(opt.param_groups[0]["lr"], 7),
                    "steps_per_s": round(sps, 4),
                    "imgs_per_s": round(sps * args.batch_size * args.grad_accum, 2),
                    "eta_h": round(eta_h, 2),
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
                }
                print(json.dumps(rec), flush=True)
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                loss_acc = fm_acc = x0_acc = 0.0

            if step % args.eval_every == 0 or step == args.max_steps:
                vl, xl = eval_val_loss()
                print(f"EVAL step={step} val_fm_mse={vl:.5f} val_x0_l1={xl:.5f}", flush=True)
                log_f.write(json.dumps({"eval_step": step, "val_fm_mse": vl, "val_x0_l1": xl}) + "\n")
                log_f.flush()

            if step % args.save_every == 0 or step == args.max_steps:
                lp = out_dir / f"lora_step_{step:05d}.safetensors"
                save_lora_safetensors(
                    gen_dec.decoder, lp,
                    meta={
                        "step": step, "schedule_steps": schedule_steps,
                        "rank": args.rank, "alpha": args.alpha,
                        "with_mlp": args.with_mlp, "base_model": args.model_dir,
                        "size": size, "dtype": "bfloat16", "mode": "vae_cached_online_vlm",
                    },
                )
                print(f"SAVED {lp}", flush=True)

            if args.save_state_every > 0 and (step % args.save_state_every == 0 or step == args.max_steps):
                sp_latest = out_dir / "state_latest.pt"
                save_full_state(sp_latest, step, streamer)
                print(f"SAVED_STATE {sp_latest} (step={step})", flush=True)
                if step in keep_state_steps or step == args.max_steps:
                    sp_arch = out_dir / f"state_step_{step:05d}.pt"
                    save_full_state(sp_arch, step, streamer)
                    print(f"ARCHIVED_STATE {sp_arch}", flush=True)

    final_p = out_dir / "lora_final.safetensors"
    save_lora_safetensors(
        gen_dec.decoder, final_p,
        meta={"step": step, "rank": args.rank, "alpha": args.alpha, "with_mlp": args.with_mlp, "dtype": "bfloat16"},
    )
    io_pool.shutdown(wait=False)
    log_f.close()
    print(f"INTERNVLU ONLINE-VLM BF16 LORA DONE -> {final_p} ({time.time()-t_train:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
