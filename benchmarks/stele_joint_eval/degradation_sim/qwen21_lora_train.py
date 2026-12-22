"""Stage 2: Pure-PyTorch INT8-base + BF16-LoRA Flow-Matching trainer for Qwen-Image-2.1-Turbo.

Loads cached latents & Qwen3-VL embeddings produced by `qwen21_lora_cache.py`,
quantizes frozen base linear layers of `QwenImage21Transformer2DModel` to per-row INT8
(~7.2GB VRAM vs 14GB bf16), attaches trainable BF16 LoRA (rank=16, alpha=16) on all
32 blocks' attention projections (to_q, to_k, to_v, to_out.0), and trains with
masked Rectified Flow loss (v_target = noise - x0).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg21-pkgs")
sys.path.insert(0, "/root/Test")

import numpy as np
import torch
from diffusers import QwenImage21Transformer2DModel

from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import (
    DEFAULT_LORA_SUFFIXES,
    Int8LoRALinear,
    inject_int8_lora,
    save_lora_safetensors,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/Qwen-Image-2.1-Turbo")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--mask-weight", type=float, default=1.5)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)

    manifest = json.loads((Path(args.cache_dir) / "manifest.json").read_text(encoding="utf-8"))
    tr_items = [torch.load(p, map_location="cpu", weights_only=False) for p in manifest["train"]]
    va_items = [torch.load(p, map_location="cpu", weights_only=False) for p in manifest["val"]]
    print(f"Loaded cache: train={len(tr_items)} val={len(va_items)} size={manifest['size']}", flush=True)

    t0 = time.time()
    print("Loading QwenImage21Transformer2DModel on CPU and quantizing frozen base to INT8...", flush=True)
    transformer = QwenImage21Transformer2DModel.from_pretrained(
        args.model_dir, subfolder="transformer", torch_dtype=torch.bfloat16
    )
    lora_names = inject_int8_lora(
        transformer, rank=args.rank, alpha=args.alpha,
        target_suffixes=DEFAULT_LORA_SUFFIXES,
        quantize_other_linear=True,
    )
    transformer.to(device)
    if hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()
        print("Gradient checkpointing enabled.", flush=True)

    lora_params = [p for p in transformer.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in lora_params)
    mem_after_load = torch.cuda.memory_allocated(device) / 1e6
    print(f"LoRA injected: {len(lora_names)} layers, trainable={n_train/1e6:.2f}M params, "
          f"base+lora mem={mem_after_load:.0f} MB (load={time.time()-t0:.1f}s)", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))

    def lr_mult(s: int) -> float:
        if s < args.warmup_steps:
            return float(s + 1) / float(max(1, args.warmup_steps))
        p = float(s - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult)

    # Fixed validation timesteps for clean loss curve tracking
    val_sigmas = [0.25, 0.50, 0.75, 0.90]

    @torch.no_grad()
    def eval_val_loss():
        transformer.eval()
        losses = []
        gen = torch.Generator(device=device).manual_seed(42)
        for it in va_items:
            cond_lat = it["cond_lat"].unsqueeze(0).to(device, dtype=torch.bfloat16)
            tgt_lat = it["tgt_lat"].unsqueeze(0).to(device, dtype=torch.bfloat16)
            pe = it["prompt_embeds"].unsqueeze(0).to(device, dtype=torch.bfloat16)
            pem = it["prompt_embeds_mask"].unsqueeze(0).to(device)
            ipm = it["image_pad_mask"].unsqueeze(0).to(device)
            lh, lw = int(it["lh"]), int(it["lw"])
            n_tok = tgt_lat.shape[1]
            img_shapes = [[(1, lh, lw), (1, lh, lw)]]
            img_mask = torch.cat([ipm, ipm.new_ones(1, n_tok // 4)], dim=1)
            for s in val_sigmas:
                noise = torch.randn(tgt_lat.shape, generator=gen, device=device, dtype=torch.float32)
                sig = torch.tensor([s], device=device, dtype=torch.float32)
                zt = ((1.0 - s) * tgt_lat.float() + s * noise).to(torch.bfloat16)
                v_tgt = noise - tgt_lat.float()
                inp = torch.cat([cond_lat, zt], dim=1)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    vp = transformer(
                        hidden_states=inp, timestep=sig.to(torch.bfloat16),
                        encoder_hidden_states=pe, encoder_hidden_states_mask=pem,
                        img_shapes=img_shapes, img_mask=img_mask, return_dict=False,
                    )[0]
                vp_t = vp[:, -n_tok:].float()
                losses.append(float(((vp_t - v_tgt) ** 2).mean().item()))
        transformer.train()
        return round(float(np.mean(losses)), 5)

    # Zero-init baseline val loss (step 0 == exact pretrained INT8 Qwen-Image-2.1-Turbo!)
    v0 = eval_val_loss()
    print(f"EVAL step=0 val_fm_mse={v0:.5f}", flush=True)

    log_f = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")
    log_f.write(json.dumps({"eval_step": 0, "val_fm_mse": v0}) + "\n"); log_f.flush()

    transformer.train()
    opt.zero_grad(set_to_none=True)
    step = 0
    micro = 0
    loss_acc = 0.0
    raw_acc = 0.0
    t_train = time.time()
    rng_py = random.Random(args.seed)

    while step < args.max_steps:
        it = tr_items[rng_py.randrange(len(tr_items))]
        cond_lat = it["cond_lat"].unsqueeze(0).to(device, dtype=torch.bfloat16)
        tgt_lat = it["tgt_lat"].unsqueeze(0).to(device, dtype=torch.bfloat16)
        msk_lat = it["mask_lat"].view(1, -1, 1).to(device, dtype=torch.float32)
        pe = it["prompt_embeds"].unsqueeze(0).to(device, dtype=torch.bfloat16)
        pem = it["prompt_embeds_mask"].unsqueeze(0).to(device)
        ipm = it["image_pad_mask"].unsqueeze(0).to(device)
        lh, lw = int(it["lh"]), int(it["lw"])
        n_tok = tgt_lat.shape[1]
        img_shapes = [[(1, lh, lw), (1, lh, lw)]]
        img_mask = torch.cat([ipm, ipm.new_ones(1, n_tok // 4)], dim=1)

        # Logit-normal flow-matching sigma biased toward Turbo active range
        u = float(torch.sigmoid(torch.randn(1) * 1.1).item())
        s = max(0.02, min(0.999, u))
        sig = torch.tensor([s], device=device, dtype=torch.bfloat16)
        noise = torch.randn(tgt_lat.shape, device=device, dtype=torch.float32)
        zt = ((1.0 - s) * tgt_lat.float() + s * noise).to(torch.bfloat16)
        v_tgt = noise - tgt_lat.float()
        inp = torch.cat([cond_lat, zt], dim=1)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            vp = transformer(
                hidden_states=inp, timestep=sig,
                encoder_hidden_states=pe, encoder_hidden_states_mask=pem,
                img_shapes=img_shapes, img_mask=img_mask, return_dict=False,
            )[0]
            vp_t = vp[:, -n_tok:].float()
            err = (vp_t - v_tgt) ** 2
            w = 1.0 + args.mask_weight * msk_lat
            loss = (err * w).mean() / args.grad_accum

        loss.backward()
        loss_acc += float(loss.item() * args.grad_accum)
        raw_acc += float(err.mean().item())
        micro += 1

        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            lr_sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_every == 0 or step == 1:
                el = time.time() - t_train
                denom = args.log_every * args.grad_accum if step > 1 else args.grad_accum
                rec = {
                    "step": step,
                    "loss": round(loss_acc / denom, 5),
                    "raw_fm_mse": round(raw_acc / denom, 5),
                    "lr": round(opt.param_groups[0]["lr"], 7),
                    "steps_per_s": round(step / max(1e-6, el), 3),
                    "peak_mem_mb": round(torch.cuda.max_memory_allocated(device) / 1e6, 0),
                }
                print(json.dumps(rec), flush=True)
                log_f.write(json.dumps(rec) + "\n"); log_f.flush()
                loss_acc = 0.0
                raw_acc = 0.0

            if step % args.save_every == 0 or step == args.max_steps:
                vl = eval_val_loss()
                lp = out_dir / f"lora_step_{step:05d}.safetensors"
                save_lora_safetensors(transformer, lp, meta={
                    "step": step, "rank": args.rank, "alpha": args.alpha,
                    "val_fm_mse": vl, "base_model": args.model_dir,
                })
                print(f"EVAL step={step} val_fm_mse={vl:.5f} SAVED {lp}", flush=True)
                log_f.write(json.dumps({"eval_step": step, "val_fm_mse": vl, "lora": str(lp)}) + "\n")
                log_f.flush()

    final_p = out_dir / "lora_final.safetensors"
    save_lora_safetensors(transformer, final_p, meta={"step": step, "rank": args.rank, "alpha": args.alpha})
    log_f.close()
    print(f"QWEN21 LORA TRAINING DONE -> {final_p} ({time.time()-t_train:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
