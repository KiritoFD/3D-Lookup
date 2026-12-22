"""Full-32k Stage 2 Trainer for Qwen-Image-2.1-Turbo LoRA (batched INT8-base + BF16-LoRA).

Upgrades from pilot run1_r16:
  - Streams all 25,600 cached train samples + 200 val samples from sharded `.pt` files
    (no 40GB RAM spike).
  - Higher-capacity LoRA: rank=32, alpha=32 on BOTH attention (to_q/to_k/to_v/to_out.0)
    AND img_mlp (gate_layer/proj/out) across all 32 blocks.
  - True GPU batching (`batch_size=4`, `grad_accum=2` -> eff bs=8) with dynamic sequence
    padding for prompt_embeds & img_mask.
  - Balanced loss: intact samples keep uniform weight 1.5 (prevents intact degradation),
    damaged samples use 1.0 + mask_weight * mask_lat.
  - Periodic val_fm_mse eval + lightweight lora_step_XXXXX.safetensors checkpoints.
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
    inject_int8_lora,
    save_lora_safetensors,
)

FULL_LORA_SUFFIXES = (
    ".attn.to_q", ".attn.to_k", ".attn.to_v", ".attn.to_out.0",
    ".img_mlp.gate_layer", ".img_mlp.proj", ".img_mlp.out",
)


def collate_batch(items: list[dict], device: torch.device):
    B = len(items)
    lh, lw = int(items[0]["lh"]), int(items[0]["lw"])
    n_tok = items[0]["tgt_lat"].shape[0]
    cond_lat = torch.stack([it["cond_lat"] for it in items], dim=0).to(device, dtype=torch.bfloat16)
    tgt_lat = torch.stack([it["tgt_lat"] for it in items], dim=0).to(device, dtype=torch.bfloat16)
    msk_lat = torch.stack([it["mask_lat"] for it in items], dim=0).unsqueeze(-1).to(device, dtype=torch.float32)
    is_intact = torch.tensor([1.0 if it.get("damage_bin") == "none" else 0.0 for it in items],
                             device=device, dtype=torch.float32).view(B, 1, 1)

    max_len = max(it["prompt_embeds"].shape[0] for it in items)
    dim = items[0]["prompt_embeds"].shape[1]
    pe = torch.zeros((B, max_len, dim), dtype=torch.bfloat16, device=device)
    pem = torch.zeros((B, max_len), dtype=torch.bool, device=device)
    ipm = torch.zeros((B, max_len), dtype=torch.bool, device=device)
    for i, it in enumerate(items):
        L = it["prompt_embeds"].shape[0]
        pe[i, :L] = it["prompt_embeds"].to(device, dtype=torch.bfloat16)
        pem[i, :L] = True
        ipm[i, :L] = it["image_pad_mask"].to(device, dtype=torch.bool)

    img_shapes = [[(1, lh, lw), (1, lh, lw)]] * B
    img_mask = torch.cat([ipm, ipm.new_ones(B, n_tok // 4)], dim=1)
    return cond_lat, tgt_lat, msk_lat, is_intact, pe, pem, img_shapes, img_mask, n_tok


class ShardStreamer:
    """Memory-efficient shuffled streamer over sharded `.pt` cache files."""
    def __init__(self, shard_paths: list[str], seed: int = 42, prefetch_shards: int = 4):
        self.shard_paths = list(shard_paths)
        self.rng = random.Random(seed)
        self.pool: list[dict] = []
        self.order: list[str] = []
        self.idx = 0
        self.prefetch_shards = prefetch_shards

    def _refill(self):
        if self.idx >= len(self.order):
            self.order = list(self.shard_paths)
            self.rng.shuffle(self.order)
            self.idx = 0
        take = self.order[self.idx:self.idx + self.prefetch_shards]
        self.idx += len(take)
        new_items = []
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
    ap.add_argument("--model-dir", default="/root/models/Qwen-Image-2.1-Turbo")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--attn-only", action="store_true")
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=4800)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--mask-weight", type=float, default=1.5)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=600)
    ap.add_argument("--save-every", type=int, default=1200)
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
    val_items = []
    for p in manifest["val_shards"]:
        val_items.extend(torch.load(p, map_location="cpu", weights_only=False))
    print(f"Cache: n_train={manifest['n_train']} shards={len(manifest['train_shards'])} "
          f"n_val={len(val_items)} size={manifest['size']}", flush=True)

    t0 = time.time()
    transformer = QwenImage21Transformer2DModel.from_pretrained(
        args.model_dir, subfolder="transformer", torch_dtype=torch.bfloat16
    )
    suffixes = (".attn.to_q", ".attn.to_k", ".attn.to_v", ".attn.to_out.0") if args.attn_only else FULL_LORA_SUFFIXES
    lora_names = inject_int8_lora(
        transformer, rank=args.rank, alpha=args.alpha,
        target_suffixes=suffixes, quantize_other_linear=True,
    )
    transformer.to(device)
    if hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()

    lora_params = [p for p in transformer.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in lora_params)
    print(f"LoRA: {len(lora_names)} layers rank={args.rank} alpha={args.alpha} "
          f"trainable={n_train/1e6:.2f}M mem={torch.cuda.memory_allocated(device)/1e6:.0f}MB "
          f"({time.time()-t0:.1f}s)", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))

    def lr_mult(s: int) -> float:
        if s < args.warmup_steps:
            return float(s + 1) / float(max(1, args.warmup_steps))
        p = float(s - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult)
    val_sigmas = [0.25, 0.50, 0.75, 0.90]

    @torch.no_grad()
    def eval_val_loss():
        transformer.eval()
        losses = []
        gen = torch.Generator(device=device).manual_seed(42)
        eval_bs = min(4, len(val_items))
        for st in range(0, len(val_items), eval_bs):
            sub = val_items[st:st + eval_bs]
            cond_lat, tgt_lat, _, _, pe, pem, img_shapes, img_mask, n_tok = collate_batch(sub, device)
            B = tgt_lat.shape[0]
            for s in val_sigmas:
                noise = torch.randn(tgt_lat.shape, generator=gen, device=device, dtype=torch.float32)
                sig = torch.full((B,), s, device=device, dtype=torch.bfloat16)
                zt = ((1.0 - s) * tgt_lat.float() + s * noise).to(torch.bfloat16)
                v_tgt = noise - tgt_lat.float()
                inp = torch.cat([cond_lat, zt], dim=1)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    vp = transformer(
                        hidden_states=inp, timestep=sig,
                        encoder_hidden_states=pe, encoder_hidden_states_mask=pem,
                        img_shapes=img_shapes, img_mask=img_mask, return_dict=False,
                    )[0]
                losses.append(float(((vp[:, -n_tok:].float() - v_tgt) ** 2).mean().item()))
        transformer.train()
        return round(float(np.mean(losses)), 5)

    v0 = eval_val_loss()
    print(f"EVAL step=0 val_fm_mse={v0:.5f}", flush=True)
    log_f = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")
    log_f.write(json.dumps({"eval_step": 0, "val_fm_mse": v0}) + "\n"); log_f.flush()

    streamer = ShardStreamer(manifest["train_shards"], seed=args.seed)
    transformer.train()
    opt.zero_grad(set_to_none=True)
    step = 0
    micro = 0
    loss_acc = 0.0
    raw_acc = 0.0
    t_train = time.time()

    while step < args.max_steps:
        items = streamer.next_batch(args.batch_size)
        cond_lat, tgt_lat, msk_lat, is_intact, pe, pem, img_shapes, img_mask, n_tok = collate_batch(items, device)
        B = tgt_lat.shape[0]
        # Logit-normal sigma biased toward Turbo active range
        u = torch.sigmoid(torch.randn(B, device=device) * 1.1).clamp(0.02, 0.999)
        sig = u.to(torch.bfloat16)
        s_bc = u.view(B, 1, 1)
        noise = torch.randn(tgt_lat.shape, device=device, dtype=torch.float32)
        zt = ((1.0 - s_bc) * tgt_lat.float() + s_bc * noise).to(torch.bfloat16)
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
            # Uniform 1.5x preservation weight on intact samples; 1 + mask_weight*mask on damaged
            w = is_intact * 1.5 + (1.0 - is_intact) * (1.0 + args.mask_weight * msk_lat)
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
                eff_img = step * args.batch_size * args.grad_accum
                rec = {
                    "step": step, "imgs": eff_img,
                    "loss": round(loss_acc / denom, 5),
                    "raw_fm_mse": round(raw_acc / denom, 5),
                    "lr": round(opt.param_groups[0]["lr"], 7),
                    "steps_per_s": round(step / max(1e-6, el), 3),
                    "imgs_per_s": round(eff_img / max(1e-6, el), 2),
                    "peak_mem_mb": round(torch.cuda.max_memory_allocated(device) / 1e6, 0),
                }
                print(json.dumps(rec), flush=True)
                log_f.write(json.dumps(rec) + "\n"); log_f.flush()
                loss_acc = 0.0
                raw_acc = 0.0

            if step % args.eval_every == 0 or step == args.max_steps:
                vl = eval_val_loss()
                print(f"EVAL step={step} val_fm_mse={vl:.5f}", flush=True)
                log_f.write(json.dumps({"eval_step": step, "val_fm_mse": vl}) + "\n"); log_f.flush()

            if step % args.save_every == 0 or step == args.max_steps:
                lp = out_dir / f"lora_step_{step:05d}.safetensors"
                save_lora_safetensors(transformer, lp, meta={
                    "step": step, "rank": args.rank, "alpha": args.alpha,
                    "attn_only": args.attn_only, "base_model": args.model_dir,
                })
                print(f"SAVED {lp}", flush=True)

    final_p = out_dir / "lora_final.safetensors"
    save_lora_safetensors(transformer, final_p, meta={"step": step, "rank": args.rank, "alpha": args.alpha})
    log_f.close()
    print(f"FULL 32K QWEN21 LORA DONE -> {final_p} ({time.time()-t_train:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
