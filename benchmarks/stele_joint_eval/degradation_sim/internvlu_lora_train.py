"""Stage 2: Pure-BF16 LoRA trainer for InternVL-U (`InternVLUGenerationDecoder`).

Why pure BF16 (NOT INT8):
  - `generation_decoder` is only 1.81B params (~3.62 GB BF16)!
  - With cached VLM+VAE tensors, pure BF16 LoRA training uses only ~6-10 GB VRAM on
    RTX 4090 24GB (zero quantization noise, full Tensor Core throughput).

Exact training objective:
  - Shifted logit-normal flow matching (`flow_shift=3.0`, matching config.json)
  - `timestep = sigma * 1000.0` (matching `DPMSolverMultistepScheduler`)
  - `z_t = (1 - sigma) * tgt_lat + sigma * noise`, `v_tgt = noise - tgt_lat`
  - Weighted flow MSE (`1.0 + mask_weight * mask`, `intact_weight` on intact samples)
    + gentle `x0` L1 sharpness loss (`x0_hat = z_t - sigma * v_pred`)
  - Uses `padding_type="pad"` for fast PyTorch SDPA (no Python pack loop).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg-pkgs")
sys.path.insert(0, "/root/bagel_exp/InternVL-U")
sys.path.insert(0, "/root/Test")

import numpy as np
import torch

from internvlu.diffusion import InternVLUGenerationDecoder
from benchmarks.stele_joint_eval.degradation_sim.internvlu_lora_utils import (
    ATTN_LORA_SUFFIXES,
    ATTN_MLP_LORA_SUFFIXES,
    enable_fast_sdpa_for_decoder,
    inject_bf16_lora,
    sample_shifted_logit_normal_sigmas,
    save_lora_safetensors,
)


class ShardStreamer:
    def __init__(self, shard_paths: list[str], seed: int = 42, prefetch_shards: int = 4):
        self.shard_paths = list(shard_paths)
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


def collate_batch(
    items: list[dict],
    gen_dec: InternVLUGenerationDecoder,
    device: torch.device,
    text_drop_prob: float = 0.0,
):
    B = len(items)
    cond_list = [it["cond_lat"].unsqueeze(0).to(device, dtype=torch.bfloat16) for it in items]
    tgt_lat = torch.stack([it["tgt_lat"] for it in items], dim=0).to(device, dtype=torch.bfloat16)
    msk_lat = torch.stack([it["mask_lat"] for it in items], dim=0).to(device, dtype=torch.float32)
    is_intact = torch.tensor(
        [1.0 if it.get("damage_bin") == "none" else 0.0 for it in items],
        device=device,
        dtype=torch.float32,
    ).view(B, 1, 1, 1)

    enc_hs_list = []
    enc_im_list = []
    fhw_list = []
    for it in items:
        hs = it["enc_hs"].to(device, dtype=torch.bfloat16)
        im = it["enc_img_mask"].to(device, dtype=torch.bool)
        if text_drop_prob > 0.0 and random.random() < text_drop_prob:
            # Keep only vision tokens so dual-CFG part_cond behavior stays calibrated
            hs = hs.clone()
            hs[~im] = 0.0
        enc_hs_list.append(hs)
        enc_im_list.append(im)
        fhw_list.append(it["image_fhw_cond"].to(device, dtype=torch.long))

    # Tight-pad to actual batch max (multiple of 16) instead of hardcoded 768 (~440 tokens for stele prompts!)
    # Saves ~22% attention FLOPs & VRAM on every forward/backward step.
    orig_max_len = gen_dec.config.max_sequence_length
    tight_len = ((max(t.shape[0] for t in enc_hs_list) + 15) // 16) * 16
    gen_dec.config.max_sequence_length = min(orig_max_len, tight_len)
    try:
        enc_hs_pad, enc_attn_mask, enc_img_mask_pad = gen_dec.prepare_forward_input(
            enc_hs_list, encoder_image_token_mask=enc_im_list
        )
    finally:
        gen_dec.config.max_sequence_length = orig_max_len
    return (
        cond_list,
        tgt_lat,
        msk_lat,
        is_intact,
        enc_hs_pad,
        enc_attn_mask,
        enc_img_mask_pad,
        fhw_list,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/InternVL-U")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--with-mlp", action="store_true", help="Also adapt img_mlp/txt_mlp (default: dual-stream attn-only)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=16000, help="Stop cleanly at this step")
    ap.add_argument("--total-steps", type=int, default=0,
                    help="Full LR-schedule horizon (e.g. 24000 so a 16000-step run extends seamlessly to 24000). 0 = max-steps")
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--resume", default="", help="Path to state_latest.pt / state_step_XXXXX.pt to resume seamlessly")
    ap.add_argument("--save-state-every", type=int, default=1000, help="Overwrite state_latest.pt every N steps")
    ap.add_argument("--keep-state-at", default="", help="Comma-separated steps to archive permanent state_step_XXXXX.pt")
    ap.add_argument("--flow-shift", type=float, default=3.0)
    ap.add_argument("--mask-weight", type=float, default=0.6)
    ap.add_argument("--x0-l1-weight", type=float, default=0.15)
    ap.add_argument("--intact-weight", type=float, default=1.5)
    ap.add_argument("--text-drop-prob", type=float, default=0.08)
    ap.add_argument("--grad-checkpointing", action="store_true", default=False,
                    help="Enable gradient checkpointing (default OFF for max speed on 24GB 4090)")
    ap.add_argument("--no-grad-checkpointing", action="store_true",
                    help="Explicitly disable gradient checkpointing (kept for clarity)")
    ap.add_argument("--fused-adamw", action="store_true", default=True,
                    help="Use fused CUDA AdamW when supported")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=500)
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
    val_items: list[dict] = []
    for p in manifest["val_shards"]:
        val_items.extend(torch.load(p, map_location="cpu", weights_only=False))
    print(f"InternVL-U Cache: n_train={manifest['n_train']} n_val={len(val_items)} size={manifest['size']}", flush=True)

    t0 = time.time()
    gen_dec = InternVLUGenerationDecoder.from_pretrained(
        args.model_dir, subfolder="generation_decoder", dtype=torch.bfloat16
    )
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
        from functools import partial
        gen_dec.decoder.gradient_checkpointing = True
        gen_dec.decoder._gradient_checkpointing_func = partial(
            torch.utils.checkpoint.checkpoint, use_reentrant=False
        )
    else:
        gen_dec.decoder.gradient_checkpointing = False

    lora_params = [p for p in gen_dec.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in lora_params)
    print(
        f"BF16 LoRA: {len(lora_names)} layers ({'attn+mlp' if args.with_mlp else 'dual-stream attn'}) "
        f"rank={args.rank} alpha={args.alpha} trainable={n_train/1e6:.2f}M gc={use_gc} fast_sdpa={n_sdpa} "
        f"mem={torch.cuda.memory_allocated(device)/1e9:.2f}GB ({time.time()-t0:.1f}s)",
        flush=True,
    )

    opt = torch.optim.AdamW(
        lora_params, lr=args.lr, weight_decay=args.weight_decay,
        fused=(args.fused_adamw and device.type == "cuda"),
    )

    schedule_steps = int(args.total_steps) if args.total_steps > 0 else int(args.max_steps)
    keep_state_steps = {int(x) for x in args.keep_state_at.split(",") if x.strip()}

    def lr_mult(s: int) -> float:
        if s < args.warmup_steps:
            return float(s + 1) / float(max(1, args.warmup_steps))
        p = float(s - args.warmup_steps) / float(max(1, schedule_steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult)
    val_sigmas = [0.95, 0.80, 0.55, 0.30]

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

    def save_full_state(path: Path, cur_step: int, streamer_obj: ShardStreamer):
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
        eval_bs = min(args.batch_size, max(1, len(val_items)))
        for st in range(0, len(val_items), eval_bs):
            sub = val_items[st : st + eval_bs]
            cond_list, tgt_lat, _, _, enc_hs, enc_am, enc_im, fhw_list = collate_batch(
                sub, gen_dec, device, text_drop_prob=0.0
            )
            B = tgt_lat.shape[0]
            for s in val_sigmas:
                noise = torch.randn(tgt_lat.shape, generator=gen, device=device, dtype=torch.float32)
                ts = torch.full((B,), s * 1000.0, device=device, dtype=torch.bfloat16)
                zt = ((1.0 - s) * tgt_lat.float() + s * noise).to(torch.bfloat16)
                v_tgt = noise - tgt_lat.float()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    vp = gen_dec.decoder(
                        zt,
                        encoder_hidden_states=enc_hs,
                        encoder_attention_mask=enc_am,
                        encoder_image_token_mask=enc_im,
                        image_fhw_cond=fhw_list,
                        timestep=ts,
                        conditional_input=cond_list,
                        padding_type="pad",
                        return_dict=False,
                    )[0]
                vp_f = vp.float()
                fm_losses.append(float(((vp_f - v_tgt) ** 2).mean().item()))
                x0_hat = zt.float() - s * vp_f
                x0_losses.append(float((x0_hat - tgt_lat.float()).abs().mean().item()))
        gen_dec.train()
        return round(float(np.mean(fm_losses)), 5), round(float(np.mean(x0_losses)), 5)

    streamer = ShardStreamer(manifest["train_shards"], seed=args.seed)
    step = 0
    if args.resume:
        rp = Path(args.resume)
        print(f"RESUMING full training state from {rp} ...", flush=True)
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
        print(f"RESUMED at step={step} lr={opt.param_groups[0]['lr']:.7f} schedule_steps={schedule_steps}", flush=True)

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
        cond_list, tgt_lat, msk_lat, is_intact, enc_hs, enc_am, enc_im, fhw_list = collate_batch(
            items, gen_dec, device, text_drop_prob=args.text_drop_prob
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
                zt,
                encoder_hidden_states=enc_hs,
                encoder_attention_mask=enc_am,
                encoder_image_token_mask=enc_im,
                image_fhw_cond=fhw_list,
                timestep=ts,
                conditional_input=cond_list,
                padding_type="pad",
                return_dict=False,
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
                    gen_dec.decoder,
                    lp,
                    meta={
                        "step": step,
                        "schedule_steps": schedule_steps,
                        "rank": args.rank,
                        "alpha": args.alpha,
                        "with_mlp": args.with_mlp,
                        "base_model": args.model_dir,
                        "size": manifest["size"],
                        "dtype": "bfloat16",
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
        gen_dec.decoder,
        final_p,
        meta={"step": step, "rank": args.rank, "alpha": args.alpha, "with_mlp": args.with_mlp, "dtype": "bfloat16"},
    )
    log_f.close()
    print(f"INTERNVLU BF16 LORA DONE -> {final_p} ({time.time()-t_train:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
