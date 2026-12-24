"""Pure-BF16 Trainer for Qwen-Image-2.1-Turbo 256x256 LoRA (128K Stele V3, P0_full prefix-cached).

Infra standard (RTX 4090 24 GB):
  - Pure BF16 DiT + pure BF16 cached Qwen3-VL-NoViT P0_full (shared prefix + per-sample suffix).
  - NO gradient checkpointing (`gc=0`): compute-bound on 4090!
  - `block.compile(dynamic=False)` with persistent Inductor/Triton/FX graph cache:
      bs=2 x accum=16 (eff_bs=32) -> ~6.23 imgs/s (~4.56 h / epoch), ~21.2 GB peak, ~3.2s warm reload!
      (vs eager + full GC bs=8: 3.45 imgs/s, ~8.24 h / epoch — 1.81x faster!)
  - Static padded suffix length (`pad_suf_len=144` -> fixed `pe_len = 73 + 144 = 217`) so
    1 single compiled graph serves both train & eval with zero recompiles and zero truncation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg21-pkgs")
sys.path.insert(0, "/root/Test")

# Default persistent compile caches (effective if not already set in env)
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/root/bagel_exp/.cache/torch_inductor")
os.environ.setdefault("TRITON_CACHE_DIR", "/root/bagel_exp/.cache/triton")
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)
os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)

import numpy as np
import torch
from diffusers import QwenImage21Transformer2DModel

from benchmarks.stele_joint_eval.degradation_sim.qwen21_compress.qwen21_256_train_novit import (
    BF16LoRALinear,
    VaeStreamer,
    inject_bf16_lora,
    load_lora_into_bf16,
    save_bf16_lora,
)
from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_train_v3 import (
    load_turbo_sigmas,
    sample_turbo_sigma,
)
from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import DEFAULT_LORA_SUFFIXES


def collate_prefix_split(
    items: list[dict],
    prefix_hs: torch.Tensor,
    ipm_prefix: torch.Tensor,
    device: torch.device,
    pad_suf_len: int = 176,
):
    B = len(items)
    lh, lw = int(items[0]["lh"]), int(items[0]["lw"])
    n_tok = items[0]["tgt_lat"].shape[0]
    img_tok_c = n_tok // 4
    cond_lat = torch.stack([it["cond_lat"] for it in items]).to(device, dtype=torch.bfloat16, non_blocking=True)
    tgt_lat = torch.stack([it["tgt_lat"] for it in items]).to(device, dtype=torch.bfloat16, non_blocking=True)
    msk_lat = torch.stack([it["mask_lat"] for it in items]).unsqueeze(-1).to(device, dtype=torch.float32, non_blocking=True)
    is_intact = torch.tensor(
        [1.0 if it.get("damage_bin") == "none" else 0.0 for it in items],
        device=device, dtype=torch.float32,
    ).view(B, 1, 1)

    lp = prefix_hs.shape[0]
    dim = prefix_hs.shape[1]
    raw_max_ls = max(it["suf_pe"].shape[0] for it in items)
    max_ls = pad_suf_len if raw_max_ls <= pad_suf_len else ((raw_max_ls + 15) // 16) * 16
    total_l = lp + max_ls
    pe = torch.zeros((B, total_l, dim), dtype=torch.bfloat16, device=device)
    pem = torch.zeros((B, total_l), dtype=torch.bool, device=device)
    pe[:, :lp] = prefix_hs.unsqueeze(0)
    pem[:, :lp] = True
    for i, it in enumerate(items):
        ls = it["suf_pe"].shape[0]
        pe[i, lp : lp + ls] = it["suf_pe"].to(device, dtype=torch.bfloat16, non_blocking=True)
        pem[i, lp : lp + ls] = True

    ipm = torch.zeros((B, total_l), dtype=torch.bool, device=device)
    ipm[:, :lp] = ipm_prefix.unsqueeze(0)
    img_mask = torch.cat([ipm, ipm.new_ones(B, img_tok_c)], dim=1)
    img_shapes = [[(1, lh, lw), (1, lh, lw)]] * B
    return cond_lat, tgt_lat, msk_lat, is_intact, pe, pem, img_shapes, img_mask, n_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/Qwen-Image-2.1-Turbo")
    ap.add_argument("--cache-dir", default="/root/bagel_exp/qwen21_compress/cache_256_128k_bf16_p0")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-lora", default="/root/bagel_exp/qwen21_lora/run4_simkai_v3_512_r16/lora_step_00600.safetensors")
    ap.add_argument("--init-alpha", type=float, default=16.0, help="Alpha of --init-lora (16.0 for run4, 32.0 for 256² r=32)")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=2, help="No-GC compiled sweet spot on 24GB 4090: bs=2 (21.2GB, 6.23 imgs/s)")
    ap.add_argument("--grad-accum", type=int, default=16, help="2 x 16 = eff_bs 32")
    ap.add_argument("--pad-suf-len", type=int, default=176, help="Static padded suffix length (p99=155 -> 176 gives 1 single compile)")
    ap.add_argument("--max-steps", type=int, default=3200)
    ap.add_argument("--total-steps", type=int, default=6400)
    ap.add_argument("--warmup-steps", type=int, default=120)
    ap.add_argument("--mask-weight", type=float, default=0.6)
    ap.add_argument("--x0-l1-weight", type=float, default=0.15)
    ap.add_argument("--intact-weight", type=float, default=1.5)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--save-every", type=int, default=400)
    ap.add_argument("--gc", action="store_true", help="Opt-in gradient checkpointing (OFF by default: compute-bound!)")
    ap.add_argument("--no-compile", action="store_true", help="Disable per-block torch.compile")
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    turbo_sigmas = load_turbo_sigmas(args.model_dir)
    (out_dir / "config.json").write_text(json.dumps({**vars(args), "turbo_sigmas": turbo_sigmas}, indent=2), encoding="utf-8")

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")

    manifest = json.loads((Path(args.cache_dir) / "manifest.json").read_text(encoding="utf-8"))
    sp = torch.load(manifest["shared_prefix"], map_location="cpu", weights_only=False)
    prefix_hs = sp["prefix_hs"].to(device, dtype=torch.bfloat16)
    ipm_prefix = sp["ipm_prefix"].to(device, dtype=torch.bool)
    val_items = []
    for p in manifest["val_shards"]:
        val_items.extend(torch.load(p, map_location="cpu", weights_only=False))
    print(
        f"Loaded pure-BF16 cache: n_train={manifest['n_train']} n_val={len(val_items)} "
        f"size={manifest['size']} prefix={tuple(prefix_hs.shape)} pad_suf={args.pad_suf_len} "
        f"(static pe_len={prefix_hs.shape[0] + args.pad_suf_len})",
        flush=True,
    )

    tr = QwenImage21Transformer2DModel.from_pretrained(args.model_dir, subfolder="transformer", dtype=torch.bfloat16)
    for par in tr.parameters():
        par.requires_grad_(False)
    lora_names = inject_bf16_lora(tr, rank=args.rank, alpha=args.alpha, suffixes=DEFAULT_LORA_SUFFIXES)
    if args.init_lora and not args.resume:
        n_ld = load_lora_into_bf16(tr, args.init_lora, src_alpha=args.init_alpha, dst_alpha=args.alpha)
        print(f"Initialized {n_ld}/{len(lora_names)} LoRA layers from {args.init_lora} (src_alpha={args.init_alpha})", flush=True)
    tr.to(device)
    if args.gc and hasattr(tr, "enable_gradient_checkpointing"):
        tr.enable_gradient_checkpointing()
        tr._gradient_checkpointing_func = lambda mod, *a, **kw: torch.utils.checkpoint.checkpoint(mod, *a, use_reentrant=False, **kw)
    if not args.no_compile:
        t_c = time.perf_counter()
        for blk in tr.transformer_blocks:
            blk.compile(dynamic=False)
        print(
            f"Enabled block.compile(dynamic=False) on {len(tr.transformer_blocks)} blocks "
            f"(cache={os.environ['TORCHINDUCTOR_CACHE_DIR']}, {time.perf_counter()-t_c:.2f}s setup)",
            flush=True,
        )
    lora_params = [p for p in tr.parameters() if p.requires_grad]
    print(
        f"DiT PURE BF16 + LoRA r={args.rank} ({len(lora_names)} layers, trainable={sum(p.numel() for p in lora_params)/1e6:.2f}M, "
        f"gc={args.gc}, compile={not args.no_compile}, bs={args.batch_size}x{args.grad_accum}={args.batch_size*args.grad_accum}) "
        f"VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB",
        flush=True,
    )

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.01, fused=True)
    sched_steps = max(args.max_steps, args.total_steps)
    def lr_mult(s: int) -> float:
        if s < args.warmup_steps:
            return float(s + 1) / float(max(1, args.warmup_steps))
        p = float(s - args.warmup_steps) / float(max(1, sched_steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))
    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult)

    streamer = VaeStreamer(manifest["train_shards"], seed=args.seed, prefetch=2)
    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        for name, mod in tr.named_modules():
            if isinstance(mod, BF16LoRALinear):
                mod.lora_A.data.copy_(ck["lora"][f"{name}.A"].to(device))
                mod.lora_B.data.copy_(ck["lora"][f"{name}.B"].to(device))
        opt.load_state_dict(ck["opt"])
        streamer.load_state_dict(ck["streamer"])
        start_step = int(ck["step"])
        lr_sched.last_epoch = start_step
        print(f"RESUMED from {args.resume} at step={start_step}", flush=True)

    val_sigmas = [0.978, 0.895, 0.705, 0.415]
    eval_bs = args.batch_size  # Matches static compiled shape -> zero recompiles!
    @torch.no_grad()
    def eval_val():
        tr.eval()
        fms, x0s = [], []
        gen = torch.Generator(device=device).manual_seed(42)
        for st in range(0, len(val_items), eval_bs):
            sub = val_items[st : st + eval_bs]
            if len(sub) != eval_bs:
                continue  # keep static shape
            clat, tlat, _, _, pe, pem, ish, im, n_tok = collate_prefix_split(sub, prefix_hs, ipm_prefix, device, args.pad_suf_len)
            B = tlat.shape[0]
            for s in val_sigmas:
                noise = torch.randn(tlat.shape, generator=gen, device=device, dtype=torch.float32)
                sig = torch.full((B,), s, device=device, dtype=torch.bfloat16)
                zt = ((1.0 - s) * tlat.float() + s * noise).to(torch.bfloat16)
                v_tgt = noise - tlat.float()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vp = tr(hidden_states=torch.cat([clat, zt], dim=1), timestep=sig,
                            encoder_hidden_states=pe, encoder_hidden_states_mask=pem,
                            img_shapes=ish, img_mask=im, return_dict=False)[0]
                vp_t = vp[:, -n_tok:].float()
                fms.append(float(((vp_t - v_tgt) ** 2).mean().item()))
                x0s.append(float(((zt.float() - s * vp_t) - tlat.float()).abs().mean().item()))
        tr.train()
        return round(float(np.mean(fms)), 5), round(float(np.mean(x0s)), 5)

    log_f = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")
    if start_step == 0:
        t_ev = time.perf_counter()
        v0, x0 = eval_val()
        print(f"EVAL step=0 val_fm_mse={v0:.5f} val_x0_l1={x0:.5f} ({time.perf_counter()-t_ev:.1f}s)", flush=True)
        log_f.write(json.dumps({"eval_step": 0, "val_fm_mse": v0, "val_x0_l1": x0}) + "\n"); log_f.flush()

    tr.train()
    opt.zero_grad(set_to_none=True)
    step = start_step
    micro = 0
    loss_acc = fm_acc = x0_acc = 0.0
    t_start = time.time()
    t_after_warmup = None
    step_after_warmup = start_step

    while step < args.max_steps:
        items = streamer.next_batch(args.batch_size)
        clat, tlat, mlat, is_intact, pe, pem, ish, im, n_tok = collate_prefix_split(items, prefix_hs, ipm_prefix, device, args.pad_suf_len)
        B = tlat.shape[0]
        u = sample_turbo_sigma(B, turbo_sigmas, device)
        sig = u.to(torch.bfloat16)
        s_bc = u.view(B, 1, 1)
        noise = torch.randn(tlat.shape, device=device, dtype=torch.float32)
        zt_f = (1.0 - s_bc) * tlat.float() + s_bc * noise
        zt = zt_f.to(torch.bfloat16)
        v_tgt = noise - tlat.float()

        with torch.autocast("cuda", dtype=torch.bfloat16):
            vp = tr(hidden_states=torch.cat([clat, zt], dim=1), timestep=sig,
                    encoder_hidden_states=pe, encoder_hidden_states_mask=pem,
                    img_shapes=ish, img_mask=im, return_dict=False)[0]
            vp_t = vp[:, -n_tok:].float()
            fm_err = (vp_t - v_tgt) ** 2
            w = is_intact * args.intact_weight + (1.0 - is_intact) * (1.0 + args.mask_weight * mlat)
            loss_fm = (fm_err * w).mean()
            x0_hat = zt_f - s_bc * vp_t
            loss_x0 = ((x0_hat - tlat.float()).abs() * ((1.0 - s_bc).clamp(min=0.05) * w)).mean()
            loss = (loss_fm + args.x0_l1_weight * loss_x0) / args.grad_accum

        loss.backward()
        loss_acc += float(loss.item() * args.grad_accum)
        fm_acc += float(fm_err.mean().item())
        x0_acc += float((x0_hat - tlat.float()).abs().mean().item())
        micro += 1

        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            lr_sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            # Exclude step-1 cold compile from steady-state ETA calculation!
            if step == start_step + 1:
                t_after_warmup = time.time()
                step_after_warmup = step

            if step % args.log_every == 0 or step == start_step + 1:
                eff_bs = args.batch_size * args.grad_accum
                if t_after_warmup is not None and step > step_after_warmup:
                    sps = (step - step_after_warmup) / max(1e-6, time.time() - t_after_warmup)
                else:
                    sps = (step - start_step) / max(1e-6, time.time() - t_start)
                denom = args.log_every * args.grad_accum if step > start_step + 1 else args.grad_accum
                eta_m = (args.max_steps - step) / max(1e-6, sps) / 60.0
                rec = {
                    "step": step, "imgs": step * eff_bs,
                    "loss": round(loss_acc / denom, 5),
                    "fm_mse": round(fm_acc / denom, 5),
                    "x0_l1": round(x0_acc / denom, 5),
                    "lr": round(opt.param_groups[0]["lr"], 7),
                    "imgs_per_s": round(sps * eff_bs, 2),
                    "eta_min": round(eta_m, 1),
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
                }
                print(json.dumps(rec), flush=True)
                log_f.write(json.dumps(rec) + "\n"); log_f.flush()
                loss_acc = fm_acc = x0_acc = 0.0

            if step % args.eval_every == 0 or step == args.max_steps:
                t_ev = time.perf_counter()
                vl, xl = eval_val()
                print(f"EVAL step={step} val_fm_mse={vl:.5f} val_x0_l1={xl:.5f} ({time.perf_counter()-t_ev:.1f}s)", flush=True)
                log_f.write(json.dumps({"eval_step": step, "val_fm_mse": vl, "val_x0_l1": xl}) + "\n"); log_f.flush()

            if step % args.save_every == 0 or step == args.max_steps:
                lp = out_dir / f"lora_step_{step:05d}.safetensors"
                meta_save = {
                    "step": step, "rank": args.rank, "alpha": args.alpha,
                    "size": manifest["size"], "te": "Qwen3-VL-NoViT-BF16",
                    "prompt": "P0_full_prefix_split", "gc": str(args.gc), "compile": str(not args.no_compile),
                }
                save_bf16_lora(tr, lp, meta=meta_save)
                eff_bs = args.batch_size * args.grad_accum
                steps_per_epoch = max(1, int(manifest["n_train"]) // eff_bs)
                if step % steps_per_epoch == 0:
                    ep = step // steps_per_epoch
                    ep_p = out_dir / f"lora_epoch_{ep:02d}.safetensors"
                    save_bf16_lora(tr, ep_p, meta={**meta_save, "epoch": ep})
                    print(f"SAVED EPOCH {ep}: {ep_p}", flush=True)
                lora_sd = {}
                for name, mod in tr.named_modules():
                    if isinstance(mod, BF16LoRALinear):
                        lora_sd[f"{name}.A"] = mod.lora_A.detach().cpu()
                        lora_sd[f"{name}.B"] = mod.lora_B.detach().cpu()
                torch.save({"step": step, "lora": lora_sd, "opt": opt.state_dict(), "streamer": streamer.state_dict()}, out_dir / "state_latest.pt")
                print(f"SAVED {lp}", flush=True)

    log_f.close()
    print(f"DONE [Qwen21 256² 128K PURE BF16 no-GC compiled] {step} steps in {(time.time()-t_start)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
