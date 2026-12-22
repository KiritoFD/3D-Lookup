"""Stage 2 (V3): Corrected Qwen-Image-2.1-Turbo LoRA Trainer.

Fixes over V2 trainer:
  1) Matches Turbo's ACTUAL 8-step `sample_sigmas` loaded from `model_index.json`
     ([1.0, 0.978, 0.954, 0.927, 0.895, 0.845, 0.705, 0.415]):
       85% sampled directly from `sample_sigmas` (±0.015 jitter), 15% uniform [0.25, 0.98].
     (Previously `sigmoid(N(0, 1.1))` wasted >50% of gradient below sigma=0.50!)
  2) Sharpness-preserving objective:
       - Flow-matching MSE with gentler mask focus (1.0 + mask_weight*mask, default 0.6)
       - Uniform 1.5x weight on intact samples (preserves clean/real steles)
       - Small x0-space L1 loss (`x0_hat = z_t - sigma * v_pred`, weighted by 1 - sigma)
         to suppress MSE gray-blurring and keep strokes razor-sharp.
  3) Defaults to `attn`-only LoRA (`to_q/to_k/to_v/to_out.0`, rank=16/32) so Turbo's
     pretrained stone/ink MLP texture prior stays intact.
  4) Strict `assert` checking identical `image_pad_mask` layout across batch items
     (required because `QwenImage21Transformer2DModel` reads `img_mask[0]`).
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
    inject_int8_lora,
    save_lora_safetensors,
)

FULL_LORA_SUFFIXES = DEFAULT_LORA_SUFFIXES + (
    ".img_mlp.gate_layer", ".img_mlp.proj", ".img_mlp.out",
)


def load_turbo_sigmas(model_dir: str) -> list[float]:
    mi = json.loads((Path(model_dir) / "model_index.json").read_text(encoding="utf-8"))
    sigs = mi.get("sample_sigmas") or [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]
    return [float(s) for s in sigs]


def sample_turbo_sigma(B: int, sigmas: list[float], device: torch.device) -> torch.Tensor:
    out = torch.empty(B, device=device, dtype=torch.float32)
    n_s = len(sigmas)
    for i in range(B):
        if random.random() < 0.85:
            base = sigmas[random.randrange(n_s)]
            jit = random.uniform(-0.015, 0.015)
            out[i] = max(0.30, min(0.999, base + jit))
        else:
            out[i] = random.uniform(0.25, 0.98)
    return out


def collate_batch(items: list[dict], device: torch.device):
    B = len(items)
    lh, lw = int(items[0]["lh"]), int(items[0]["lw"])
    n_tok = items[0]["tgt_lat"].shape[0]
    cond_lat = torch.stack([it["cond_lat"] for it in items], dim=0).to(device, dtype=torch.bfloat16)
    tgt_lat = torch.stack([it["tgt_lat"] for it in items], dim=0).to(device, dtype=torch.bfloat16)
    msk_lat = torch.stack([it["mask_lat"] for it in items], dim=0).unsqueeze(-1).to(device, dtype=torch.float32)
    is_intact = torch.tensor(
        [1.0 if it.get("damage_bin") == "none" else 0.0 for it in items],
        device=device, dtype=torch.float32,
    ).view(B, 1, 1)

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

    # Critical safety invariant: transformer reads img_mask[0] for the entire batch!
    if B > 1 and not torch.equal(ipm, ipm[0:1].expand_as(ipm)):
        raise RuntimeError("Batch items have misaligned image_pad_mask positions!")

    img_shapes = [[(1, lh, lw), (1, lh, lw)]] * B
    img_mask = torch.cat([ipm, ipm.new_ones(B, n_tok // 4)], dim=1)
    return cond_lat, tgt_lat, msk_lat, is_intact, pe, pem, img_shapes, img_mask, n_tok


class ShardStreamer:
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
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--with-mlp", action="store_true", help="Also adapt img_mlp (default: attn-only)")
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=800)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--mask-weight", type=float, default=0.6)
    ap.add_argument("--x0-l1-weight", type=float, default=0.15)
    ap.add_argument("--intact-weight", type=float, default=1.5)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    turbo_sigmas = load_turbo_sigmas(args.model_dir)
    cfg = {**vars(args), "turbo_sigmas": turbo_sigmas}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)

    manifest = json.loads((Path(args.cache_dir) / "manifest.json").read_text(encoding="utf-8"))
    val_items = []
    for p in manifest["val_shards"]:
        val_items.extend(torch.load(p, map_location="cpu", weights_only=False))
    print(f"V3 Cache: n_train={manifest['n_train']} n_val={len(val_items)} size={manifest['size']} "
          f"turbo_sigmas={[round(s,3) for s in turbo_sigmas]}", flush=True)

    t0 = time.time()
    transformer = QwenImage21Transformer2DModel.from_pretrained(
        args.model_dir, subfolder="transformer", torch_dtype=torch.bfloat16
    )
    suffixes = FULL_LORA_SUFFIXES if args.with_mlp else DEFAULT_LORA_SUFFIXES
    lora_names = inject_int8_lora(
        transformer, rank=args.rank, alpha=args.alpha,
        target_suffixes=suffixes, quantize_other_linear=True,
    )
    transformer.to(device)
    if hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()

    lora_params = [p for p in transformer.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in lora_params)
    print(f"LoRA: {len(lora_names)} layers ({'attn+mlp' if args.with_mlp else 'attn-only'}) "
          f"rank={args.rank} alpha={args.alpha} trainable={n_train/1e6:.2f}M "
          f"mem={torch.cuda.memory_allocated(device)/1e6:.0f}MB ({time.time()-t0:.1f}s)", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=args.weight_decay)

    def lr_mult(s: int) -> float:
        if s < args.warmup_steps:
            return float(s + 1) / float(max(1, args.warmup_steps))
        p = float(s - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult)
    # Track val loss strictly on Turbo's active sigma band!
    val_sigmas = [0.978, 0.895, 0.705, 0.415]

    @torch.no_grad()
    def eval_val_loss():
        transformer.eval()
        fm_losses, x0_losses = [], []
        gen = torch.Generator(device=device).manual_seed(42)
        eval_bs = min(args.batch_size, len(val_items))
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
                vp_t = vp[:, -n_tok:].float()
                fm_losses.append(float(((vp_t - v_tgt) ** 2).mean().item()))
                x0_hat = zt.float() - s * vp_t
                x0_losses.append(float((x0_hat - tgt_lat.float()).abs().mean().item()))
        transformer.train()
        return round(float(np.mean(fm_losses)), 5), round(float(np.mean(x0_losses)), 5)

    v0, x0_0 = eval_val_loss()
    print(f"EVAL step=0 val_fm_mse={v0:.5f} val_x0_l1={x0_0:.5f}", flush=True)
    log_f = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")
    log_f.write(json.dumps({"eval_step": 0, "val_fm_mse": v0, "val_x0_l1": x0_0}) + "\n"); log_f.flush()

    streamer = ShardStreamer(manifest["train_shards"], seed=args.seed)
    transformer.train()
    opt.zero_grad(set_to_none=True)
    step = 0
    micro = 0
    loss_acc = 0.0
    fm_acc = 0.0
    x0_acc = 0.0
    t_train = time.time()

    while step < args.max_steps:
        items = streamer.next_batch(args.batch_size)
        cond_lat, tgt_lat, msk_lat, is_intact, pe, pem, img_shapes, img_mask, n_tok = collate_batch(items, device)
        B = tgt_lat.shape[0]
        u = sample_turbo_sigma(B, turbo_sigmas, device)
        sig = u.to(torch.bfloat16)
        s_bc = u.view(B, 1, 1)
        noise = torch.randn(tgt_lat.shape, device=device, dtype=torch.float32)
        zt_f = (1.0 - s_bc) * tgt_lat.float() + s_bc * noise
        zt = zt_f.to(torch.bfloat16)
        v_tgt = noise - tgt_lat.float()
        inp = torch.cat([cond_lat, zt], dim=1)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            vp = transformer(
                hidden_states=inp, timestep=sig,
                encoder_hidden_states=pe, encoder_hidden_states_mask=pem,
                img_shapes=img_shapes, img_mask=img_mask, return_dict=False,
            )[0]
            vp_t = vp[:, -n_tok:].float()
            fm_err = (vp_t - v_tgt) ** 2
            w = is_intact * args.intact_weight + (1.0 - is_intact) * (1.0 + args.mask_weight * msk_lat)
            loss_fm = (fm_err * w).mean()

            x0_hat = zt_f - s_bc * vp_t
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

            if step % args.log_every == 0 or step == 1:
                el = time.time() - t_train
                denom = args.log_every * args.grad_accum if step > 1 else args.grad_accum
                eff_img = step * args.batch_size * args.grad_accum
                rec = {
                    "step": step, "imgs": eff_img,
                    "loss": round(loss_acc / denom, 5),
                    "fm_mse": round(fm_acc / denom, 5),
                    "x0_l1": round(x0_acc / denom, 5),
                    "lr": round(opt.param_groups[0]["lr"], 7),
                    "steps_per_s": round(step / max(1e-6, el), 3),
                    "peak_mem_mb": round(torch.cuda.max_memory_allocated(device) / 1e6, 0),
                }
                print(json.dumps(rec), flush=True)
                log_f.write(json.dumps(rec) + "\n"); log_f.flush()
                loss_acc = fm_acc = x0_acc = 0.0

            if step % args.eval_every == 0 or step == args.max_steps:
                vl, xl = eval_val_loss()
                print(f"EVAL step={step} val_fm_mse={vl:.5f} val_x0_l1={xl:.5f}", flush=True)
                log_f.write(json.dumps({"eval_step": step, "val_fm_mse": vl, "val_x0_l1": xl}) + "\n"); log_f.flush()

            if step % args.save_every == 0 or step == args.max_steps:
                lp = out_dir / f"lora_step_{step:05d}.safetensors"
                save_lora_safetensors(transformer, lp, meta={
                    "step": step, "rank": args.rank, "alpha": args.alpha,
                    "with_mlp": args.with_mlp, "base_model": args.model_dir,
                    "size": manifest["size"],
                })
                print(f"SAVED {lp}", flush=True)

    final_p = out_dir / "lora_final.safetensors"
    save_lora_safetensors(transformer, final_p, meta={"step": step, "rank": args.rank, "alpha": args.alpha})
    log_f.close()
    print(f"V3 QWEN21 LORA DONE -> {final_p} ({time.time()-t_train:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
