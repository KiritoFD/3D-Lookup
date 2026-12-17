"""P1 training: AR-only GEN LoRA + spatial MaskAdapter on 1-2 GPUs."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image, ImageDraw
from torch.nn import functional as F

from benchmarks.p0_validation import _boundary_jump, _make_multiscale_masks, _psnr, _ring_mae
from data.transforms import ExactImageTransform
from p1_lora import attach_p1_adapters, save_p1_adapters, trainable_parameters
from utils import UniHIRInferencer, invert_image, load_model


def _move_cache(past_key_values, device):
    for layer_idx in range(len(past_key_values.key_cache)):
        k = past_key_values.key_cache[layer_idx]
        v = past_key_values.value_cache[layer_idx]
        if k is not None:
            past_key_values.key_cache[layer_idx] = k.to(device, non_blocking=True)
        if v is not None:
            past_key_values.value_cache[layer_idx] = v.to(device, non_blocking=True)
    return past_key_values


def _sample_mask(rng: np.random.Generator, size: int = 512) -> tuple[Image.Image, str]:
    """Sample diverse P1 masks: 40% background/crack/patch, 35% char/stroke, 25% combined."""
    r = rng.random()
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    if r < 0.40:
        kind = "background"
        sub = rng.random()
        if sub < 0.35:
            # Thin crack
            x0, y0 = int(rng.integers(64, size - 64)), int(rng.integers(64, size - 64))
            pts = [(x0, y0)]
            for _ in range(int(rng.integers(3, 6))):
                pts.append((int(np.clip(pts[-1][0] + rng.integers(-40, 41), 16, size - 16)),
                            int(np.clip(pts[-1][1] + rng.integers(-40, 41), 16, size - 16))))
            draw.line(pts, fill=255, width=int(rng.integers(4, 12)))
        elif sub < 0.70:
            # Medium blotch
            w, h = int(rng.integers(32, 72)), int(rng.integers(32, 72))
            x, y = int(rng.integers(32, size - w - 32)), int(rng.integers(32, size - h - 32))
            draw.rectangle((x, y, x + w, y + h), fill=255)
        else:
            # Large patch
            w, h = int(rng.integers(72, 128)), int(rng.integers(72, 128))
            x, y = int(rng.integers(32, size - w - 32)), int(rng.integers(32, size - h - 32))
            draw.rectangle((x, y, x + w, y + h), fill=255)
    elif r < 0.75:
        kind = "character"
        n_boxes = int(rng.integers(1, 4))
        for _ in range(n_boxes):
            w, h = int(rng.integers(24, 56)), int(rng.integers(24, 56))
            x, y = int(rng.integers(32, size - w - 32)), int(rng.integers(32, size - h - 32))
            draw.rectangle((x, y, x + w, y + h), fill=255)
    else:
        kind = "combined"
        for _ in range(int(rng.integers(2, 4))):
            w, h = int(rng.integers(28, 96)), int(rng.integers(28, 96))
            x, y = int(rng.integers(24, size - w - 24)), int(rng.integers(24, size - h - 24))
            draw.rectangle((x, y, x + w, y + h), fill=255)
    return mask, kind


def _corrupt_crop(gt_rgb: Image.Image, mask: Image.Image, rng: np.random.Generator) -> Image.Image:
    gt_arr = np.asarray(gt_rgb, dtype=np.float32)
    m = np.asarray(mask, dtype=np.float32) / 255.0
    level = float(rng.uniform(195.0, 230.0))
    noise = rng.normal(level, 12.0, gt_arr.shape)
    damage = np.clip(noise, 165.0, 248.0)
    out = gt_arr * (1.0 - m[:, :, None]) + damage * m[:, :, None]
    return Image.fromarray(out.astype(np.uint8))


def _prompt_for_kind(kind: str) -> tuple[str, str]:
    if kind == "background":
        return (
            "请修复图中的破损区域，延续周围拓片底纹颗粒与明暗，不生成文字笔画，不改变未标记区域。",
            "我将延续周围底纹颗粒与明暗修复破损区域，不改变未标记区域。",
        )
    return (
        "请修复图中的破损区域，延续周围笔画与底纹颗粒，不改变未标记区域。",
        "我将修复标记的破损区域并保持周围笔画与底纹一致。",
    )


def _evaluate_heldout(inferencer, val_image_path: Path, out_dir: Path, step_label: str, num_timesteps: int = 50):
    out_dir.mkdir(parents=True, exist_ok=True)
    source = Image.open(val_image_path).convert("RGB")
    w, h = source.size
    gt_rgb = source.crop((max(0, w - 560), 40, max(0, w - 560) + 512, 552))
    gt_arr = np.asarray(gt_rgb)
    transform = ExactImageTransform(512, 16)
    masks = _make_multiscale_masks(512)
    rows = []
    inferencer.model.eval()
    for name, mask in masks.items():
        mask_arr = np.asarray(mask)
        corrupted_rgb = _corrupt_crop(gt_rgb, mask, np.random.default_rng(42))
        corrupted_internal = invert_image(corrupted_rgb)
        instr, comp_instr = _prompt_for_kind("background")
        with torch.no_grad():
            gen_internal = inferencer.run_ar_conditioned_image(
                corrupted_internal,
                generation_size=(512, 512),
                vae_transform=transform,
                num_timesteps=num_timesteps,
                seed=42,
                instruction=instr,
                completion_instruction=comp_instr,
                inpaint_source_image=corrupted_internal,
                inpaint_mask_image=mask,
                inpaint_mask_mode="dilated",
            ).convert("RGB")
        comp_rgb = invert_image(Image.composite(gen_internal, corrupted_internal, mask))
        raw_rgb = invert_image(gen_internal)
        comp_rgb.save(out_dir / f"{step_label}_{name}.png")
        rows.append({
            "step": step_label,
            "scale": name,
            "interior_psnr": round(_psnr(np.asarray(comp_rgb), gt_arr, mask_arr), 3),
            "boundary_jump": round(_boundary_jump(np.asarray(comp_rgb), mask_arr), 3),
            "ring_mae": round(_ring_mae(np.asarray(raw_rgb), gt_arr, mask_arr), 3),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-image", default="examples/FS_12_138_2.jpg")
    parser.add_argument("--val-image", default="examples/FS_12_159_2.jpg")
    parser.add_argument("--model", default="UniHIR")
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--mask-adapter-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    torch.manual_seed(args.seed + local_rank)
    rng = np.random.default_rng(args.seed + local_rank * 1000)

    model, tokenizer, vae, vae_transform, gen_transform, vit_transform, token_ids = load_model(
        args.model, residency="expert"
    )
    inferencer = UniHIRInferencer(
        model, vae, tokenizer, vae_transform, gen_transform, vit_transform, token_ids
    )
    params = attach_p1_adapters(
        model, rank=args.lora_rank, alpha=args.lora_alpha, mask_adapter_only=args.mask_adapter_only
    )
    model.language_model.model.gradient_checkpointing = True
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    out_dir = Path(args.output)
    if local_rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[p1] world_size={world_size} trainable_params={sum(p.numel() for p in params):,}", flush=True)
        pre_rows = _evaluate_heldout(inferencer, Path(args.val_image), out_dir / "eval", "step_0000")
        print(f"[p1-eval] step_0000 {json.dumps(pre_rows)}", flush=True)

    if world_size > 1:
        dist.barrier()

    train_src = Image.open(args.train_image).convert("RGB")
    sw, sh = train_src.size
    transform = ExactImageTransform(512, 16)
    loss_log = []

    step = 0
    optimizer.zero_grad(set_to_none=True)
    while step < args.steps:
        n_chunk = min(args.chunk_size, args.steps - step)
        cached_samples = []

        # Phase 1: prefill context + encode latents in UND mode (minimal mode switching)
        residency = getattr(model, "_expert_residency", None)
        if residency is not None:
            residency.set_mode("und")
        model.eval()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for _ in range(n_chunk):
                cx = int(rng.integers(24, max(25, sw - 536)))
                cy = int(rng.integers(24, max(25, sh - 536)))
                gt_rgb = train_src.crop((cx, cy, cx + 512, cy + 512))
                mask, kind = _sample_mask(rng, 512)
                damaged_rgb = _corrupt_crop(gt_rgb, mask, rng)
                gt_int = invert_image(gt_rgb)
                dmg_int = invert_image(damaged_rgb)

                z0_clean = inferencer._encode_patchified_vae_latent(gt_int, transform).cpu()
                z0_known = inferencer._encode_patchified_vae_latent(dmg_int, transform).cpu()
                m_latent = inferencer._build_latent_inpaint_mask(mask, (512, 512), mode="dilated").cpu()

                ctx = inferencer.init_gen_context()
                ctx = inferencer.update_context_image_gen(dmg_int, ctx, vae=True, vit=True, vae_transform=transform)
                instr, comp_instr = _prompt_for_kind(kind)
                ctx = inferencer.update_context_text(instr, ctx)
                ctx = inferencer.update_context_text(comp_instr, ctx)
                ctx["past_key_values"] = _move_cache(ctx["past_key_values"], torch.device("cpu"))
                cached_samples.append((ctx, z0_clean, z0_known, m_latent))

        # Phase 2: train GEN LoRA + MaskAdapter in GEN mode
        # Keep model.eval() so Bagel/Qwen2MoT routes through forward_inference
        # (with gradient_checkpointing enabled) instead of packed sequence forward_train.
        if residency is not None:
            residency.set_mode("gen")
        model.eval()

        for sample in cached_samples:
            ctx, z0_clean, z0_known, m_latent = sample
            ctx["past_key_values"] = _move_cache(ctx["past_key_values"], device)
            gen_input = model.prepare_vae_latent(
                curr_kvlens=ctx["kv_lens"],
                curr_rope=ctx["ropes"],
                image_sizes=[(512, 512)],
                new_token_ids=token_ids,
            )
            (
                packed_text_ids,
                packed_text_indexes,
                packed_init_noises,
                packed_vae_position_ids,
                packed_vae_token_indexes,
                packed_seqlens,
                packed_position_ids,
                packed_indexes,
                key_values_lens,
                packed_key_value_indexes,
            ) = model._move_inference_tensors(
                gen_input["packed_text_ids"],
                gen_input["packed_text_indexes"],
                gen_input["packed_init_noises"],
                gen_input["packed_vae_position_ids"],
                gen_input["packed_vae_token_indexes"],
                gen_input["packed_seqlens"],
                gen_input["packed_position_ids"],
                gen_input["packed_indexes"],
                gen_input["key_values_lens"],
                gen_input["packed_key_value_indexes"],
            )

            z0 = z0_clean.to(device=device, dtype=torch.bfloat16)
            zk = z0_known.to(device=device, dtype=torch.bfloat16)
            m = m_latent.to(device=device, dtype=torch.bfloat16)
            eps = packed_init_noises.to(device=device, dtype=torch.bfloat16)

            # Logit-normal timestep sampling (Rectified Flow)
            u = torch.randn((), device=device)
            t_val = float(torch.sigmoid(u).clamp(0.02, 0.98).item())
            timestep = torch.full((eps.shape[0],), t_val, device=device, dtype=torch.bfloat16)

            x_t_clean = (1.0 - t_val) * z0 + t_val * eps
            x_t_known = (1.0 - t_val) * zk + t_val * eps
            x_t = m * x_t_clean + (1.0 - m) * x_t_known
            target_v = eps - z0

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred_v = model.forward_flow_train(
                    x_t=x_t,
                    timestep=timestep,
                    packed_vae_token_indexes=packed_vae_token_indexes,
                    packed_vae_position_ids=packed_vae_position_ids,
                    packed_text_ids=packed_text_ids,
                    packed_text_indexes=packed_text_indexes,
                    packed_indexes=packed_indexes,
                    packed_position_ids=packed_position_ids,
                    packed_seqlens=packed_seqlens,
                    key_values_lens=key_values_lens,
                    past_key_values=ctx["past_key_values"],
                    packed_key_value_indexes=packed_key_value_indexes,
                    inpaint_mask=m,
                )
                weights = m * 1.0 + (1.0 - m) * 0.05
                per_token_mse = ((pred_v.float() - target_v.float()) ** 2).mean(dim=-1, keepdim=True)
                loss = (per_token_mse * weights.float()).sum() / weights.float().sum().clamp(min=1e-6)

            (loss / args.grad_accum).backward()
            step += 1

            if step % args.grad_accum == 0 or step == args.steps:
                if world_size > 1:
                    for p in params:
                        if p.grad is not None:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if local_rank == 0:
                loss_val = float(loss.detach().item())
                loss_log.append({"step": step, "loss": round(loss_val, 5), "t": round(t_val, 3)})
                if step % 8 == 0 or step == args.steps:
                    print(f"[p1-train] step={step}/{args.steps} loss={loss_val:.4f} t={t_val:.2f}", flush=True)

            del ctx
            torch.cuda.empty_cache()

    if local_rank == 0:
        ckpt_path = save_p1_adapters(model, out_dir / "p1_lora_adapter.safetensors")
        model.language_model.model.gradient_checkpointing = False
        post_rows = _evaluate_heldout(inferencer, Path(args.val_image), out_dir / "eval", f"step_{step:04d}")
        summary = {
            "steps": args.steps,
            "world_size": world_size,
            "lora_rank": args.lora_rank,
            "checkpoint": str(ckpt_path),
            "pre_eval": pre_rows,
            "post_eval": post_rows,
            "final_loss_mean_last16": round(float(np.mean([r["loss"] for r in loss_log[-16:]])), 5),
        }
        (out_dir / "p1_train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[p1-eval] {json.dumps(summary, ensure_ascii=False)}", flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    os.environ.setdefault("UNIHIR_SDPA_BACKENDS", "efficient,math")
    os.environ.setdefault("UNIHIR_SDPA_QUERY_CHUNK", "128")
    main()
