"""P2 training: Structured-Caption alignment + Caption Dropout on top of P1 checkpoint."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image, ImageDraw

from data.transforms import ExactImageTransform
from local_ar import _edit_mask, _pad_crop, plan_rois
from p1_lora import load_p1_adapters, save_p1_adapters, trainable_parameters
from p1_train import _corrupt_crop, _move_cache, _sample_mask
from utils import UniHIRInferencer, invert_image, load_model


def _partial_box_mask(
    box: dict, crop_x: int, crop_y: int, size: int, rng: np.random.Generator
) -> tuple[Image.Image, str, str]:
    x1 = max(0, box["x1"] - crop_x - 2)
    y1 = max(0, box["y1"] - crop_y - 2)
    x2 = min(size, box["x2"] - crop_x + 2)
    y2 = min(size, box["y2"] - crop_y + 2)
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)

    mode = rng.choice(["full", "left_half", "right_half", "top_half", "bottom_half"])
    mx, my = (x1 + x2) // 2, (y1 + y2) // 2
    if mode == "full":
        draw.rectangle((x1, y1, x2, y2), fill=255)
        return mask, "整字区域剥落缺损", "仅余周边邻字参考"
    if mode == "left_half":
        draw.rectangle((x1, y1, mx, y2), fill=255)
        return mask, "左侧部首笔画缺失", "右侧偏旁与竖画轮廓可见"
    if mode == "right_half":
        draw.rectangle((mx, y1, x2, y2), fill=255)
        return mask, "右侧笔画剥落缺失", "左侧偏旁与起笔结构可见"
    if mode == "top_half":
        draw.rectangle((x1, y1, x2, my), fill=255)
        return mask, "上部字头笔画缺损", "下部横竖与收笔结构可见"
    draw.rectangle((x1, my, x2, y2), fill=255)
    return mask, "下部笔画风化缺失", "上部字头与中宫结构可见"


def _sample_p2_item(
    train_src: Image.Image, boxes: list[dict], rng: np.random.Generator, size: int = 512
) -> tuple[Image.Image, Image.Image, str, str]:
    sw, sh = train_src.size
    valid_boxes = [b for b in boxes if b["x2"] - b["x1"] >= 16 and b["y2"] - b["y1"] >= 16]

    # 15% Caption dropout (unconditional) for CFG
    drop_caption = rng.random() < 0.15

    if valid_boxes and rng.random() < 0.70:
        # Character restoration sample anchored on 1-3 real boxes
        anchor = valid_boxes[int(rng.integers(0, len(valid_boxes)))]
        ax = (anchor["x1"] + anchor["x2"]) // 2
        ay = (anchor["y1"] + anchor["y2"]) // 2
        cx = int(np.clip(ax - size // 2 + rng.integers(-80, 81), 0, max(0, sw - size)))
        cy = int(np.clip(ay - size // 2 + rng.integers(-80, 81), 0, max(0, sh - size)))
        gt_rgb = train_src.crop((cx, cy, cx + size, cy + size))

        in_crop = [
            b for b in valid_boxes
            if b["x1"] >= cx + 16 and b["y1"] >= cy + 16 and b["x2"] <= cx + size - 16 and b["y2"] <= cy + size - 16
        ]
        if not in_crop:
            in_crop = [anchor]
        rng.shuffle(in_crop)
        chosen = in_crop[: int(rng.integers(1, min(4, len(in_crop) + 1)))]

        mask = Image.new("L", (size, size), 0)
        dmg_descs, res_descs, chars = [], [], []
        for b in chosen:
            bm, dd, rd = _partial_box_mask(b, cx, cy, size, rng)
            mask = Image.fromarray(np.maximum(np.asarray(mask), np.asarray(bm)))
            chars.append(b["char"])
            dmg_descs.append(dd)
            res_descs.append(rd)

        damaged_rgb = _corrupt_crop(gt_rgb, mask, rng)
        if drop_caption:
            return gt_rgb, damaged_rgb, mask, ""

        target_str = "、".join(chars)
        caption = (
            f"任务：文字修复\n"
            f"目标文字：{target_str}\n"
            f"损伤：{dmg_descs[0]}\n"
            f"残存结构：{res_descs[0]}\n"
            "风格：参考邻近完整文字\n"
            "约束：保留可见原始笔画，不修改邻字"
        )
        return gt_rgb, damaged_rgb, mask, caption

    # Background restoration sample
    cx = int(rng.integers(24, max(25, sw - size - 24)))
    cy = int(rng.integers(24, max(25, sh - size - 24)))
    gt_rgb = train_src.crop((cx, cy, cx + size, cy + size))
    mask, _ = _sample_mask(rng, size)
    damaged_rgb = _corrupt_crop(gt_rgb, mask, rng)
    if drop_caption:
        return gt_rgb, damaged_rgb, mask, ""
    caption = (
        "任务：底纹修复\n"
        "损伤：局部浅色斑块，黑色底纹不连续\n"
        "参考：邻近完好黑底颗粒\n"
        "操作：延续邻近颗粒与明暗\n"
        "约束：不生成笔画，不改变已有文字"
    )
    return gt_rgb, damaged_rgb, mask, caption


def _evaluate_p2_caption_control(
    inferencer, val_image_path: Path, val_ann_path: Path, out_dir: Path, step_label: str, num_timesteps: int = 50
):
    out_dir.mkdir(parents=True, exist_ok=True)
    source = Image.open(val_image_path).convert("RGB")
    internal = invert_image(source)
    text_merge = val_ann_path.read_text(encoding="utf-8")
    plan = plan_rois(internal.size, text_merge, roi_size=512, context=48, mode="local", annotation_renderer=inferencer.anno_render)
    task = min(plan.tasks, key=lambda t: abs(len(t.boxes_local_px) - 4))
    crop = _pad_crop(internal, task.crop_xyxy).convert("RGB")
    mask = _edit_mask(task, *task.generation_size, border=2, feather=6)
    transform = ExactImageTransform(task.generation_size[0], 16)
    target_chars = "、".join(b.char for b in task.boxes_local_px)

    arms = {
        "correct_char": (
            f"任务：文字修复\n目标文字：{target_chars}\n损伤：局部笔画缺失与剥落\n"
            "风格：参考邻近完整文字\n约束：保留可见原始笔画，不修改邻字"
        ),
        "wrong_char": (
            "任务：文字修复\n目标文字：龍、壽、永、和\n损伤：整字区域剥落缺损\n"
            "风格：参考邻近完整文字\n约束：保留可见原始笔画，不修改邻字"
        ),
        "background_only": (
            "任务：底纹修复\n损伤：局部浅色斑块，黑色底纹不连续\n"
            "参考：邻近完好黑底颗粒\n操作：延续邻近颗粒与明暗\n约束：不生成笔画，不改变已有文字"
        ),
    }

    inferencer.model.eval()
    results = {}
    for cfg_scale in (1.0, 2.5):
        outputs = {}
        w, h = task.generation_size
        montage = Image.new("RGB", (w * 4, h), (240, 240, 240))
        draw = ImageDraw.Draw(montage)
        montage.paste(invert_image(crop), (0, 0))
        draw.text((8, 8), "Input", fill=(255, 0, 0))

        for idx, (name, caption) in enumerate(arms.items(), start=1):
            with torch.no_grad():
                gen = inferencer.run_ar_conditioned_image(
                    crop,
                    generation_size=task.generation_size,
                    vae_transform=transform,
                    num_timesteps=num_timesteps,
                    seed=42,
                    cfg_text_scale=cfg_scale,
                    instruction=caption,
                    completion_instruction="",
                    inpaint_source_image=crop,
                    inpaint_mask_image=mask,
                    inpaint_mask_mode="dilated",
                ).convert("RGB")
            comp = invert_image(Image.composite(gen, crop, mask))
            comp.save(out_dir / f"{step_label}_cfg{cfg_scale}_{name}.png")
            montage.paste(comp, (idx * w, 0))
            draw.text((idx * w + 8, 8), f"{name} (cfg={cfg_scale})", fill=(255, 0, 0))
            outputs[name] = np.asarray(comp, dtype=np.float32)

        montage.save(out_dir / f"{step_label}_cfg{cfg_scale}_montage.png")
        mask_bool = np.asarray(mask) > 0
        base = outputs["correct_char"]
        results[f"cfg_{cfg_scale}"] = {
            name: round(float(np.abs(arr[mask_bool] - base[mask_bool]).mean()), 3)
            for name, arr in outputs.items()
        }
    return {"step": step_label, "target_chars": target_chars, "diffs_vs_correct": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-image", default="examples/FS_12_138_2.jpg")
    parser.add_argument("--ocr-json", required=True)
    parser.add_argument("--val-image", default="examples/FS_12_159_2.jpg")
    parser.add_argument("--val-annotations", default="examples/FS_12_159_2.txt")
    parser.add_argument("--model", default="UniHIR")
    parser.add_argument("--p1-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--seed", type=int, default=100)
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
    load_p1_adapters(model, args.p1_checkpoint, rank=args.lora_rank, alpha=args.lora_alpha)
    params = trainable_parameters(model)
    model.language_model.model.gradient_checkpointing = True
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    ocr_data = json.loads(Path(args.ocr_json).read_text(encoding="utf-8"))
    boxes = ocr_data["boxes"]
    train_src = Image.open(args.train_image).convert("RGB")
    transform = ExactImageTransform(512, 16)

    out_dir = Path(args.output)
    if local_rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[p2] world_size={world_size} ocr_boxes={len(boxes)} trainable_params={sum(p.numel() for p in params):,}", flush=True)
        pre_eval = _evaluate_p2_caption_control(
            inferencer, Path(args.val_image), Path(args.val_annotations), out_dir / "eval", "step_0000"
        )
        print(f"[p2-eval] {json.dumps(pre_eval, ensure_ascii=False)}", flush=True)

    if world_size > 1:
        dist.barrier()

    step = 0
    loss_log = []
    optimizer.zero_grad(set_to_none=True)
    residency = getattr(model, "_expert_residency", None)

    while step < args.steps:
        n_chunk = min(args.chunk_size, args.steps - step)
        cached_samples = []

        if residency is not None:
            residency.set_mode("und")
        model.eval()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for _ in range(n_chunk):
                gt_rgb, damaged_rgb, mask, caption = _sample_p2_item(train_src, boxes, rng, 512)
                gt_int = invert_image(gt_rgb)
                dmg_int = invert_image(damaged_rgb)
                z0_clean = inferencer._encode_patchified_vae_latent(gt_int, transform).cpu()
                z0_known = inferencer._encode_patchified_vae_latent(dmg_int, transform).cpu()
                m_latent = inferencer._build_latent_inpaint_mask(mask, (512, 512), mode="dilated").cpu()

                ctx = inferencer.init_gen_context()
                ctx = inferencer.update_context_image_gen(dmg_int, ctx, vae=True, vit=True, vae_transform=transform)
                if caption:
                    ctx = inferencer.update_context_text(caption, ctx)
                ctx["past_key_values"] = _move_cache(ctx["past_key_values"], torch.device("cpu"))
                cached_samples.append((ctx, z0_clean, z0_known, m_latent))

        if residency is not None:
            residency.set_mode("gen")
        model.eval()

        for ctx, z0_clean, z0_known, m_latent in cached_samples:
            ctx["past_key_values"] = _move_cache(ctx["past_key_values"], device)
            gen_input = model.prepare_vae_latent(
                curr_kvlens=ctx["kv_lens"],
                curr_rope=ctx["ropes"],
                image_sizes=[(512, 512)],
                new_token_ids=token_ids,
            )
            (
                packed_text_ids, packed_text_indexes, packed_init_noises,
                packed_vae_position_ids, packed_vae_token_indexes, packed_seqlens,
                packed_position_ids, packed_indexes, key_values_lens, packed_key_value_indexes,
            ) = model._move_inference_tensors(
                gen_input["packed_text_ids"], gen_input["packed_text_indexes"], gen_input["packed_init_noises"],
                gen_input["packed_vae_position_ids"], gen_input["packed_vae_token_indexes"], gen_input["packed_seqlens"],
                gen_input["packed_position_ids"], gen_input["packed_indexes"], gen_input["key_values_lens"],
                gen_input["packed_key_value_indexes"],
            )

            z0 = z0_clean.to(device=device, dtype=torch.bfloat16)
            zk = z0_known.to(device=device, dtype=torch.bfloat16)
            m = m_latent.to(device=device, dtype=torch.bfloat16)
            eps = packed_init_noises.to(device=device, dtype=torch.bfloat16)

            u = torch.randn((), device=device)
            t_val = float(torch.sigmoid(u).clamp(0.02, 0.98).item())
            timestep = torch.full((eps.shape[0],), t_val, device=device, dtype=torch.bfloat16)

            x_t = m * ((1.0 - t_val) * z0 + t_val * eps) + (1.0 - m) * ((1.0 - t_val) * zk + t_val * eps)
            target_v = eps - z0

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred_v = model.forward_flow_train(
                    x_t=x_t, timestep=timestep, packed_vae_token_indexes=packed_vae_token_indexes,
                    packed_vae_position_ids=packed_vae_position_ids, packed_text_ids=packed_text_ids,
                    packed_text_indexes=packed_text_indexes, packed_indexes=packed_indexes,
                    packed_position_ids=packed_position_ids, packed_seqlens=packed_seqlens,
                    key_values_lens=key_values_lens, past_key_values=ctx["past_key_values"],
                    packed_key_value_indexes=packed_key_value_indexes, inpaint_mask=m,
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
                loss_log.append({"step": step, "loss": round(loss_val, 5)})
                if step % 16 == 0 or step == args.steps:
                    print(f"[p2-train] step={step}/{args.steps} loss={loss_val:.4f}", flush=True)

            del ctx
            torch.cuda.empty_cache()

    if local_rank == 0:
        ckpt_path = save_p1_adapters(model, out_dir / "p2_lora_adapter.safetensors")
        model.language_model.model.gradient_checkpointing = False
        post_eval = _evaluate_p2_caption_control(
            inferencer, Path(args.val_image), Path(args.val_annotations), out_dir / "eval", f"step_{step:04d}"
        )
        summary = {
            "steps": args.steps,
            "checkpoint": str(ckpt_path),
            "pre_eval": pre_eval,
            "post_eval": post_eval,
            "final_loss_mean_last16": round(float(np.mean([r["loss"] for r in loss_log[-16:]])), 5),
        }
        (out_dir / "p2_train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[p2-eval] {json.dumps(summary, ensure_ascii=False)}", flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    os.environ.setdefault("UNIHIR_SDPA_BACKENDS", "efficient,math")
    os.environ.setdefault("UNIHIR_SDPA_QUERY_CHUNK", "128")
    main()
