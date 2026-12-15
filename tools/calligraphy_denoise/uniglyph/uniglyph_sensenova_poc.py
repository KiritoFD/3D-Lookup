"""UniGlyph prototype on a single SenseNova-U1.6 model instance.

Modes:
  direct     S0: binary -> it2i_generate
  assisted   S1: binary+raw+CV candidates -> chat -> it2i_generate -> local composite
  oracle     S2: binary+known defect mask -> it2i_generate -> local composite
  interleave S3: native interleave_gen (text+image) on binary/raw

The model is loaded once through the official SenseNova helpers.  Understanding
and generation share the same instance; the first version passes images and
instructions explicitly (no shared KV cache).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image

import sensenova_u1
from sensenova_u1.models.neo_unify.utils import load_image_native
from sensenova_u1.utils import (
    load_model_and_tokenizer_for_format,
    make_offload_ctx,
    vram_mode_keeps_generation_resident,
    vram_mode_to_prefetch_count,
)

from common import metrics, parse_json_object
from cv_candidates import allowed_region, annotated_binary, extract_candidates, four_view, guidance_image, ink_mask

UNDERSTAND_PROMPT = """你是书法单字修复的观察者。四宫格依次是：左上原扫描灰度图，右上当前二值图，左下STD字形参考，右下带编号框的候选图（红框=待检查污点，蓝框=待检查短缺口）。框只是候选，不是结论；不要把合法点画、飞锋、飞白、牵丝误判为污点。
请先独立读字（不确定写 unknown），再逐个判断候选：remove=确属外来污点应去除，add=确有原灰度弱墨证据的短缺口应补，keep=合法笔画或结构应保留，abstain=证据不足。
只输出一个 JSON 对象，不要输出坐标：{"literal_read":"...", "decisions":[{"roi_id":"remove_01","action":"remove|add|keep|abstain","reason":"简短理由"}]}"""

EDIT_PROMPT = """这是一张白底黑墨的书法单字二值图。只去除不属于汉字笔画的孤立噪点、附着墨渍和污损，必要时补回有原扫描弱墨证据的短断笔。严格保持原有字形、书体、笔法、笔画粗细、飞白、锋芒、位置、比例、留白和画幅；不要重新书写成另一种字体，不要增删偏旁或改变字符结构。输出干净的白底黑墨单字图，不要文字说明、边框或彩色标记。"""

GUIDED_PROMPT = """图1是当前白底黑墨的书法单字二值图，图2是严格同坐标的原扫描灰度证据，图3是局部编辑引导图（黑色为现有墨迹，红色为待检查/去除的污点候选，蓝色为待检查/补回的短缺口候选；彩色只是标注，不是笔画）。请依据原扫描证据，只去掉红色标注中的外来污点，只补回蓝色标注中有原灰度证据的短缺口，其余区域保持原样。严格保留书体、笔法、笔画粗细、飞白、锋芒、位置和画幅，不要重写整字，输出干净的白底黑墨单字图，不要保留彩色标记。"""

ORACLE_PROMPT = """图1是当前白底黑墨的书法单字二值图，图2是已知缺陷位置的引导图（黑色为现有墨迹，红色像素是确属外来污点、应删除，蓝色像素是确属缺失笔画、应补回；彩色只是标注，不是笔画）。请严格按引导图修复：删除红色污点、补回蓝色笔画，其余像素和书体风格完全保持，不重写整字，不改变偏旁结构。输出干净的白底黑墨单字图，不要保留彩色标记。"""

INTERLEAVE_SYSTEM = """You are a multimodal assistant capable of reasoning with both text and images. You support two modes:

Think Mode: When reasoning is needed, you MUST start with a <think></think> block and place all reasoning inside it. You MUST interleave text with generated images using tags like <image1>, <image2>. Images can ONLY be generated between <think> and </think>, and may be referenced in the final answer.

Non-Think Mode: When no reasoning is needed, directly provide the answer without reasoning. Do not use tags like <image1>, <image2>; present any images naturally alongside the text.

After the think block, always provide a concise, user-facing final answer. The answer may include text, images, or both. Match the user's language in both reasoning and the final answer."""

INTERLEAVE_PROMPT = """图1是当前白底黑墨的书法单字二值图，图2是严格同坐标的原扫描灰度图。请先在<think>中检查哪些墨点属于外来污点、哪些短缺口有原灰度弱墨证据，并规划如何保持原字形与笔法；然后在<think>中生成修复后的白底黑墨单字图<image1>。只做必要去污和短笔恢复，不重写整字，不改变书体和画幅。"""


def denorm_to_pil(tensor):
    value = tensor.detach().float().cpu()
    if value.ndim == 4:
        value = value[0]
    value = (value * 0.5 + 0.5).clamp(0, 1)
    array = (value.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(array)


def load_rgb(path):
    return Image.open(path).convert("RGB")


def save_rgb(path, array):
    Image.fromarray(np.asarray(array, np.uint8)).save(path)


def save_binary(path, ink):
    image = np.where(ink, 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), image)


def threshold_generated(pil_image, size=256):
    gray = np.asarray(pil_image.convert("L"))
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return resized < 128


def gpu_stats():
    """Best-effort GPU memory/power/utilization snapshot for experiment logs."""
    stats = {}
    try:
        stats["allocated_gib"] = round(torch.cuda.memory_allocated() / 1024**3, 2)
        stats["reserved_gib"] = round(torch.cuda.memory_reserved() / 1024**3, 2)
        stats["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    except Exception as error:
        stats["torch_error"] = str(error)
    try:
        import subprocess
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw,power.limit",
             "--format=csv,noheader,nounits"], text=True, timeout=5).strip()
        parts = [part.strip() for part in output.split(",")]
        if len(parts) >= 4:
            stats.update({"gpu_mem_used_mib": float(parts[0]), "gpu_util_pct": float(parts[1]),
                          "power_w": float(parts[2]), "power_limit_w": float(parts[3])})
    except Exception as error:
        stats["nvidia_smi_error"] = str(error)
    return stats


class UniGlyph:
    def __init__(self, model_path, device="cuda", vram_mode="full", dtype=torch.bfloat16, attn_backend="sdpa",
                 fast_vram_fraction=0.90, fast_vram_headroom_gib=1.0,
                 fast_activation_reserve_gib=3.0, fast_vram_budget_gib=20.0,
                 prefetch_count=0, gguf_checkpoint=None, model_format="auto"):
        sensenova_u1.set_attn_backend(attn_backend)
        self.device = device
        self.vram_mode = vram_mode
        self.fast_vram_fraction = fast_vram_fraction
        self.fast_vram_headroom_gib = fast_vram_headroom_gib
        self.fast_activation_reserve_gib = fast_activation_reserve_gib
        self.fast_vram_budget_gib = fast_vram_budget_gib
        self.gguf_checkpoint = gguf_checkpoint
        self.model_format = model_format
        self.prefetch_count = prefetch_count if prefetch_count > 0 else vram_mode_to_prefetch_count(vram_mode)
        started = time.time()
        self.model, self.tokenizer = load_model_and_tokenizer_for_format(
            str(model_path), model_format=model_format, gguf_checkpoint=gguf_checkpoint,
            dtype=dtype, device=device, for_offload=self.prefetch_count > 0)
        self.load_seconds = time.time() - started
        print(f"[load] {model_path} format={model_format} gguf={gguf_checkpoint} in {self.load_seconds:.1f}s "
              f"vram_mode={vram_mode} prefetch={self.prefetch_count} budget_gib={fast_vram_budget_gib} "
              f"stats={gpu_stats()}", flush=True)

    def _ctx(self):
        return make_offload_ctx(
            self.model, self.prefetch_count, self.device,
            keep_generation_resident=vram_mode_keeps_generation_resident(self.vram_mode),
            fast_vram_fraction=self.fast_vram_fraction,
            fast_vram_headroom_gib=self.fast_vram_headroom_gib,
            fast_activation_reserve_gib=self.fast_activation_reserve_gib,
            fast_vram_budget_gib=self.fast_vram_budget_gib)

    @torch.inference_mode()
    def understand(self, board, max_new_tokens=512):
        pixel_values, grid_hw = load_image_native(board)
        pixel_values = pixel_values.to(self.device, dtype=self.model.dtype)
        grid_hw = grid_hw.to(self.device)
        generation_config = dict(max_new_tokens=max_new_tokens, do_sample=False)
        started = time.time()
        with self._ctx() as offloaded:
            response, _ = offloaded.chat(self.tokenizer, pixel_values, UNDERSTAND_PROMPT,
                                         generation_config, history=None, return_history=True,
                                         grid_hw=grid_hw)
        elapsed = time.time() - started
        print(f"[chat] {elapsed:.1f}s stats={gpu_stats()} response={str(response)[:300]}", flush=True)
        return response, elapsed

    @torch.inference_mode()
    def edit(self, prompt, images, size=512, steps=50, seed=42, cfg_scale=4.0,
             img_cfg_scale=1.0, timestep_shift=3.0, think_mode=False):
        started = time.time()
        with self._ctx() as offloaded:
            output = offloaded.it2i_generate(
                self.tokenizer, prompt, list(images), image_size=(size, size),
                cfg_scale=cfg_scale, img_cfg_scale=img_cfg_scale, cfg_norm="none",
                timestep_shift=timestep_shift, cfg_interval=(0.0, 1.0),
                num_steps=steps, batch_size=1, think_mode=think_mode, seed=seed)
        elapsed = time.time() - started
        if think_mode:
            tensor, think_text = output
            image = denorm_to_pil(tensor)
            return image, think_text, elapsed
        image = denorm_to_pil(output)
        print(f"[edit] {elapsed:.1f}s size={size} steps={steps} stats={gpu_stats()}", flush=True)
        return image, "", elapsed

    @torch.inference_mode()
    def interleave(self, prompt, images, size=512, steps=50, seed=42, max_new_tokens=512, think_mode=True):
        started = time.time()
        config = SimpleNamespace(max_new_tokens=max_new_tokens)
        with self._ctx() as offloaded:
            text, image_tensors = offloaded.interleave_gen(
                self.tokenizer, prompt, images=list(images), generation_config=config,
                cfg_scale=4.0, img_cfg_scale=1.0, cfg_norm="none",
                timestep_shift=3.0, cfg_interval=(0.0, 1.0), image_size=(size, size),
                num_steps=steps, max_images=2, think_mode=think_mode,
                system_message=INTERLEAVE_SYSTEM, seed=seed, verbose=True)
        elapsed = time.time() - started
        pil_images = []
        for tensor in image_tensors:
            if isinstance(tensor, (list, tuple)):
                tensor = tensor[0]
            if tensor.ndim == 3:
                tensor = tensor[None]
            pil_images.append(denorm_to_pil(tensor))
        print(f"[interleave] {elapsed:.1f}s stats={gpu_stats()} images={len(pil_images)} text={str(text)[:200]}", flush=True)
        return text, pil_images, elapsed


def build_prompt(mode, sample, candidates, decisions):
    if mode == "direct":
        return EDIT_PROMPT
    if mode == "assisted":
        lines = ["理解阶段对局部候选的判断（只作为编辑参考，若与原图证据冲突可忽略）："]
        for item in decisions:
            lines.append(f"{item.get('roi_id')}: {item.get('action')} ({item.get('reason', '')})")
        return GUIDED_PROMPT + "\n" + "\n".join(lines)
    if mode == "oracle":
        return ORACLE_PROMPT
    raise ValueError(mode)


def process_sample(engine, sample, args, out_dir):
    sample_id = sample["id"]
    started = time.time()
    binary_gray = cv2.imread(sample["binary"], cv2.IMREAD_GRAYSCALE)
    raw_gray = cv2.imread(sample["raw"], cv2.IMREAD_GRAYSCALE)
    if binary_gray is None or raw_gray is None:
        raise FileNotFoundError(sample)
    binary_gray = cv2.resize(binary_gray, (256, 256), interpolation=cv2.INTER_AREA)
    raw_gray = cv2.resize(raw_gray, (256, 256), interpolation=cv2.INTER_AREA)
    ink = ink_mask(binary_gray)
    std_gray = cv2.imread(sample["std"], cv2.IMREAD_GRAYSCALE) if sample.get("std") else np.full((256, 256), 255, np.uint8)
    std_gray = cv2.resize(std_gray, (256, 256), interpolation=cv2.INTER_AREA)
    candidates = extract_candidates(ink, raw_gray, limit=args.max_candidates)
    oracle_mask = None
    if sample.get("defect_mask") and Path(sample["defect_mask"]).exists():
        oracle_mask = cv2.imread(sample["defect_mask"], cv2.IMREAD_GRAYSCALE) > 127
    record = {"id": sample_id, "mode": args.mode, "kind": sample.get("kind", "real"), "literal": sample.get("literal", ""),
              "candidate_count": len(candidates), "started": time.time()}
    annotated = annotated_binary(binary_gray, candidates)
    raw_rgb = np.stack([raw_gray] * 3, -1)
    std_rgb = np.stack([std_gray] * 3, -1)
    binary_rgb = np.stack([binary_gray] * 3, -1)
    board = four_view(raw_gray, binary_gray, std_gray, annotated)
    save_rgb(out_dir / f"{sample_id}_four_view.png", board)

    understanding_text, chat_seconds = "", 0.0
    decisions = []
    if args.mode in ("assisted", "oracle"):
        if args.mode == "assisted" or args.understand_oracle:
            try:
                understanding_text, chat_seconds = engine.understand(Image.fromarray(board), args.max_new_tokens)
                parsed = parse_json_object(understanding_text)
                decisions = parsed.get("decisions", [])
                record["literal_read"] = parsed.get("literal_read", "")
                record["decisions"] = decisions
                (out_dir / f"{sample_id}_understanding.json").write_text(
                    json.dumps({"raw": understanding_text, "parsed": parsed}, ensure_ascii=False, indent=2))
            except Exception as error:
                record["understanding_error"] = str(error)
                (out_dir / f"{sample_id}_understanding.txt").write_text(str(understanding_text))
    record["chat_seconds"] = chat_seconds

    # Build edit inputs.
    if args.mode == "direct":
        images = [Image.fromarray(binary_rgb)]
    elif args.mode == "assisted":
        guide = guidance_image(binary_gray, candidates)
        save_rgb(out_dir / f"{sample_id}_guide.png", guide)
        images = [Image.fromarray(binary_rgb), Image.fromarray(guide)]
        if args.edit_raw:
            images.insert(1, Image.fromarray(raw_rgb))
    elif args.mode == "oracle":
        guide = guidance_image(binary_gray, [], oracle_mask=oracle_mask)
        save_rgb(out_dir / f"{sample_id}_guide.png", guide)
        images = [Image.fromarray(binary_rgb), Image.fromarray(guide)]
        if args.edit_raw:
            images.insert(1, Image.fromarray(raw_rgb))
    else:
        images = [Image.fromarray(binary_rgb), Image.fromarray(raw_rgb)]

    gen_seconds = 0.0
    try:
        if args.no_generate:
            record["generation_skipped"] = True
        else:
            if args.mode == "interleave":
                text, generated_images, gen_seconds = engine.interleave(
                    INTERLEAVE_PROMPT, images, size=args.size, steps=args.steps, seed=args.seed,
                    max_new_tokens=args.max_new_tokens, think_mode=not args.no_think)
                record["interleave_text"] = text
                if not generated_images:
                    raise RuntimeError("interleave_gen produced no image")
                generated = generated_images[-1]
            else:
                prompt = build_prompt(args.mode, sample, candidates, decisions)
                generated, think_text, gen_seconds = engine.edit(
                    prompt, images, size=args.size, steps=args.steps, seed=args.seed,
                    cfg_scale=args.cfg_scale, img_cfg_scale=args.img_cfg_scale,
                    timestep_shift=args.timestep_shift, think_mode=args.think_mode)
                if think_text:
                    record["edit_think"] = think_text
            record["generate_seconds"] = gen_seconds
            generated_path = out_dir / f"{sample_id}_generated.png"
            generated.save(generated_path)
            record["generated_path"] = str(generated_path)
            pred = threshold_generated(generated, 256)
            save_binary(out_dir / f"{sample_id}_generated_binary.png", pred)
            # Local composite: outside the allowed ROI, restore the exact input pixels.
            if args.mode == "assisted":
                allowed = allowed_region(ink.shape, candidates=candidates, margin=args.margin)
            elif args.mode == "oracle":
                allowed = allowed_region(ink.shape, oracle_mask=oracle_mask, margin=args.margin)
            else:
                allowed = np.ones(ink.shape, bool)
            composite = np.where(allowed, pred, ink)
            if not allowed.any():
                composite = ink.copy()
            save_binary(out_dir / f"{sample_id}_composite.png", composite)
            save_binary(out_dir / f"{sample_id}_remove_mask.png", ink & ~composite)
            save_binary(out_dir / f"{sample_id}_add_mask.png", composite & ~ink)
            record["allowed_pixels"] = int(allowed.sum())
            record["changed_pixels"] = int((composite != ink).sum())
            if sample.get("target") and Path(sample["target"]).exists():
                target = cv2.imread(sample["target"], cv2.IMREAD_GRAYSCALE)
                target = cv2.resize(target, (256, 256), interpolation=cv2.INTER_AREA) < 128
                record["direct_metrics"] = metrics(pred, target)
                record["composite_metrics"] = metrics(composite, target)
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
        print(f"[error] {sample_id}: {record['error']}", flush=True)
    record["total_seconds"] = time.time() - started
    (out_dir / f"{sample_id}_result.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="/root/Workspace/SenseNova-U1")
    parser.add_argument("--model", default="/root/Workspace/models/SenseNova-U1.6-8B-MoT")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("direct", "assisted", "oracle", "interleave"), default="assisted")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--vram-mode", default="full")
    parser.add_argument("--gguf", default=None, help="Optional GGUF checkpoint path; requires --model-format gguf or auto.")
    parser.add_argument("--model-format", default="auto")
    parser.add_argument("--fast-vram-fraction", type=float, default=0.90)
    parser.add_argument("--fast-vram-headroom-gib", type=float, default=1.0)
    parser.add_argument("--fast-activation-reserve-gib", type=float, default=3.0)
    parser.add_argument("--fast-vram-budget-gib", type=float, default=20.0)
    parser.add_argument("--prefetch-count", type=int, default=0, help="Override async prefetch layers (0=official mode mapping).")
    parser.add_argument("--edit-raw", action="store_true")
    parser.add_argument("--think-mode", action="store_true")
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--understand-oracle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    parser.add_argument("--img-cfg-scale", type=float, default=1.0)
    parser.add_argument("--timestep-shift", type=float, default=3.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-candidates", type=int, default=12)
    parser.add_argument("--margin", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-generate", action="store_true")
    parser.add_argument("--attn-backend", default="sdpa")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    samples = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        samples = samples[:args.limit]
    # Make sure the model is imported from the requested official repo.
    import sys
    if args.repo and args.repo not in sys.path:
        sys.path.insert(0, args.repo)
    engine = UniGlyph(args.model, vram_mode=args.vram_mode, attn_backend=args.attn_backend,
                      fast_vram_fraction=args.fast_vram_fraction,
                      fast_vram_headroom_gib=args.fast_vram_headroom_gib,
                      fast_activation_reserve_gib=args.fast_activation_reserve_gib,
                      fast_vram_budget_gib=args.fast_vram_budget_gib,
                      prefetch_count=args.prefetch_count, gguf_checkpoint=args.gguf,
                      model_format=args.model_format)
    records = []
    for sample in samples:
        record = process_sample(engine, sample, args, args.out)
        records.append(record)
        print(json.dumps({k: record.get(k) for k in ("id", "mode", "kind", "chat_seconds", "generate_seconds", "error")}, ensure_ascii=False), flush=True)
    summary = {"model": args.model, "mode": args.mode, "size": args.size, "steps": args.steps,
               "vram_mode": args.vram_mode, "gguf": args.gguf, "model_format": args.model_format,
               "fast_vram_budget_gib": args.fast_vram_budget_gib,
               "fast_vram_headroom_gib": args.fast_vram_headroom_gib,
               "fast_activation_reserve_gib": args.fast_activation_reserve_gib,
               "prefetch_count": engine.prefetch_count,
               "edit_raw": args.edit_raw, "load_seconds": engine.load_seconds,
               "final_gpu_stats": gpu_stats(), "samples": len(records), "records": records}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[done] {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
