import json
import os
import re
import time
import hashlib
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from typing import List, Dict, Optional, Union, Any

import torch
import numpy as np
from PIL import Image

from modeling.autoencoder import load_ae
from modeling.qwen2 import Qwen2Tokenizer
from data.transforms import ImageTransform
from modeling.bagel.qwen2_navit import NaiveCache
from data.data_utils import pil_img2rgb, add_special_tokens
from modeling.infer import FusionCharAnnotator, AnnotationRenderer
from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, load_checkpoint_in_model, init_empty_weights
from modeling.expert_residency import ExpertResidencyManager
from modeling.bagel import (
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
)
VLM_THINK_SYSTEM_PROMPT = '''You should first think about the reasoning process in the mind and then provide the user with the answer.
The reasoning process is enclosed within <think> </think> tags, i.e. <think> reasoning process here </think> answer here'''

GEN_THINK_SYSTEM_PROMPT = '''You should first think about the planning process in the mind and then generate the image.
The planning process is enclosed within <think> </think> tags, i.e. <think> planning process here </think> image here'''


class InterleaveInferencer:
    def __init__(self, model, vae_model, tokenizer, vae_transform, vae_transform_gen, vit_transform, new_token_ids,
                 vae_cache_dir=None, vae_cache_id=None):
        self.model = model
        self.vae_model = vae_model
        self.tokenizer = tokenizer
        self.vae_transform = vae_transform
        self.vit_transform = vit_transform
        self.vae_transform_gen = vae_transform_gen
        self.new_token_ids = new_token_ids
        self.vae_cache_dir = Path(vae_cache_dir) if vae_cache_dir else None
        self.vae_cache_id = vae_cache_id
        self._timing = os.environ.get("UNIHIR_TIMING") == "1"
        self._remote_vlm = os.environ.get("UNIHIR_REMOTE_VLM") == "1"
        # Draft localization needs pixel-accurate boxes, which the remote VLM
        # does not produce reliably (measured); keep it local unless opted in.
        self._remote_draft = self._remote_vlm and os.environ.get("UNIHIR_REMOTE_DRAFT") == "1"
        if self.vae_cache_dir is not None and self.vae_cache_id is None:
            raise ValueError("vae_cache_id is required when VAE caching is enabled")
        self.fusion_render = FusionCharAnnotator(opacity=160, mask_color=(100, 150, 255), mask_shape='square')
        self.anno_render = AnnotationRenderer(
            opacity=220,
            font_size=42,
            mask_color=(100, 150, 255),
            text_color=(0, 0, 0),
            mask_shape='square',
            text_bold=True,
            bold_strength=1,
            text_stroke_width=0,
            text_stroke_color=(0, 0, 0),
        )

    def _timing_start(self):
        if not self._timing:
            return None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        return time.perf_counter()

    def _timing_report(self, label, started):
        if started is None:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / (1 << 30)
        else:
            peak = 0.0
        print(f"[timing] {label}: {time.perf_counter() - started:.2f}s peak_allocated={peak:.2f}GiB", flush=True)

    def _cached_vae_encode(self, padded_images):
        images = padded_images.detach().cpu().contiguous()
        digest = hashlib.sha256()
        digest.update(self.vae_cache_id.encode())
        digest.update(str((images.shape, images.dtype)).encode())
        digest.update(images.numpy().tobytes())
        cache_path = self.vae_cache_dir / f"{digest.hexdigest()}.pt"
        if cache_path.exists():
            return torch.load(cache_path, map_location="cpu", weights_only=True)

        vae_dtype = next(self.vae_model.parameters()).dtype
        vae_device = next(self.vae_model.parameters()).device
        latent = self.vae_model.encode(images.to(device=vae_device, dtype=vae_dtype))
        self.vae_cache_dir.mkdir(parents=True, exist_ok=True)
        temporary_path = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
        torch.save(latent.cpu(), temporary_path)
        os.replace(temporary_path, cache_path)
        return latent

    def init_gen_context(self):
        gen_context = {
            'kv_lens': [0],
            'ropes': [0],
            'past_key_values': NaiveCache(self.model.config.llm_config.num_hidden_layers),
        }
        return gen_context

    @torch.no_grad()
    def update_context_text(self, text, gen_context):
        _t0 = self._timing_start()

        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        generation_input, kv_lens, ropes = self.model.prepare_prompts(
            curr_kvlens=kv_lens,
            curr_rope=ropes,
            prompts=[text],
            tokenizer=self.tokenizer,
            new_token_ids=self.new_token_ids,
        )
        past_key_values = self.model.forward_cache_update_text(past_key_values, **generation_input)
        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values

        self._timing_report("update_context_text", _t0)
        return gen_context

    @torch.no_grad()
    def update_context_image(self, image, gen_context, vae=True, vit=True):

        assert vae or vit
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes =  gen_context['ropes']

        if vae:
            ## update vae
            generation_input, kv_lens, ropes = self.model.prepare_vae_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                images=[image],
                transforms=self.vae_transform,
                new_token_ids=self.new_token_ids,
            )
            if self.vae_cache_dir is not None:
                generation_input['padded_latent'] = self._cached_vae_encode(generation_input['padded_images'])
            past_key_values = self.model.forward_cache_update_vae(self.vae_model, past_key_values, **generation_input)

        if vit:
            ## update vit
            generation_input, kv_lens, ropes = self.model.prepare_vit_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                images=[image],
                transforms=self.vit_transform,
                new_token_ids=self.new_token_ids,
            )
            past_key_values = self.model.forward_cache_update_vit(past_key_values, **generation_input)

        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values

        return gen_context

    @torch.no_grad()
    def update_context_image_gen(self, image, gen_context, vae=True, vit=True, vae_transform=None):

        assert vae or vit
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes =  gen_context['ropes']

        if vae:
            ## update vae
            transform = vae_transform or self.vae_transform_gen
            generation_input, kv_lens, ropes = self.model.prepare_vae_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                images=[image],
                transforms=transform,
                new_token_ids=self.new_token_ids,
            )
            padded_hw = tuple(generation_input['padded_images'].shape[-2:])
            expected_hw = image.size[::-1]
            if padded_hw != expected_hw:
                raise RuntimeError(f"AR VAE input size changed: {padded_hw} != {expected_hw}")
            if self._timing:
                latent_grid = generation_input['patchified_vae_latent_shapes'][0]
                print(
                    f"[ar-shape] input={image.size} padded_hw={padded_hw} "
                    f"vae_latent_grid={latent_grid}",
                    flush=True,
                )
            if self.vae_cache_dir is not None:
                generation_input['padded_latent'] = self._cached_vae_encode(generation_input['padded_images'])
            past_key_values = self.model.forward_cache_update_vae(self.vae_model, past_key_values, **generation_input)

        if vit:
            ## update vit
            generation_input, kv_lens, ropes = self.model.prepare_vit_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                images=[image],
                transforms=self.vit_transform,
                new_token_ids=self.new_token_ids,
            )
            past_key_values = self.model.forward_cache_update_vit(past_key_values, **generation_input)

        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values

        return gen_context

    @torch.no_grad()
    def run_ar_conditioned_image(
        self,
        condition,
        *,
        generation_size=None,
        vae_transform=None,
        num_timesteps=50,
        seed=None,
        cfg_text_scale=1.0,
        cfg_img_scale=1.0,
        cfg_interval=(0.0, 1.0),
        timestep_shift=3.0,
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        instruction=None,
        completion_instruction=None,
        reference_image=None,
        reference_vae_transform=None,
        reference_vit_only=False,
        inpaint_source_image=None,
        inpaint_mask_image=None,
        inpaint_mask_mode="dilated",
        region_xyxy=None,
        record_z0_steps=None,
        z0_trajectory=None,
    ):
        transform = vae_transform or self.vae_transform_gen
        transformed = transform.resize_transform(condition)
        if generation_size is not None and transformed.size != generation_size:
            raise ValueError(f"AR transform changed size: {transformed.size} != {generation_size}")

        rng_context = (
            torch.random.fork_rng(devices=list(range(torch.cuda.device_count())))
            if seed is not None else nullcontext()
        )
        with rng_context:
            if seed is not None:
                torch.manual_seed(seed)
            with torch.autocast(device_type="cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                context = self.init_gen_context()
                cfg_text_context = deepcopy(context) if cfg_text_scale > 1.0 else None
                cfg_img_context = deepcopy(context) if cfg_img_scale > 1.0 else None
                context = self.update_context_image_gen(
                    transformed, context, vae=True, vit=True, vae_transform=transform
                )
                if reference_image is not None:
                    ref_transform = reference_vae_transform or transform
                    reference = ref_transform.resize_transform(reference_image.convert("RGB"))
                    if reference_vae_transform is None and reference.size != transformed.size:
                        raise ValueError(
                            f"reference image size changed: {reference.size} != {transformed.size}"
                        )
                    context = self.update_context_image_gen(
                        reference, context, vae=not reference_vit_only, vit=True, vae_transform=ref_transform
                    )
                if cfg_text_scale > 1.0:
                    cfg_text_context = deepcopy(context)
                prompt = "请参考图2中的蓝色mask及其中对应的文字内容，对图1中破损区域的字体进行修复。修复时需确保字体风格与图1中其他完好字体保持一致，同时不得影响其他完好字体的内容和样式。" if instruction is None else instruction
                if prompt:
                    context = self.update_context_text(prompt, context)
                    if cfg_img_context is not None:
                        cfg_img_context = self.update_context_text(prompt, cfg_img_context)
                comp_prompt = "我将根据图中破损图片以及破损定位图，对破损图片的破损区域进行字体风格一致的修复，最终输出风格一致的完好图片" if completion_instruction is None else completion_instruction
                if comp_prompt:
                    context = self.update_context_text(comp_prompt, context)
                inpaint_known_latent = None
                inpaint_mask = None
                if inpaint_source_image is not None and inpaint_mask_image is not None:
                    source_resized = transform.resize_transform(inpaint_source_image.convert("RGB"))
                    if source_resized.size != transformed.size:
                        raise ValueError(
                            f"inpaint source size mismatch: {source_resized.size} != {transformed.size}"
                        )
                    inpaint_known_latent = self._encode_patchified_vae_latent(source_resized, transform)
                    inpaint_mask = self._build_latent_inpaint_mask(
                        inpaint_mask_image, transformed.size[::-1], mode=inpaint_mask_mode
                    )
                generated = self.gen_image(
                    transformed.size[::-1],
                    context,
                    cfg_text_precontext=cfg_text_context,
                    cfg_img_precontext=cfg_img_context,
                    cfg_text_scale=cfg_text_scale,
                    cfg_img_scale=cfg_img_scale,
                    cfg_interval=cfg_interval,
                    timestep_shift=timestep_shift,
                    num_timesteps=num_timesteps,
                    cfg_renorm_min=cfg_renorm_min,
                    cfg_renorm_type=cfg_renorm_type,
                    inpaint_known_latent=inpaint_known_latent,
                    inpaint_mask=inpaint_mask,
                    region_xyxy=region_xyxy,
                    record_z0_steps=record_z0_steps,
                    z0_trajectory=z0_trajectory,
                )

        expected_out_size = (
            (region_xyxy[2] - region_xyxy[0], region_xyxy[3] - region_xyxy[1])
            if region_xyxy is not None
            else transformed.size
        )
        if generated.size != expected_out_size:
            raise RuntimeError(f"AR output size mismatch: {generated.size} != {expected_out_size}")
        if self._timing:
            print(f"[ar-shape] flow_hw={transformed.size[::-1]} output={generated.size}", flush=True)
        return generated

    def _encode_patchified_vae_latent(self, image, vae_transform):
        tensor = vae_transform(image).unsqueeze(0)
        if self.vae_cache_dir is not None:
            padded_latent = self._cached_vae_encode(tensor)
        else:
            vae_dtype = next(self.vae_model.parameters()).dtype
            vae_device = next(self.vae_model.parameters()).device
            padded_latent = self.vae_model.encode(tensor.to(device=vae_device, dtype=vae_dtype))
        H, W = tensor.shape[-2:]
        h = H // self.model.latent_downsample
        w = W // self.model.latent_downsample
        p = self.model.latent_patch_size
        latent = padded_latent[0, :, :h * p, :w * p].reshape(self.model.latent_channel, h, p, w, p)
        return torch.einsum("chpwq->hwpqc", latent).reshape(-1, p * p * self.model.latent_channel)

    def _build_latent_inpaint_mask(self, mask_image, image_shape, mode="dilated"):
        H, W = image_shape
        downsample = self.model.latent_downsample
        h = H // downsample
        w = W // downsample
        mask_l = mask_image.convert("L")
        if mask_l.size != (W, H):
            mask_l = mask_l.resize((W, H), Image.Resampling.BILINEAR)
        if mode == "bilinear":
            small = mask_l.resize((w, h), Image.Resampling.BILINEAR)
            arr = np.asarray(small, dtype=np.float32) / 255.0
            return torch.from_numpy(arr.reshape(h * w, 1)).clamp(0.0, 1.0)
        if mode != "dilated":
            raise ValueError(f"Unknown latent inpaint mask mode: {mode!r}")
        arr = (np.asarray(mask_l, dtype=np.float32) > 0).astype(np.float32)
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        pooled = torch.nn.functional.max_pool2d(tensor, kernel_size=downsample, stride=downsample)
        dilated = torch.nn.functional.max_pool2d(pooled, kernel_size=3, stride=1, padding=1)
        return dilated.reshape(h * w, 1).clamp(0.0, 1.0)

    @torch.no_grad()
    def gen_image(
        self,
        image_shape,
        gen_context,
        cfg_text_scale=4.0,
        cfg_img_scale=1.5,

        cfg_text_precontext=None,
        cfg_img_precontext=None,
        cfg_interval=(0.4, 1.0),
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",

        num_timesteps=50,
        timestep_shift=3.0,
        inpaint_known_latent=None,
        inpaint_mask=None,
        region_xyxy=None,
        record_z0_steps=None,
        z0_trajectory=None,
    ):
        _t0 = self._timing_start()
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        if region_xyxy is not None:
            out_shape = (region_xyxy[3] - region_xyxy[1], region_xyxy[2] - region_xyxy[0])
            generation_input = self.model.prepare_vae_latent_region(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                full_image_size=image_shape,
                region_xyxy=region_xyxy,
                new_token_ids=self.new_token_ids,
            )
        else:
            out_shape = image_shape
            generation_input = self.model.prepare_vae_latent(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                image_sizes=[image_shape],
                new_token_ids=self.new_token_ids,
            )
        expected_tokens = (
            out_shape[0] * out_shape[1] // (self.model.latent_downsample ** 2)
        )
        actual_tokens = generation_input['packed_init_noises'].shape[0]
        if actual_tokens != expected_tokens:
            raise RuntimeError(f"AR Flow token count mismatch: {actual_tokens} != {expected_tokens}")
        if self._timing:
            print(
                f"[ar-shape] flow_hw={image_shape} flow_tokens={actual_tokens}",
                flush=True,
            )

        # text cfg
        cfg_text_past_key_values = None
        generation_input_cfg_text = None
        if cfg_text_scale > 1.0:
            cfg_text_past_key_values = cfg_text_precontext['past_key_values']
            generation_input_cfg_text = self.model.prepare_vae_latent_cfg(
                curr_kvlens=cfg_text_precontext['kv_lens'],
                curr_rope=cfg_text_precontext['ropes'],
                image_sizes=[image_shape],
            )

        # img cfg
        cfg_img_past_key_values = None
        generation_input_cfg_img = None
        if cfg_img_scale > 1.0:
            cfg_img_past_key_values = cfg_img_precontext['past_key_values']
            generation_input_cfg_img = self.model.prepare_vae_latent_cfg(
                curr_kvlens=cfg_img_precontext['kv_lens'],
                curr_rope=cfg_img_precontext['ropes'],
                image_sizes=[image_shape],
            )

        cfg_text_inputs = generation_input_cfg_text or {}
        cfg_img_inputs = generation_input_cfg_img or {}
        unpacked_latent = self.model.generate_image(
            past_key_values=past_key_values,
            cfg_text_past_key_values=cfg_text_past_key_values,
            cfg_img_past_key_values=cfg_img_past_key_values,
            num_timesteps=num_timesteps,
            cfg_text_scale=cfg_text_scale,
            cfg_img_scale=cfg_img_scale,
            cfg_interval=cfg_interval,
            cfg_renorm_min=cfg_renorm_min,
            cfg_renorm_type=cfg_renorm_type,
            timestep_shift=timestep_shift,
            **generation_input,
            cfg_text_packed_position_ids=cfg_text_inputs.get('cfg_packed_position_ids'),
            cfg_text_packed_query_indexes=cfg_text_inputs.get('cfg_packed_query_indexes'),
            cfg_text_key_values_lens=cfg_text_inputs.get('cfg_key_values_lens'),
            cfg_text_packed_key_value_indexes=cfg_text_inputs.get('cfg_packed_key_value_indexes'),
            cfg_img_packed_position_ids=cfg_img_inputs.get('cfg_packed_position_ids'),
            cfg_img_packed_query_indexes=cfg_img_inputs.get('cfg_packed_query_indexes'),
            cfg_img_key_values_lens=cfg_img_inputs.get('cfg_key_values_lens'),
            cfg_img_packed_key_value_indexes=cfg_img_inputs.get('cfg_packed_key_value_indexes'),
            inpaint_known_latent=inpaint_known_latent,
            inpaint_mask=inpaint_mask,
            record_z0_steps=record_z0_steps,
            z0_trajectory=z0_trajectory,
        )

        image = self.decode_image(unpacked_latent[0], out_shape)
        if self._timing:
            print(f"[ar-shape] output={image.size}", flush=True)
        self._timing_report(f"gen_image steps={num_timesteps}", _t0)
        return image

    def decode_image(self, latent, image_shape):
        H, W = image_shape
        h, w = H // self.model.latent_downsample, W // self.model.latent_downsample

        latent = latent.reshape(1, h, w, self.model.latent_patch_size, self.model.latent_patch_size, self.model.latent_channel)
        latent = torch.einsum("nhwpqc->nchpwq", latent)
        latent = latent.reshape(1, self.model.latent_channel, h * self.model.latent_patch_size, w * self.model.latent_patch_size)

        residency_manager = getattr(self.model, "_expert_residency", None)
        if residency_manager is not None:
            residency_manager.set_mode("off")

        vae_dtype = next(self.vae_model.parameters()).dtype
        vae_device = next(self.vae_model.parameters()).device
        latent = latent.to(device=vae_device, dtype=vae_dtype)
        image = self.vae_model.decode(latent)

        image = (image * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255
        image = Image.fromarray((image).to(torch.uint8).cpu().numpy())

        return image

    @torch.no_grad()
    def gen_text(self, gen_context, max_length: int = 500, do_sample: bool = True, temperature: float = 1.0):
        _t0 = self._timing_start()
        gen_context = deepcopy(gen_context)
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']

        generation_input = self.model.prepare_start_tokens(kv_lens, ropes, self.new_token_ids)
        unpacked_latent = self.model.generate_text(
            past_key_values=past_key_values,
            max_length=max_length,
            do_sample=do_sample,
            temperature=temperature,
            end_token_id=self.new_token_ids['eos_token_id'],
            **generation_input,
        )
        output = self.tokenizer.decode(unpacked_latent[:,0])
        output = output.split('<|im_end|>')[0].split('<|im_start|>')[1]
        self._timing_report(f"gen_text tokens~{unpacked_latent.shape[0]}", _t0)
        return output

    _BOX_PATTERN = re.compile(r'<\|box_start\|>(\d+),(\d+),(\d+),(\d+),(.?)<\|box_end\|>')

    def _remote_draft_text(self, original_img, draft_img):
        """Draft OCR/localization text from the 3090 VLM; None means fall back."""
        try:
            from modeling import external_vlm as remote

            prompt = (
                "你将看到两张图：图1是破损古籍原图（竖排繁体），图2是破损定位图，"
                "蓝色区域为初步定位的破损位置。"
                "请按从右到左、从上到下的竖排阅读顺序逐字转写图1全部文字：完好字符直接输出，"
                "破损字符根据上下文语境推测其字符，并输出为 "
                "<|box_start|>x1,y1,x2,y2,字符<|box_end|>，"
                "x1,y1 为左上角、x2,y2 为右下角，坐标按 1-1000 范围归一化（x 按图宽、y 按图高）。"
                "只输出转写结果，不要解释。"
            )
            started = time.time()
            result = remote.chat(prompt, images=[original_img, draft_img], max_tokens=4096)
            text = result["text"]
            boxes = self._BOX_PATTERN.findall(text)
            coords = [int(v) for box in boxes for v in box[:4]]
            print(
                f"[remote-vlm] draft: {time.time() - started:.1f}s boxes={len(boxes)} "
                f"usage={result['usage']}",
                flush=True,
            )
            if len(boxes) < 5 or (coords and max(coords) > 1000):
                print("[remote-vlm] draft output failed sanity check, falling back to local decode", flush=True)
                return None
            return text
        except Exception as exc:  # noqa: BLE001 - remote is best-effort
            print(f"[remote-vlm] draft failed ({exc!r}), falling back to local decode", flush=True)
            return None

    def _remote_hsr_text(self, annotated_img, prompt, visual_boxes=True):
        """HSR reflection text from the 3090 VLM; None means fall back."""
        try:
            from modeling import external_vlm as remote

            response_format = (
                "\n\n请严格按以下格式输出，不要输出其它解释："
                "若无需修改，只输出：经过检查，我没有发现需要修改的地方。"
                "否则按下列小节列出修改项：\n"
                "以下的破损字符预测错误\n（框格式 <|box_start|>x1,y1,x2,y2,字符<|box_end|>）\n\n"
                "以下的破损位置需要新增框\n（框格式 <|box_start|>x1,y1,x2,y2,字符<|box_end|>）\n\n"
                "以下的框需要删除\n（列出要删除的原框）\n\n"
                "以下框的位置有偏移\n（框格式 <|box_start|>x1,y1,x2,y2,字符<|box_end|>）"
            )
            if visual_boxes:
                response_format = (
                    "\n\n图像中的蓝色框为当前字符框，请对照这些可视框与下列坐标检查。"
                    + response_format
                )
            else:
                response_format = (
                    "\n\n当前图像是无叠加修复结果，没有蓝色框或标准字提示。"
                    "只能依据下列文字坐标及字符检查框；不要从图像上寻找蓝色标记。"
                    + response_format
                )
            instruction = prompt + response_format
            started = time.time()
            result = remote.chat(instruction, image=annotated_img, max_tokens=1024)
            text = result["text"]
            markers = (
                "经过检查，我没有发现需要修改的地方",
                "以下的破损字符预测错误",
                "以下的破损位置需要新增框",
                "以下的框需要删除",
                "以下框的位置有偏移",
                "矫正后的结果如下",
            )
            print(
                f"[remote-vlm] hsr: {time.time() - started:.1f}s usage={result['usage']}",
                flush=True,
            )
            if not any(marker in text for marker in markers):
                print("[remote-vlm] hsr output has no expected marker, falling back to local decode", flush=True)
                return None
            if result.get("finish_reason") not in (None, "stop"):
                print("[remote-vlm] hsr output truncated, falling back to local decode", flush=True)
                return None
            total_boxes = len(self._BOX_PATTERN.findall(prompt))
            delete_section = text.split("以下的框需要删除", 1)[-1] if "以下的框需要删除" in text else ""
            delete_section = delete_section.split("以下框的位置有偏移", 1)[0]
            deletions = len(self._BOX_PATTERN.findall(delete_section))
            if total_boxes and deletions > 0.4 * total_boxes:
                print(
                    f"[remote-vlm] hsr proposes deleting {deletions}/{total_boxes} boxes, falling back",
                    flush=True,
                )
                return None
            return text
        except Exception as exc:  # noqa: BLE001 - remote is best-effort
            print(f"[remote-vlm] hsr failed ({exc!r}), falling back to local decode", flush=True)
            return None


class UniHIRInferencer(InterleaveInferencer):


    def merge_ocr_texts(self, original_text, correction_text):
        """
        整合两段OCR文本，根据修正文本更新原始文本

        Args:
            original_text: 原始文本（第一段）
            correction_text: 修正文本（第二段）

        Returns:
            整合后的新文本
        """
        metadata_match = re.search(r'这张古籍图像出自《([^》]+)》，刻经年代为([^。]+)。', correction_text)
        if metadata_match:
            metadata = f"这张古籍图像出自《{metadata_match.group(1)}》，刻经年代为{metadata_match.group(2)}。"
        else:
            metadata = ""

        if '我没有发现需要修改的地方' in correction_text:
            return metadata + original_text if metadata else original_text

        box_pattern = r'<\|box_start\|>(\d+),(\d+),(\d+),(\d+),([^<]+)<\|box_end\|>'
        def _valid_box(x1, y1, x2, y2, ch):
            c = ch.strip()
            return 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000 and len(c) == 1

        original_boxes = {}
        original_boxes_order = []

        for match in re.finditer(box_pattern, original_text):
            x1, y1, x2, y2, char = match.groups()
            ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
            if not _valid_box(ix1, iy1, ix2, iy2, char):
                continue
            coord_key = (ix1, iy1, ix2, iy2)
            original_boxes[coord_key] = char.strip()
            original_boxes_order.append(coord_key)

        def coord_distance(coord1, coord2):
            x1_1, y1_1, x2_1, y2_1 = coord1
            x1_2, y1_2, x2_2, y2_2 = coord2
            center1_x = (x1_1 + x2_1) / 2
            center1_y = (y1_1 + y2_1) / 2
            center2_x = (x1_2 + x2_2) / 2
            center2_y = (y1_2 + y2_2) / 2
            return ((center1_x - center2_x) ** 2 + (center1_y - center2_y) ** 2) ** 0.5

        def sort_boxes(boxes_dict):
            if not boxes_dict:
                return []

            box_centers = {}
            total_width = 0
            for coord in boxes_dict.keys():
                x1, y1, x2, y2 = coord
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                box_centers[coord] = (center_x, center_y)
                total_width += (x2 - x1)

            avg_box_width = total_width / len(boxes_dict) if boxes_dict else 30
            coords_list = list(boxes_dict.keys())
            columns = [[coord] for coord in coords_list]
            column_threshold = avg_box_width * 0.5

            merged = True
            while merged:
                merged = False
                new_columns = []
                used = set()

                for i, col1 in enumerate(columns):
                    if i in used:
                        continue

                    avg_x1 = sum(box_centers[c][0] for c in col1) / len(col1)
                    merged_col = list(col1)
                    for j, col2 in enumerate(columns[i+1:], start=i+1):
                        if j in used:
                            continue

                        avg_x2 = sum(box_centers[c][0] for c in col2) / len(col2)
                        if abs(avg_x1 - avg_x2) < column_threshold:
                            merged_col.extend(col2)
                            used.add(j)
                            merged = True

                    new_columns.append(merged_col)
                    used.add(i)

                columns = new_columns

            for column in columns:
                column.sort(key=lambda c: box_centers[c][1])
            columns.sort(key=lambda col: -sum(box_centers[c][0] for c in col) / len(col))

            sorted_coords = []
            for column in columns:
                sorted_coords.extend(column)

            return sorted_coords

        corrections = {}
        if '我没有发现破损字符预测错误' not in correction_text and '以下的破损字符预测错误' in correction_text:
            correction_section = re.search(r'以下的破损字符预测错误.*?\n(.*?)(?:\n\n+|$)', correction_text, re.DOTALL)
            if correction_section:
                for match in re.finditer(box_pattern, correction_section.group(1)):
                    x1, y1, x2, y2, new_char = match.groups()
                    ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
                    if _valid_box(ix1, iy1, ix2, iy2, new_char):
                        corrections[(ix1, iy1, ix2, iy2)] = new_char.strip()


        new_boxes = {}
        if '我没有发现破损位置需要新增框' not in correction_text and '以下的破损位置需要新增框' in correction_text:
            new_section = re.search(r'以下的破损位置需要新增框.*?\n(.*?)(?:\n\n+|$)', correction_text, re.DOTALL)
            if new_section:
                for match in re.finditer(box_pattern, new_section.group(1)):
                    x1, y1, x2, y2, char = match.groups()
                    ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
                    if _valid_box(ix1, iy1, ix2, iy2, char):
                        new_boxes[(ix1, iy1, ix2, iy2)] = char.strip()

        delete_coords = set()
        if '我没有发现需要删除的框' not in correction_text and '以下的框需要删除' in correction_text:
            delete_section = re.search(
                r'以下的框需要删除[。\s]*\n(.*?)(?=\n\n+|\n[0-9１-９]）|$)',
                correction_text,
                re.DOTALL
            )

            if delete_section:
                delete_text = delete_section.group(1).strip()

                for match in re.finditer(box_pattern, delete_text):
                    x1, y1, x2, y2, _ = match.groups()
                    coord_key = (int(x1), int(y1), int(x2), int(y2))
                    delete_coords.add(coord_key)

        position_corrections = {}
        if '以下框的位置有偏移' in correction_text or '矫正后的结果如下' in correction_text:
            position_section = re.search(
                r'(?:以下框的位置有偏移|矫正后的结果如下)[：:：]*\s*\n(.*?)(?:\n\n+|$)',
                correction_text,
                re.DOTALL
            )
            if position_section:
                position_text = position_section.group(1).strip()

                for match in re.finditer(box_pattern, position_text):
                    new_x1, new_y1, new_x2, new_y2, char = match.groups()
                    nx1, ny1, nx2, ny2 = int(new_x1), int(new_y1), int(new_x2), int(new_y2)
                    if not _valid_box(nx1, ny1, nx2, ny2, char):
                        continue
                    new_coord = (nx1, ny1, nx2, ny2)
                    char = char.strip()

                    best_match = None
                    min_distance = float('inf')

                    for old_coord, old_char in original_boxes.items():
                        if old_char == char and old_coord != new_coord:
                            distance = coord_distance(old_coord, new_coord)
                            if distance < min_distance:
                                min_distance = distance
                                best_match = old_coord

                    if best_match and min_distance < 100:
                        position_corrections[best_match] = new_coord

        corrected_boxes = {}

        for old_coord in original_boxes_order:
            char = original_boxes[old_coord]

            if old_coord in position_corrections:
                new_coord = position_corrections[old_coord]
                corrected_boxes[new_coord] = char
            else:
                corrected_boxes[old_coord] = char

        for coord, new_char in corrections.items():
            if coord in corrected_boxes:
                corrected_boxes[coord] = new_char

        corrected_boxes.update(new_boxes)
        for old_coord in delete_coords:
            if old_coord in position_corrections:
                new_coord = position_corrections[old_coord]
                corrected_boxes.pop(new_coord, None)
            else:
                corrected_boxes.pop(old_coord, None)

        sorted_coords = sort_boxes(corrected_boxes)
        final_text = metadata
        for coord in sorted_coords:
            x1, y1, x2, y2 = coord
            char = corrected_boxes[coord]
            final_text += f"<|box_start|>{x1},{y1},{x2},{y2},{char}<|box_end|>"

        return final_text

    @torch.no_grad()
    def interleave_inference(
        self,
        input_lists: List[Union[str, Image.Image]],
        think=False,
        understanding_output=False,
        und_only = False,
        gen_only = False,
        gen_first = False,
        max_think_token_n=1000,
        do_sample=False,
        text_temperature=0.3,
        cfg_text_scale=3.0,
        cfg_img_scale=1.5,
        cfg_interval=[0.4, 1.0],
        timestep_shift=3.0,
        num_timesteps=50,
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        image_shapes=(1024, 1024),
        reflection_count=1,
        debug_hsr_images=False,
        stop_before_ar=False,
        early_stop_unchanged=0,
    ) -> List[Union[str, Image.Image]]:

        output_list = []
        gen_context = self.init_gen_context()
        cfg_text_context = deepcopy(gen_context) if cfg_text_scale > 1.0 else None
        cfg_img_context = deepcopy(gen_context) if cfg_img_scale > 1.0 else None

        output_dict = {}

        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            if think:
                if understanding_output:
                    system_prompt = VLM_THINK_SYSTEM_PROMPT
                else:
                    system_prompt = GEN_THINK_SYSTEM_PROMPT
                gen_context = self.update_context_text(system_prompt, gen_context)
                if cfg_img_context is not None:
                    cfg_img_context = self.update_context_text(system_prompt, cfg_img_context)

            for input_term in input_lists:
                if isinstance(input_term, str):
                    if cfg_text_scale > 1.0:
                        cfg_text_context = deepcopy(gen_context)
                    gen_context = self.update_context_text(input_term, gen_context)
                    if cfg_img_context is not None:
                        cfg_img_context = self.update_context_text(input_term, cfg_img_context)

                elif isinstance(input_term, Image.Image):
                    original_img = pil_img2rgb(input_term)
                    input_term = self.vae_transform.resize_transform(pil_img2rgb(input_term))
                    input_img = input_term
                    gen_context = self.update_context_image(input_term, gen_context, vae=not understanding_output)

                    image_shapes = input_term.size[::-1]
                    if cfg_text_scale > 1.0:
                        cfg_text_context = deepcopy(gen_context)

                else:
                    raise ValueError(f"Unsupported input type: {type(input_term)}")

            img = self.gen_image(
                image_shapes,
                gen_context,
                cfg_text_precontext=cfg_text_context,
                cfg_img_precontext=cfg_img_context,
                cfg_text_scale=cfg_text_scale,
                cfg_img_scale=cfg_img_scale,
                cfg_interval=cfg_interval,
                timestep_shift=timestep_shift,
                num_timesteps=num_timesteps,
                cfg_renorm_min=cfg_renorm_min,
                cfg_renorm_type=cfg_renorm_type,
            )
            output_list.append(img)
            output_dict['draft'] = img

            input_term = self.vae_transform.resize_transform(pil_img2rgb(img))
            gen_context = self.update_context_image(input_term, gen_context, vae=False)

            gen_text = self._remote_draft_text(original_img, img) if self._remote_draft else None
            if gen_text is None:
                gen_text = self.gen_text(gen_context, do_sample=do_sample, temperature=text_temperature, max_length=max_think_token_n)
            # output_list.append(gen_text)

        gen_context = self.init_gen_context()
        cfg_text_context = deepcopy(gen_context) if cfg_text_scale > 1.0 else None
        cfg_img_context = deepcopy(gen_context) if cfg_img_scale > 1.0 else None

        print('中间步：' + gen_text.split("\n")[-1])
        output_dict['text_step1'] = gen_text
        output_dict['text_merge'] = gen_text
        print('\n')

        output_dict['tmp_img'] = []
        output_dict['tmp_img_gen'] = []
        output_dict['text_step2'] = ''

        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):

            input_term = self.vae_transform.resize_transform(pil_img2rgb(img))
            annotations = self.fusion_render.parse_ref_annotations(gen_text)
            annotated_img = self.fusion_render.create_comparison_image(original_img, annotations)
            output_dict['tmp_img'].append(annotated_img)

            input_term = self.vae_transform.resize_transform(annotated_img)

            unchanged_streak = 0
            for i in range(reflection_count):

                start_time = time.time()
                gen_context = self.update_context_image(input_term, gen_context, vae=True)

                pattern = r'<\|box_start\|>(\d+),(\d+),(\d+),(\d+),(.)<\|box_end\|>'
                matches = re.findall(pattern, gen_text)

                reflec_text = ''
                for match in matches:
                    x1, y1, x2, y2, char = match
                    reflec_text += f'<|box_start|>{x1},{y1},{x2},{y2},{char}<|box_end|>'

                prompt = """请对当前页的破损检测结果进行精修。
已给定信息：
1. 破损检测图：在原图上叠加的当前模型预测破损蓝框。
2. 破损定位坐标和预测的字符：每个候选框的 <|box_start|>x1,y1,x2,y2,预测的破损字符<|box_end|>。

你的任务：
- 再次仔细"看图"，结合当前破损检测图、破损定位坐标和预测的字符，对检测结果进行全面精修。请重点完成以下工作：
1）观察破损检测图以及破损定位坐标，分析是否真正破损，若非破损字符，则需要把检测错误的框删除。
2）观察破损检测图以及破损定位坐标，在图像中存在明显破损但当前并没有其破损定位坐标，新增合适大小的框，并补充预测该处的破损字符。
3）观察破损检测图和利用OCR能力得到上下文内容，然后可以先预测这个片段出自于哪里，然后修正当前预测错误的破损字符。
4）观察破损检测图以及破损定位坐标，检查框的位置是否准确，如果框的位置有偏移，需要矫正框的位置。


破损定位坐标和预测的字符："""

                prompt += reflec_text
                if cfg_text_scale > 1.0:
                    cfg_text_context = deepcopy(gen_context)
                gen_context = self.update_context_text(prompt, gen_context)
                if cfg_img_context is not None:
                    cfg_img_context = self.update_context_text(prompt, cfg_img_context)
                gen_text = self._remote_hsr_text(annotated_img, prompt) if self._remote_vlm else None
                if gen_text is None:
                    gen_text = self.gen_text(gen_context, do_sample=do_sample, temperature=text_temperature, max_length=max_think_token_n)

                if '经过检查，我没有发现需要修改的地方。' in gen_text:
                    output_dict['text_merge'] = reflec_text
                    break

                print(f'第{i+1}次修正\n')
                print(f'{gen_text}\n')
                output_dict['text_step2'] += f'第{i+1}次修正\n'
                output_dict['text_step2'] += gen_text
                output_dict['text_step2'] += '\n\n'

                result = self.merge_ocr_texts(reflec_text, gen_text)
                result = result.replace(' 》', '》')
                output_dict['text_step2'] = output_dict['text_step2']
                output_dict['text_merge'] = result
                output_list.append(result)
                prev_box_sig = sorted(re.findall(pattern, reflec_text))
                curr_box_sig = sorted(re.findall(pattern, result))
                if curr_box_sig == prev_box_sig:
                    unchanged_streak += 1
                else:
                    unchanged_streak = 0


                if debug_hsr_images:
                    gen_context = self.update_context_text(gen_text, gen_context)
                    img_tmp_gen = self.gen_image(
                        image_shapes,
                        gen_context,
                        cfg_text_precontext=cfg_text_context,
                        cfg_img_precontext=cfg_img_context,
                        cfg_text_scale=cfg_text_scale,
                        cfg_img_scale=cfg_img_scale,
                        cfg_interval=cfg_interval,
                        timestep_shift=timestep_shift,
                        num_timesteps=num_timesteps,
                        cfg_renorm_min=cfg_renorm_min,
                        cfg_renorm_type=cfg_renorm_type,
                    )
                    output_dict['tmp_img_gen'].append(img_tmp_gen)

                print(f'第{i+1}次修正用时：{time.time()-start_time}\n')

                if early_stop_unchanged > 0 and unchanged_streak >= early_stop_unchanged:
                    print(f'[hsr] early stop at round {i+1}: unchanged_streak={unchanged_streak}', flush=True)
                    break

                gen_text = result
                annotations = self.fusion_render.parse_ref_annotations(result)
                annotated_img = self.fusion_render.create_comparison_image(original_img, annotations)

                output_dict['tmp_img'].append(annotated_img)

                input_term = self.vae_transform.resize_transform(annotated_img)

                gen_context = self.init_gen_context()
                cfg_text_context = deepcopy(gen_context) if cfg_text_scale > 1.0 else None
                cfg_img_context = deepcopy(gen_context) if cfg_img_scale > 1.0 else None


            if stop_before_ar:
                output_dict['final_image'] = None
                return output_dict

            annotations = self.anno_render.parse_stepref_annotations(output_dict['text_merge'], original_img.size)
            character_img = self.anno_render.create_comparison_image(original_img, annotations)
            img = self.run_ar_conditioned_image(
                character_img,
                num_timesteps=num_timesteps,
                cfg_text_scale=cfg_text_scale,
                cfg_img_scale=cfg_img_scale,
                cfg_interval=cfg_interval,
                timestep_shift=timestep_shift,
                cfg_renorm_min=cfg_renorm_min,
                cfg_renorm_type=cfg_renorm_type,
            )

        output_dict['final_image'] = img

        return output_dict

    @torch.no_grad()
    def analysis_only(
        self,
        image: Image.Image,
        *,
        prompt: str = '请对图中破损位置进行定位，并输出破损定位图。',
        reflection_count: int = 6,
        max_think_token_n: int = 10000,
        do_sample: bool = False,
        text_temperature: float = 0.3,
        num_timesteps: int = 50,
    ) -> Dict[str, Any]:
        """Run DGL + HSR only and return text_merge before AR image generation."""
        return self(
            image=image,
            text=prompt,
            reflection_count=reflection_count,
            max_think_token_n=max_think_token_n,
            do_sample=do_sample,
            text_temperature=text_temperature,
            cfg_text_scale=1.0,
            cfg_img_scale=1.0,
            cfg_interval=[0.0, 1.0],
            timestep_shift=3.0,
            num_timesteps=num_timesteps,
            stop_before_ar=True,
        )

    @torch.no_grad()
    def caption_only(
        self,
        image: Image.Image,
        prompt: str,
        *,
        max_length: int = 2048,
        do_sample: bool = False,
        temperature: float = 0.3,
    ) -> str:
        """Encode image and decode damage-analysis text using only the understanding expert."""
        gen_context = self.init_gen_context()
        img_rgb = self.vae_transform.resize_transform(pil_img2rgb(image))
        with torch.autocast(device_type="cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
            gen_context = self.update_context_image(img_rgb, gen_context, vae=False, vit=True)
            gen_context = self.update_context_text(prompt, gen_context)
            return self.gen_text(
                gen_context,
                max_length=max_length,
                do_sample=do_sample,
                temperature=temperature,
            )

    @torch.no_grad()
    def interleave_local_hsr(
        self,
        image,
        *,
        reflection_count=6,
        num_timesteps=50,
        max_think_token_n=1000,
        do_sample=False,
        text_temperature=0.3,
        hsr_local_roi_size=512,
        seed=42,
        output_dir=None,
        stop_when_hsr_converged=False,
    ):
        from local_ar import run_cached_ar

        source = pil_img2rgb(image)
        working = source.copy()
        device_count = torch.cuda.device_count()
        torch.manual_seed(seed)
        for device in range(device_count):
            torch.cuda.manual_seed(seed + device)

        with torch.autocast(device_type="cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
            draft_context = self.init_gen_context()
            draft_image = self.vae_transform.resize_transform(source)
            draft_context = self.update_context_image(draft_image, draft_context, vae=True, vit=True)
            draft = self.gen_image(
                draft_image.size[::-1], draft_context,
                cfg_text_scale=1.0, cfg_img_scale=1.0,
                cfg_interval=(0.0, 1.0), timestep_shift=3.0,
                num_timesteps=num_timesteps,
            )
            draft_context = self.update_context_image(
                self.vae_transform.resize_transform(pil_img2rgb(draft)),
                draft_context, vae=False, vit=True,
            )
            text_merge = (
                self._remote_draft_text(source, draft)
                if self._remote_draft else
                self.gen_text(draft_context, do_sample=do_sample,
                              temperature=text_temperature, max_length=max_think_token_n)
            )

        history = []
        correction_log = []
        output_root = Path(output_dir) if output_dir else None
        if output_root:
            output_root.mkdir(parents=True, exist_ok=True)
        converged = False

        for round_index in range(reflection_count):
            started = time.perf_counter()
            box_strings = self._BOX_PATTERN.findall(text_merge)
            box_text = "".join(f"<|box_start|>{','.join(box)}<|box_end|>" for box in box_strings)
            hsr_image = working.copy()
            hsr_context = self.init_gen_context()
            hsr_input = self.vae_transform.resize_transform(hsr_image)
            with torch.autocast(device_type="cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                hsr_context = self.update_context_image(hsr_input, hsr_context, vae=True, vit=True)
                prompt = (
                    "请对当前拓片修复结果的损坏字符框进行第 "
                    f"{round_index + 1} 轮精修。输入图像已经过局部修复，不包含蓝色框或标准字提示叠图。"
                    "请根据后附的框坐标逐个检查这些区域，"
                    "删除误检框、修正错误字符、补充漏检框并校准坐标。"
                    "仅输出发生的修正，若无需修改则明确说明。当前框："
                    + box_text
                )
                hsr_context = self.update_context_text(prompt, hsr_context)
                response = self._remote_hsr_text(hsr_image, prompt, visual_boxes=False) if self._remote_vlm else None
                if response is None:
                    response = self.gen_text(
                        hsr_context, do_sample=do_sample,
                        temperature=text_temperature, max_length=max_think_token_n,
                    )

            if "经过检查，我没有发现需要修改的地方。" in response or "我没有发现需要修改的地方" in response:
                converged = True
                merged_text = text_merge
            else:
                merged_text = self.merge_ocr_texts(box_text, response).replace(" 》", "》")

            round_dir = output_root / f"round_{round_index + 1:02d}" if output_root else None
            debug_dir = round_dir / "roi_debug" if round_dir else None
            local_internal, plan = run_cached_ar(
                self,
                working,
                merged_text,
                output_dir=str(debug_dir) if debug_dir else None,
                mode="local",
                roi_size=hsr_local_roi_size,
                num_timesteps=num_timesteps,
                seed=seed + round_index,
                mask_hint=False,
            )
            working = local_internal.convert("RGB")
            text_merge = merged_text
            if round_dir:
                invert_image(working).save(round_dir / "local_result.png")
                (round_dir / "text_merge.txt").write_text(text_merge, encoding="utf-8")
            record = {
                "round": round_index + 1,
                "response": response,
                "boxes": len(plan.boxes),
                "rois": len(plan.tasks),
                "flow_tokens": plan.estimated_tokens,
                "seconds": round(time.perf_counter() - started, 2),
                "converged": converged,
            }
            history.append(record)
            correction_log.append(f"第{round_index + 1}次 HSR 精修\n{response}")
            print(
                f"[hsr-local-no-prompt] round={round_index + 1}/{reflection_count} "
                f"boxes={record['boxes']} rois={record['rois']} "
                f"tokens={record['flow_tokens']} seconds={record['seconds']}",
                flush=True,
            )
            if converged and stop_when_hsr_converged:
                break

        if output_root:
            (output_root / "rounds.json").write_text(
                json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            invert_image(working).save(output_root / "final_local.png")

        return {
            "final_image": working,
            "text_step1": text_merge,
            "text_step2": "\n\n".join(correction_log),
            "text_merge": text_merge,
            "hsr_local_history": history,
        }

    @torch.no_grad()
    def generate_dgl_draft(
        self,
        image: Image.Image,
        *,
        prompt: str = "请对图中破损位置进行定位，并输出破损定位图。",
        num_timesteps: int = 50,
        cfg_text_scale: float = 1.0,
        cfg_img_scale: float = 1.0,
        cfg_interval: tuple[float, float] = (0.0, 1.0),
        timestep_shift: float = 3.0,
        cfg_renorm_min: float = 0.0,
        cfg_renorm_type: str = "global",
        seed: Optional[int] = None,
    ) -> Image.Image:
        """Run only Stage-1 DGL Flow to produce the blue-mask damage draft image."""
        source_rgb = pil_img2rgb(image)
        resized = self.vae_transform.resize_transform(source_rgb)
        rng_context = (
            torch.random.fork_rng(devices=list(range(torch.cuda.device_count())))
            if seed is not None else nullcontext()
        )
        with rng_context:
            if seed is not None:
                torch.manual_seed(seed)
            with torch.autocast(device_type="cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                gen_context = self.init_gen_context()
                cfg_text_context = deepcopy(gen_context) if cfg_text_scale > 1.0 else None
                cfg_img_context = deepcopy(gen_context) if cfg_img_scale > 1.0 else None
                gen_context = self.update_context_image(resized, gen_context, vae=True, vit=True)
                image_shapes = resized.size[::-1]
                if cfg_text_scale > 1.0:
                    cfg_text_context = deepcopy(gen_context)
                if prompt:
                    gen_context = self.update_context_text(prompt, gen_context)
                    if cfg_img_context is not None:
                        cfg_img_context = self.update_context_text(prompt, cfg_img_context)
                return self.gen_image(
                    image_shapes,
                    gen_context,
                    cfg_text_precontext=cfg_text_context,
                    cfg_img_precontext=cfg_img_context,
                    cfg_text_scale=cfg_text_scale,
                    cfg_img_scale=cfg_img_scale,
                    cfg_interval=cfg_interval,
                    timestep_shift=timestep_shift,
                    num_timesteps=num_timesteps,
                    cfg_renorm_min=cfg_renorm_min,
                    cfg_renorm_type=cfg_renorm_type,
                )

    def __call__(
        self,
        image: Optional[Image.Image] = None,
        text: Optional[str] = None,
        **kargs
    ) -> Dict[str, Any]:
        output_dict = {'image': None, 'text': None}

        if image is None and text is None:
            print('Please provide at least one input: either an image or text.')
            return output_dict

        input_list = []
        if image is not None:
            input_list.append(image)
        if text is not None:
            input_list.append(text)

        output_dict = self.interleave_inference(input_list, **kargs)

        return output_dict

def load_model(model_path, max_mem_per_gpu="20GiB", max_mem_cpu="200GiB", vae_device=None, residency="legacy", quant_group_size=64):

    print(f"Train path: {model_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("UniHIR inference requires at least one CUDA GPU")

    # LLM config preparing
    llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"
    # Hugging Face's generic SDPA capability check does not know this custom
    # packed attention class. Its own attention backend is implemented in
    # modeling/attention_backend.py, so bypass the generic check with eager.
    llm_config._attn_implementation = "eager"

    # ViT config preparing
    vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_path, "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

    # VAE loading
    vae_model, vae_config = load_ae(local_path=os.path.join(model_path, "ae.safetensors"))
    print('VAE model loaded')

    # Bagel config preparing
    config = BagelConfig(
        visual_gen=True,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=70,
        connector_act='gelu_pytorch_tanh',
        latent_patch_size=2,
        max_latent_size=128,
    )
    print('BagelConfig initialized')

    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        print('Language model initialized')
        vit_model = SiglipVisionModel(vit_config)
        print('ViT model initialized')
        model = Bagel(language_model, vit_model, config)
        print('Bagel model initialized')
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)
    print('Model structure prepared')

    # Tokenizer Preparing
    tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    # Image Transform Preparing
    vae_transform = ImageTransform(1024, 512, 16, True)
    vae_transform_gen = ImageTransform(2048, 512, 16, True)
    vit_transform = ImageTransform(980, 224, 14)

    print(f'Max memory per GPU: {max_mem_per_gpu}')

    device_ids = list(range(torch.cuda.device_count()))
    if residency not in ("legacy", "expert"):
        raise ValueError(f"residency must be 'legacy' or 'expert', got {residency!r}")
    if residency == "expert":
        expert_device = torch.cuda.current_device()
        print(f'Expert residency: single-GPU mode on cuda:{expert_device}, quant_group_size={quant_group_size}')
        load_checkpoint_in_model(
            model,
            checkpoint=os.path.join(model_path, "model.safetensors"),
            device_map={"": "cpu"},
            dtype=torch.bfloat16,
        )
        residency_manager = ExpertResidencyManager(
            model, device=f"cuda:{expert_device}", group_size=quant_group_size
        )
        model._expert_residency = residency_manager
        residency_manager.set_mode("und")
        print(f'Expert residency report: {residency_manager.residency_report()}')
        if vae_device is None:
            vae_device = f"cuda:{expert_device}"
        vae_model = vae_model.to(vae_device).to(torch.bfloat16)
        model = model.eval()
        print('Model loaded (expert residency) and set to evaluation mode')
        return model, tokenizer, vae_model, vae_transform, vae_transform_gen, vit_transform, new_token_ids

    max_memory = {i: max_mem_per_gpu for i in device_ids}
    max_memory["cpu"] = max_mem_cpu
    # dtype must be BF16 here: the meta model is FP32, and Accelerate sizes
    # modules from the planning dtype. Without it the planner overestimates
    # each layer ~2x and only a fraction of layers fit the GPU budget.
    device_map = infer_auto_device_map(
        model,
        max_memory=max_memory,
        dtype=torch.bfloat16,
        no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
    )
    print(f'Device map: {device_map}')

    same_device_modules = [
        'language_model.model.embed_tokens',
        'time_embedder',
        'latent_pos_embed',
        'vae2llm',
        'llm2vae',
        'connector',
        'vit_pos_embed'
    ]

    if len(device_ids) == 1:
        first_device = device_map.get(same_device_modules[0], "cuda:0")
        for k in same_device_modules:
            if k in device_map:
                device_map[k] = first_device
            else:
                device_map[k] = "cuda:0"
    else:
        first_device = device_map.get(same_device_modules[0])
        for k in same_device_modules:
            if k in device_map:
                device_map[k] = first_device

    print(f"Effective device map: {device_map}")

    model = load_checkpoint_and_dispatch(
        model,
        checkpoint=os.path.join(model_path, "model.safetensors"),
        device_map=device_map,
        dtype=torch.bfloat16,
        force_hooks=True,
    )

    if vae_device is None:
        vae_device = f"cuda:{device_ids[-1]}"
    vae_model = vae_model.to(vae_device).to(torch.bfloat16)
    model = model.eval()
    print('Model loaded and set to evaluation mode')

    return model, tokenizer, vae_model, vae_transform, vae_transform_gen, vit_transform, new_token_ids

def invert_image(image):
    is_pil = isinstance(image, Image.Image)
    if is_pil:
        image_array = np.array(image)
        inverted = 255 - image_array
        return Image.fromarray(inverted)
    else:
        return 255 - image

def save_results(output_dict, save_path, original_size, img_path, lossless=False):
    output_image = output_dict['final_image'].resize(original_size, Image.LANCZOS)
    text_all = '\n\n\n'.join([
        output_dict['text_step1'],
        output_dict['text_step2'],
        output_dict['text_merge']
    ])
    output_image = invert_image(output_image)
    os.makedirs(save_path, exist_ok=True)
    image_name = Path(img_path).name
    if lossless:
        image_name = Path(image_name).with_suffix('.png').name
    output_image.save(f'{save_path}/{image_name}')

    with open(f'{save_path}/{Path(image_name).with_suffix(".txt").name}', 'w', encoding='utf-8') as f:
        f.write(text_all)
