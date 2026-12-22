"""Integrate Qwen-Image-2.1-Turbo LoRA (run4) into the real stele restoration pipeline.

Reads the real detected boxes + VLM ledger (e.g. `v5_dgl_agent_20261218/ledger.json`),
crops each target slot's ~3x3 character neighborhood (matching run4 training FOV),
runs three-phase Turbo inference with the checkpoint schedule,
and composites the restored glyphs back onto the full stele image alongside direct
comparisons against existing UniHIR outputs (`vlm_full.png`, `vlm_local_phase_b.png`).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg21-pkgs")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from benchmarks.stele_joint_eval.repair_boxes import (
    SMART_MIN_BLUE,
    edit_window,
    plan_repair_boxes,
    window_weights,
)
from benchmarks.stele_joint_eval.repair_strength import (
    annotate_strength,
    bind_joint_strength,
    strength_condition,
)


def estimate_damage_meta(gray_arr: np.ndarray, bbox: list[int], damage_type: str, char: str,
                         crop_bbox_512: list[float], size: int) -> dict:
    h, w = gray_arr.shape
    x1, y1, x2, y2 = [round(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    patch = gray_arr[y1:y2, x1:x2]
    # Rough proxy for white-blotch / chalk coverage inside the cell box
    white_frac = float((patch >= 170).mean()) if patch.size else 0.0
    if damage_type == "erased":
        tier = "severe"
        ratio = max(0.45, min(0.60, white_frac * 0.9 + 0.30))
        phys = ["spalling"]
    elif white_frac >= 0.38:
        tier = "severe"
        ratio = min(0.58, white_frac)
        phys = ["spalling"]
    elif white_frac >= 0.16:
        tier = "medium"
        ratio = min(0.35, max(0.18, white_frac * 0.9))
        phys = ["spalling"]
    else:
        tier = "light"
        ratio = min(0.15, max(0.06, white_frac * 0.8 + 0.05))
        phys = ["rubbing_artifact"]
    return {
        "character": char,
        "damage_bin": tier,
        "appearance_types": ["block"],
        "physical_damage_types": phys,
        "severity": {"effective_stroke_loss_ratio": round(ratio, 3)},
        "geometry": {"depth_level": "unknown", "residual_depth_ratio": 0.0},
        "layout": {"target_bbox_xyxy_cond": crop_bbox_512},
        "resolution": size,
    }


def crop_with_pad(gray_arr: np.ndarray, bbox: list[int], scale: float, size: int, *, min_side: int = 0):
    h, w = gray_arr.shape
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    side = round(max(bw, bh) * scale)
    side = max(96, side, min_side)
    if side % 2 == 1:
        side += 1
    half = side // 2
    gx1, gy1 = round(cx) - half, round(cy) - half
    gx2, gy2 = gx1 + side, gy1 + side

    # Replicate-pad if crop crosses page edge so target remains properly framed
    pad_l = max(0, -gx1)
    pad_t = max(0, -gy1)
    pad_r = max(0, gx2 - w)
    pad_b = max(0, gy2 - h)
    sx1, sy1 = max(0, gx1), max(0, gy1)
    sx2, sy2 = min(w, gx2), min(h, gy2)
    sub = gray_arr[sy1:sy2, sx1:sx2]
    if pad_l or pad_t or pad_r or pad_b:
        sub = cv2.copyMakeBorder(sub, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)

    im_pil = Image.fromarray(sub, mode="L").resize((size, size), Image.Resampling.BILINEAR).convert("RGBA")
    sx = float(size) / float(side)
    sy = float(size) / float(side)
    cbox = [(x1 - gx1) * sx, (y1 - gy1) * sy, (x2 - gx1) * sx, (y2 - gy1) * sy]
    return im_pil, (gx1, gy1, gx2, gy2, side), cbox


def make_soft_rect_mask(h: int, w: int, feather: float) -> np.ndarray:
    """Smooth cosine-feathered rectangular mask in [0, 1]."""
    if feather <= 0:
        return np.ones((h, w), dtype=np.float32)
    fx = min(feather, w * 0.45)
    fy = min(feather, h * 0.45)
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    wy = np.ones(h, dtype=np.float32)
    lx = xs < fx
    rx = xs >= w - fx
    wx[lx] = 0.5 - 0.5 * np.cos(np.pi * (xs[lx] + 0.5) / fx)
    wx[rx] = 0.5 - 0.5 * np.cos(np.pi * (w - xs[rx] - 0.5) / fx)
    ty = ys < fy
    by = ys >= h - fy
    wy[ty] = 0.5 - 0.5 * np.cos(np.pi * (ys[ty] + 0.5) / fy)
    wy[by] = 0.5 - 0.5 * np.cos(np.pi * (h - ys[by] - 0.5) / fy)
    return wy[:, None] * wx[None, :]


def composite_outputs(base_gray: np.ndarray, slots: list[dict], crops_info: list[tuple],
                      restored_512: list[Image.Image], box_pad: int = 4, box_feather: float = 6.0):
    h, w = base_gray.shape
    base_f = base_gray.astype(np.float32)

    # (A) Strict box-only feather blend
    box_acc = np.zeros((h, w), dtype=np.float32)
    box_w = np.zeros((h, w), dtype=np.float32)

    # (B) Neighborhood inner-window weighted blend (covers inter-char chalk near target slots)
    nb_acc = np.zeros((h, w), dtype=np.float32)
    nb_w = np.zeros((h, w), dtype=np.float32)
    a_nb = np.zeros((h, w), dtype=np.float32)

    for s, (gx1, gy1, gx2, gy2, side), rim in zip(slots, crops_info, restored_512):
        patch = np.asarray(rim.convert("L").resize((side, side), Image.Resampling.BILINEAR), dtype=np.float32)

        # (A) Target bbox + pad, softly feathered
        bx1, by1, bx2, by2 = [round(v) for v in s["target_bbox"]]
        ix1, iy1 = max(0, max(gx1, bx1 - box_pad)), max(0, max(gy1, by1 - box_pad))
        ix2, iy2 = min(w, min(gx2, bx2 + box_pad)), min(h, min(gy2, by2 + box_pad))
        if ix2 > ix1 and iy2 > iy1:
            sub = patch[iy1 - gy1:iy2 - gy1, ix1 - gx1:ix2 - gx1]
            m = make_soft_rect_mask(iy2 - iy1, ix2 - ix1, feather=box_feather)
            box_acc[iy1:iy2, ix1:ix2] += sub * m
            box_w[iy1:iy2, ix1:ix2] += m

        # Stronger weights near the target keep adjacent crops from ghosting its strokes.
        left, top, right, bottom = s["edit_bbox"]
        region = np.s_[top:bottom, left:right]
        sub = patch[top - gy1:bottom - gy1, left - gx1:right - gx1]
        m = window_weights(s["target_bbox"], s["edit_bbox"])
        weight = m ** 4
        nb_acc[region] += sub * weight
        nb_w[region] += weight
        np.maximum(a_nb[region], m, out=a_nb[region])

    # Blend normalized weights cleanly against base image (peak weight saturates to 1 inside boxes)
    a_box = np.clip(box_w, 0.0, 1.0)
    out_box = np.where(box_w > 1e-5, (box_acc / np.maximum(box_w, 1e-5)) * a_box + base_f * (1.0 - a_box), base_f)

    np.divide(nb_acc, nb_w, out=nb_acc, where=nb_w > 0)
    out_nb = nb_acc * a_nb + base_f * (1.0 - a_nb)

    return (
        np.clip(out_box, 0, 255).round().astype(np.uint8),
        np.clip(out_nb, 0, 255).round().astype(np.uint8),
    )


def maybe_quantize_transformer_int8(transformer: torch.nn.Module, device: torch.device) -> int:
    from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import (
        FrozenInt8Linear,
    )

    n = 0
    for name, child in list(transformer.named_modules()):
        if not isinstance(child, torch.nn.Linear) or child.weight.numel() < 65536:
            continue
        if "transformer_blocks." not in name:
            continue
        parts = name.split(".")
        parent = transformer
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], FrozenInt8Linear(child, compute_dtype=torch.bfloat16))
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="/root/Test/UniHIR/examples/FS_12_159_2.jpg")
    ap.add_argument("--ledger", default="/root/Test/results/v5_dgl_agent_20261218/ledger.json")
    ap.add_argument("--dgl-mask", type=Path, help="Replan from a cached DGL mask before inference")
    ap.add_argument("--gate-mode", choices=("dgl_smart", "as_saved"), default="dgl_smart")
    ap.add_argument("--min-blue", type=float, default=SMART_MIN_BLUE)
    ap.add_argument("--separate-vlm-endpoint", dest="vlm_endpoint", help="Optional separate scoring ablation (/v1)")
    ap.add_argument("--vlm-model")
    ap.add_argument("--vlm-key-file", type=Path)
    ap.add_argument("--lora-path", default="/root/bagel_exp/qwen21_lora/run4_simkai_v3_512_r16/lora_step_00600.safetensors")
    ap.add_argument("--model-dir", default="/root/models/Qwen-Image-2.1-Turbo")
    ap.add_argument("--unihir-local", default="/root/Test/results/v5_dgl_ar_20261218/vlm_local_phase_b.png")
    ap.add_argument("--unihir-full", default="/root/Test/results/v5_dgl_ar_20261218/vlm_full.png")
    ap.add_argument("--out-dir", default="/root/bagel_exp/qwen21_lora/pipeline_fs159_run4")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--fov-scale", type=float, default=3.2)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--steps", type=int, choices=[8], default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-slots", type=int, default=0)
    ap.add_argument("--use-observed", action="store_true", help="Prefer observed_character over recovered_character")
    ap.add_argument("--force-int8", action="store_true")
    ap.add_argument("--vae-bs", type=int, default=4)
    ap.add_argument("--vl-bs", type=int, default=2)
    args = ap.parse_args()
    if bool(args.vlm_endpoint) != bool(args.vlm_model):
        ap.error("--separate-vlm-endpoint and --vlm-model must be supplied together")

    from diffusers import (
        AutoencoderKLQwenImage21,
        FlowMatchEulerDiscreteScheduler,
        QwenImage21Pipeline,
        QwenImage21Transformer2DModel,
    )

    from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_cache_v3 import (
        encode_vae_batch,
        encode_vl_batch,
        quantize_qwen3vl_llm,
    )
    from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import (
        apply_lora_to_bf16_transformer,
        build_stele_prompt,
    )

    t_all = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    size = args.size

    raw_rgb = Image.open(args.image).convert("RGB")
    raw_gray = np.asarray(raw_rgb.convert("L"), dtype=np.uint8)
    H, W = raw_gray.shape

    ledger = json.loads(Path(args.ledger).read_text(encoding="utf-8"))
    if args.dgl_mask:
        with Image.open(args.dgl_mask) as mask:
            plan_repair_boxes(ledger, mask, (W, H), smart=args.gate_mode == "dgl_smart", min_blue=args.min_blue)
    if args.vlm_endpoint:
        from benchmarks.stele_joint_eval.run_real_vlm_agent5 import chat_json

        key = args.vlm_key_file.read_text(encoding="utf-8").strip() if args.vlm_key_file else ""

        def read(prompt, image):
            return chat_json(args.vlm_endpoint, args.vlm_model, prompt, image, max_tokens=550, api_key=key)

        ledger["strength_summary"] = annotate_strength(raw_rgb, ledger["slots"], read, model=args.vlm_model)
        print("VLM strength:", ledger["strength_summary"], flush=True)
    elif not ledger.get("strength_summary") or args.dgl_mask:
        ledger["strength_summary"] = bind_joint_strength(ledger["slots"], model=ledger.get("vlm_model"))
    if args.dgl_mask or args.vlm_endpoint:
        (out_dir / "planned_ledger.json").write_text(json.dumps(ledger, ensure_ascii=False), encoding="utf-8")
    slots = []
    for s in ledger.get("slots", []):
        if s.get("disposition") != "submit":
            continue
        rec = (s.get("recovered_character") or "").strip()
        obs = (s.get("observed_character") or "").strip()
        ch = (obs if (args.use_observed and len(obs) == 1) else rec)
        if len(ch) != 1:
            continue
        bb = s.get("glyph_bbox") or s.get("bbox")
        if not bb or len(bb) != 4:
            continue
        slots.append({
            "cell_id": s["cell_id"],
            "target_bbox": [round(v) for v in bb],
            "edit_bbox": s.get("edit_bbox") or edit_window(bb, (bb[2] - bb[0], bb[3] - bb[1]), (W, H)),
            "damage_type": s.get("damage_type", "partial"),
            "repair_strength": s.get("repair_strength"),
            "box_source": s.get("box_source"),
            "char": ch,
        })
    if args.max_slots > 0:
        slots = slots[:args.max_slots]
    if not slots:
        raise ValueError("No eligible characters in ledger")
    print(f"Loaded {len(slots)} submit slots from {args.ledger} (image={W}x{H})", flush=True)

    crops_pil, crops_info, prompts, metas = [], [], [], []
    for s in slots:
        left, top, right, bottom = s["edit_bbox"]
        x0, y0, x1, y1 = s["target_bbox"]
        if not (0 <= left <= x0 < x1 <= right <= W and 0 <= top <= y0 < y1 <= bottom <= H):
            raise ValueError(f"Invalid target or edit window for {s['cell_id']}")
        cx, cy = round((x0 + x1) / 2), round((y0 + y1) / 2)
        min_side = 2 * max(cx - left, right - cx, cy - top, bottom - cy)
        im, info, cbox = crop_with_pad(raw_gray, s["target_bbox"], scale=args.fov_scale, size=size, min_side=min_side)
        meta = estimate_damage_meta(raw_gray, s["target_bbox"], s["damage_type"], s["char"], cbox, size)
        strength = s["repair_strength"]
        if strength is not None:
            condition = strength_condition(strength["loss_pct"], blue_target=s["box_source"] in ("blue", "split"))
            meta["damage_bin"] = condition["damage_bin"]
            meta["severity"]["effective_stroke_loss_ratio"] = condition["effective_stroke_loss_ratio"]
        crops_pil.append(im)
        crops_info.append(info)
        metas.append(meta)
        prompts.append(build_stele_prompt(meta))

    conditions = [
        {"cell_id": slot["cell_id"], "glyph_bbox": slot["target_bbox"], "edit_bbox": slot["edit_bbox"],
         "source": (slot["repair_strength"] or {}).get("source", "image"), "damage_bin": meta["damage_bin"],
         "loss_ratio": meta["severity"]["effective_stroke_loss_ratio"], "prompt": prompt}
        for slot, meta, prompt in zip(slots, metas, prompts)
    ]
    (out_dir / "conditions.json").write_text(json.dumps(conditions, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- Phase 1: Encode VAE + Qwen3-VL (INT8 LLM) ---
    t1 = time.perf_counter()
    print("Phase 1: Encoding condition crops & prompts...", flush=True)
    pipe_enc = QwenImage21Pipeline.from_pretrained(args.model_dir, transformer=None, dtype=torch.bfloat16)
    pipe_enc.vae.to(device)
    cond_lats = []
    lh = lw = None
    for i in range(0, len(crops_pil), args.vae_bs):
        lats, lh, lw = encode_vae_batch(pipe_enc, crops_pil[i:i + args.vae_bs], device, torch.bfloat16)
        cond_lats.extend(list(lats))
    pipe_enc.vae.to("cpu")
    torch.cuda.empty_cache()

    n_q = quantize_qwen3vl_llm(pipe_enc.text_encoder)
    pipe_enc.text_encoder.to(device)
    print(f"  Quantized {n_q} Qwen3-VL LLM layers; encoding {len(prompts)} prompts...", flush=True)
    vl_outs = []
    for i in range(0, len(prompts), args.vl_bs):
        vl_outs.extend(encode_vl_batch(pipe_enc, prompts[i:i + args.vl_bs], crops_pil[i:i + args.vl_bs], device))
        if (i // args.vl_bs + 1) % 15 == 0:
            print(f"  VL {min(i + args.vl_bs, len(prompts))}/{len(prompts)}", flush=True)

    del pipe_enc
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Phase 1 done in {time.perf_counter() - t1:.1f}s (lh={lh}, lw={lw})", flush=True)

    # --- Phase 2: Transformer resident 8-step Turbo denoising ---
    t2 = time.perf_counter()
    free_b, _ = torch.cuda.mem_get_info(0)
    use_int8 = args.force_int8 or (free_b < 15.8 * 1024**3)
    print(f"Phase 2: Loading transformer + merging LoRA (free={free_b/1e9:.2f}GB, use_int8={use_int8})...", flush=True)
    transformer = QwenImage21Transformer2DModel.from_pretrained(
        args.model_dir, subfolder="transformer", dtype=torch.bfloat16
    )
    n_app = apply_lora_to_bf16_transformer(transformer, Path(args.lora_path), alpha=args.alpha, scale_mult=1.0)
    if use_int8:
        n_tq = maybe_quantize_transformer_int8(transformer, device)
        print(f"  Merged {n_app} LoRA layers & quantized {n_tq} blocks to INT8.", flush=True)
    else:
        print(f"  Merged {n_app} LoRA layers in pure BF16.", flush=True)
    transformer.to(device).eval()

    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model_dir, subfolder="scheduler")
    mi = json.loads((Path(args.model_dir) / "model_index.json").read_text(encoding="utf-8"))
    sigmas = list(mi.get("sample_sigmas") or [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568])

    if len(sigmas) != args.steps:
        raise ValueError("Expected the eight-step Turbo schedule")
    n_tok = cond_lats[0].shape[0]
    c_dim = cond_lats[0].shape[1]
    img_shapes = [[(1, lh, lw), (1, lh, lw)]]
    kv_cache_cls = QwenImage21Pipeline.__call__.__globals__.get("QwenImage21KVCache")
    cache_enabled = (kv_cache_cls is not None) and bool(getattr(transformer.config, "causal_condition", False))
    num_blocks = len(transformer.transformer_blocks)
    print(f"  Denoising config: n_tok={n_tok}, cache_enabled={cache_enabled}, blocks={num_blocks}, steps={len(sigmas)}", flush=True)
    out_lats = []

    with torch.no_grad():
        for idx, (clat, (pe, ipm)) in enumerate(zip(cond_lats, vl_outs)):
            scheduler.set_timesteps(sigmas=sigmas, device=device)
            timesteps = scheduler.timesteps
            gen = torch.Generator(device=device).manual_seed(args.seed)
            latents = torch.randn((1, n_tok, c_dim), generator=gen, device=device, dtype=torch.bfloat16)
            in_lat = clat.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            pe_d = pe.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            pem_d = torch.ones((1, pe.shape[0]), device=device, dtype=torch.bool)
            img_mask = torch.cat([ipm.unsqueeze(0).to(device=device, dtype=torch.bool),
                                  torch.ones((1, n_tok // 4), device=device, dtype=torch.bool)], dim=1)
            cond_cache = kv_cache_cls(num_blocks) if cache_enabled else None
            for i_step, t in enumerate(timesteps):
                kv_mode = ("extract" if i_step == 0 else "cached") if cache_enabled else None
                model_in = torch.cat([in_lat, latents], dim=1)
                ts = t.expand(1).to(latents.dtype)
                noise_pred = transformer(
                    hidden_states=model_in,
                    timestep=ts / 1000.0,
                    encoder_hidden_states=pe_d,
                    encoder_hidden_states_mask=pem_d,
                    img_shapes=img_shapes,
                    img_mask=img_mask,
                    kv_cache=cond_cache,
                    kv_cache_mode=kv_mode,
                    return_dict=False,
                )[0]
                noise_pred = noise_pred[:, -n_tok:]
                latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            out_lats.append(latents.squeeze(0).cpu().to(torch.bfloat16))
            if (idx + 1) % 20 == 0 or idx == 0 or (idx + 1) == len(slots):
                dt = time.perf_counter() - t2
                print(f"  Denoise {idx + 1}/{len(slots)} ({dt/(idx+1):.2f}s/slot, elapsed={dt:.1f}s)", flush=True)

    del transformer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Phase 2 done in {time.perf_counter() - t2:.1f}s", flush=True)

    # --- Phase 3: VAE decode ---
    t3 = time.perf_counter()
    print("Phase 3: Decoding restored latents...", flush=True)
    vae = AutoencoderKLQwenImage21.from_pretrained(args.model_dir, subfolder="vae", dtype=torch.bfloat16).to(device).eval()
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    restored_512 = []
    with torch.no_grad():
        for i in range(0, len(out_lats), args.vae_bs):
            batch = torch.stack(out_lats[i:i + args.vae_bs], dim=0).to(device=device, dtype=torch.bfloat16)
            B = batch.shape[0]
            lat_5d = batch.transpose(1, 2).view(B, c_dim, 1, lh, lw)
            lat_5d = lat_5d * std + mean
            dec = vae.decode(lat_5d, return_dict=False)[0][:, :, 0]  # (B, 4, H, W)
            dec_rgb = (dec[:, :3].float().clamp(-1.0, 1.0) * 0.5 + 0.5)
            dec_u8 = (dec_rgb.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            for j in range(B):
                restored_512.append(Image.fromarray(dec_u8[j], mode="RGB").convert("L"))
    del vae
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Phase 3 done in {time.perf_counter() - t3:.1f}s", flush=True)

    # --- Composite full-page images ---
    out_box_u8, out_nb_u8 = composite_outputs(raw_gray, slots, crops_info, restored_512,
                                              box_pad=4, box_feather=6.0)
    Image.fromarray(out_box_u8, mode="L").convert("RGB").save(out_dir / "fs159_qwen21_boxes_only.png")
    Image.fromarray(out_nb_u8, mode="L").convert("RGB").save(out_dir / "fs159_qwen21_neighborhood_blend.png")

    # Box overlay visualization on raw image
    ov = raw_rgb.copy()
    dr = ImageDraw.Draw(ov)
    for s in slots:
        col = (255, 165, 0) if s["damage_type"] == "erased" else (60, 230, 120)
        dr.rectangle(s["target_bbox"], outline=col, width=2)
    ov.save(out_dir / "fs159_raw_boxes_overlay.jpg", quality=92)

    # Load UniHIR baselines if present
    u_local = Image.open(args.unihir_local).convert("RGB") if Path(args.unihir_local).exists() else None
    u_full = Image.open(args.unihir_full).convert("RGB") if Path(args.unihir_full).exists() else None

    # 2x2 full-page compare
    tw, th = 1200, round(1200 * H / W)
    panels = [
        (f"RAW + {len(slots)} targets (green=partial, orange=erased)", ov),
        ("Qwen21 run4 LoRA (boxes)", Image.fromarray(out_box_u8).convert("RGB")),
        ("Qwen21 run4 LoRA (two-character blend)", Image.fromarray(out_nb_u8).convert("RGB")),
        ("UniHIR reference" if u_local else "RAW", u_local if u_local else raw_rgb),
    ]
    grid = Image.new("RGB", (tw * 2, (th + 28) * 2), (18, 18, 18))
    gdr = ImageDraw.Draw(grid)
    for idx, (lbl, im) in enumerate(panels):
        px = (idx % 2) * tw
        py = (idx // 2) * (th + 28)
        gdr.text((px + 8, py + 6), lbl, fill=(255, 230, 120))
        grid.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (px, py + 28))
    grid.save(out_dir / "fs159_compare_4way.jpg", quality=92)

    # Zoomed comparison crops for two dense damaged regions
    regions = [
        ("left_dense", (160, 420, 620, 960)),
        ("mid_dense", (600, 420, 1060, 960)),
    ]
    r_cols = [("RAW", raw_rgb), ("Qwen21_box", Image.fromarray(out_box_u8).convert("RGB")),
              ("Qwen21_nb", Image.fromarray(out_nb_u8).convert("RGB"))]
    if u_local:
        r_cols.append(("UniHIR_local", u_local))
    if u_full:
        r_cols.append(("UniHIR_full", u_full))
    sz_w, sz_h = 360, 420
    zsheet = Image.new("RGB", (sz_w * len(r_cols), (sz_h + 26) * len(regions)), (18, 18, 18))
    zdr = ImageDraw.Draw(zsheet)
    for ri, (rname, box) in enumerate(regions):
        y0 = ri * (sz_h + 26)
        for ci, (cname, im) in enumerate(r_cols):
            x0 = ci * sz_w
            zdr.text((x0 + 6, y0 + 5), f"{rname} | {cname}", fill=(255, 230, 120))
            crop = im.resize((W, H), Image.Resampling.LANCZOS).crop(box).resize((sz_w, sz_h), Image.Resampling.LANCZOS)
            zsheet.paste(crop, (x0, y0 + 26))
    zsheet.save(out_dir / "fs159_seam_zoom.jpg", quality=92)

    # Per-slot zoomed contact sheet (12 partial + 12 erased)
    part_idx = [i for i, s in enumerate(slots) if s["damage_type"] != "erased"][:12]
    eras_idx = [i for i, s in enumerate(slots) if s["damage_type"] == "erased"][:12]
    pick = part_idx + eras_idx
    csz = 96
    ncols = 4  # raw | qwen21 | unihir_local | unihir_full
    csheet = Image.new("RGB", (ncols * csz * 2 + 24, ((len(pick) + 1) // 2) * (csz + 20) + 22), (16, 16, 16))
    cdr = ImageDraw.Draw(csheet)
    for half_i in range(2):
        ox = half_i * (ncols * csz + 24)
        for ci, nm in enumerate(["raw", "qwen21", "u_loc", "u_full"]):
            cdr.text((ox + ci * csz + 4, 3), nm, fill=(255, 230, 120))
    for k, si in enumerate(pick):
        half_i = k % 2
        row_i = k // 2
        ox = half_i * (ncols * csz + 24)
        oy = 22 + row_i * (csz + 20)
        bx1, by1, bx2, by2 = slots[si]["target_bbox"]
        pad = 22
        cb = (max(0, bx1 - pad), max(0, by1 - pad), min(W, bx2 + pad), min(H, by2 + pad))
        imgs_row = [
            raw_rgb.crop(cb),
            Image.fromarray(out_nb_u8).convert("RGB").crop(cb),
            u_local.resize((W, H)).crop(cb) if u_local else raw_rgb.crop(cb),
            u_full.resize((W, H)).crop(cb) if u_full else raw_rgb.crop(cb),
        ]
        for ci, im in enumerate(imgs_row):
            csheet.paste(im.resize((csz, csz), Image.Resampling.BILINEAR), (ox + ci * csz, oy))
        tag = f"{slots[si]['cell_id']} {slots[si]['damage_type'][:3]} {slots[si]['char']}"
        cdr.text((ox + 4, oy + csz + 2), tag, fill=(255, 255, 255))
    csheet.save(out_dir / "fs159_slots_contact.jpg", quality=92)

    meta_out = {
        "image": args.image,
        "ledger": args.ledger,
        "lora": args.lora_path,
        "n_slots": len(slots),
        "boxing": ledger.get("boxing"),
        "vlm_conditions": sum(c["source"] in ("vlm", "joint") for c in conditions),
        "seed": args.seed,
        "denoise_steps": len(sigmas),
        "n_erased": sum(1 for s in slots if s["damage_type"] == "erased"),
        "n_partial": sum(1 for s in slots if s["damage_type"] != "erased"),
        "use_int8_transformer": use_int8,
        "fov_scale": args.fov_scale,
        "size": size,
        "total_s": round(time.perf_counter() - t_all, 1),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE:", json.dumps(meta_out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
