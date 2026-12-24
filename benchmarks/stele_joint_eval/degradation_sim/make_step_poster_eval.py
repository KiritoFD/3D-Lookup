"""Low-VRAM sequential multi-checkpoint progression evaluator for InternVL-U LoRA.

Encodes VLM conditioning ONCE on CPU (reused across all checkpoints!) and runs
`generation_decoder` (3.81 GB BF16) one CFG branch at a time (bs=1 x 3) on GPU so
peak VRAM stays ~4.2 GB — completely safe even on shared GPUs with 5.5 GB free!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg-pkgs")
sys.path.insert(0, "/root/bagel_exp/InternVL-U")
sys.path.insert(0, "/root/Test")

import numpy as np
import torch
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import retrieve_timesteps
from PIL import Image

from internvlu import InternVLUPipeline
from benchmarks.stele_joint_eval.degradation_sim.internvlu_lora_utils import (
    apply_lora_to_bf16_model,
    enable_fast_sdpa_for_decoder,
)
from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import (
    build_stele_prompt,
)


def pick_eval_rows(data_root: Path) -> list[dict]:
    """Fixed 6-sample diverse showcase matching our earlier eval_07000 picks where possible."""
    rows = [json.loads(l) for l in open(data_root / "index_val.jsonl", encoding="utf-8") if l.strip()]
    wanted = ["val_000002", "val_000004", "val_000012", "val_000008", "val_000013", "val_000000"]
    by_id = {r["sample_id"]: r for r in rows}
    picks = [by_id[w] for w in wanted if w in by_id]
    if len(picks) < 6:
        for r in rows:
            if r not in picks:
                picks.append(r)
            if len(picks) >= 6:
                break
    return picks


def img_l1_psnr(pred: Image.Image, tgt: Image.Image) -> tuple[float, float]:
    a = np.asarray(pred.convert("L"), dtype=np.float32) / 255.0
    b = np.asarray(tgt.convert("L"), dtype=np.float32) / 255.0
    l1 = float(np.abs(a - b).mean())
    mse = float(((a - b) ** 2).mean())
    psnr = 99.0 if mse < 1e-10 else float(-10.0 * np.log10(mse))
    return round(l1, 4), round(psnr, 2)


def process_diff_norm(diff_norm: torch.Tensor, k: float = 0.4) -> torch.Tensor:
    pow_result = torch.pow(diff_norm, k)
    return torch.where(
        diff_norm > 1.0,
        pow_result,
        torch.where(diff_norm < 1.0, torch.ones_like(diff_norm), diff_norm),
    )


@torch.no_grad()
def run_one_sample_seq_cfg(
    pipe: InternVLUPipeline,
    cached_cond: dict,
    steps: int,
    all_cfg: float,
    part_cfg: float,
    seed: int,
    device: torch.device,
) -> Image.Image:
    """Exact dual-CFG loop running 1 branch at a time (bs=1) to keep VRAM <= 4.3 GB."""
    gen_dec = pipe.generation_decoder
    trans = gen_dec.decoder
    sched = pipe.scheduler
    sched.config["flow_shift"] = gen_dec.config.flow_shift
    timesteps, _ = retrieve_timesteps(sched, steps, device, None, None)

    latent_channels = trans.config.in_channels // (trans.config.patch_size ** 2)
    gen = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((1, latent_channels, 64, 64), generator=gen, device=device, dtype=torch.float32)

    pe = cached_cond["prompt_embeds"].to(device, dtype=torch.bfloat16)
    pam = cached_cond["prompt_attention_mask"].to(device)
    eim = cached_cond["encoder_image_token_mask"].to(device)
    fhw_list = cached_cond["image_fhw_cond"]
    cond_in = cached_cond["conditional_input"]
    cond_in_dev = [c.to(device, dtype=torch.bfloat16) if c is not None else None for c in cond_in]
    fhw_dev = [f.to(device) for f in fhw_list]

    timestep_trunc = 930
    for t in timesteps:
        ts = (t.expand(1) * getattr(trans.config, "timestep_scale", 1.0)).to(dtype=torch.bfloat16)
        lat_in = latents.to(dtype=torch.bfloat16)
        preds = []
        for bi in range(3):
            ci = None
            if cond_in_dev[bi] is not None and cond_in_dev[bi].shape[0] > 0:
                ci = [cond_in_dev[bi]]
            vp = trans(
                lat_in,
                encoder_hidden_states=pe[bi : bi + 1],
                encoder_attention_mask=pam[bi : bi + 1],
                encoder_image_token_mask=eim[bi : bi + 1],
                image_fhw_cond=[fhw_dev[bi]],
                timestep=ts,
                return_dict=False,
                conditional_input=ci,
                padding_type="pad",
            )[0].float()
            preds.append(vp)
        noise_pred_cond, noise_pred_part_cond, noise_pred_uncond = preds
        if timestep_trunc > 0 and t > timestep_trunc:
            part_diff_norm = torch.norm(noise_pred_part_cond - noise_pred_uncond, dim=1, keepdim=True)
            diff_norm = torch.norm(noise_pred_cond - noise_pred_part_cond, dim=1, keepdim=True)
            noise_pred = (
                noise_pred_uncond
                + part_cfg * (noise_pred_part_cond - noise_pred_uncond) / process_diff_norm(part_diff_norm, 0.4)
                + all_cfg * (noise_pred_cond - noise_pred_part_cond) / process_diff_norm(diff_norm, 0.4)
            )
        else:
            noise_pred = (
                noise_pred_uncond
                + part_cfg * (noise_pred_part_cond - noise_pred_uncond)
                + all_cfg * (noise_pred_cond - noise_pred_part_cond)
            )
        latents = sched.step(noise_pred, t, latents, return_dict=False)[0]

    # Decode latent using VAE
    return latents.cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/InternVL-U")
    ap.add_argument("--run-dir", default="/root/bagel_exp/internvlu_lora/run1_vaecache_onlinevlm_r64_24k")
    ap.add_argument("--data-root", default="/root/bagel_exp/stele_degradation_sim/stele_sim_v3_simkai_sw1_128k")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps-list", default="0,1000,4000,8000,13000")
    ap.add_argument("--num-infer-steps", type=int, default=20)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run_dir)
    data_root = Path(args.data_root)
    ckpt_steps = [int(x) for x in args.steps_list.split(",") if x.strip()]
    device = torch.device("cuda:0")

    rows = pick_eval_rows(data_root)
    print(f"Selected {len(rows)} eval rows: {[r['sample_id'] + ':' + r['character'] for r in rows]}", flush=True)

    t0 = time.time()
    pipe = InternVLUPipeline.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16)
    enable_fast_sdpa_for_decoder(pipe.generation_decoder.decoder)

    # Save pristine base weights of decoder on CPU for clean reloads across checkpoints
    base_state = {k: v.detach().cpu().clone() for k, v in pipe.generation_decoder.decoder.state_dict().items()}

    # Step 1: Encode ALL 6 samples' VLM hidden states ONCE on GPU 1 (drop unused lm_head -> ~4.08 GB!)
    print("Encoding VLM hidden states on GPU 1 (once for all checkpoints, lm_head on CPU -> ~4.1 GB)...", flush=True)
    # Move only needed VLM submodules to GPU (saves 622 MB by skipping unused lm_head!)
    vlm = pipe.vlm
    vlm.vision_model.to(device).eval()
    vlm.mlp1.to(device).eval()
    vlm.special_token_embedding.to(device).eval()
    vlm.language_model.model.to(device).eval()
    # Keep special token embeddings on GPU too if present
    for attr in ("img_start_token_embed", "img_end_token_embed", "img_uncond_token_embed", "img_context_token_embed"):
        if hasattr(vlm, attr) and isinstance(getattr(vlm, attr), torch.Tensor):
            setattr(vlm, attr, torch.nn.Parameter(getattr(vlm, attr).to(device), requires_grad=False))
    # Replace language_model.lm_head call via monkey-patch to avoid computing unused vocab logits
    orig_lm = vlm.language_model
    def _vlm_hs_only(input_ids, attention_mask, pixel_values):
        input_embeds = orig_lm.get_input_embeddings()(input_ids)
        input_embeds = vlm.replace_img_special_tokens(input_embeds, input_ids)
        B, N, C = input_embeds.shape
        if pixel_values is not None:
            vit_embeds = vlm.extract_feature(pixel_values)
            flat_e = input_embeds.reshape(B * N, C)
            sel = input_ids.reshape(B * N) == vlm.img_context_token_id
            flat_e[sel] = vit_embeds.reshape(-1, C).to(flat_e.device)
            input_embeds = flat_e.reshape(B, N, C)
        return orig_lm.model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

    cached_items = []
    dam_pils, cln_pils = [], []
    for idx, meta in enumerate(rows):
        d = data_root / "samples" / meta["split"] / meta["sample_id"]
        dam = Image.open(d / "damaged.png").convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
        cln = Image.open(d / "clean.png").convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
        dam.save(out_dir / f"{meta['sample_id']}_damaged.png")
        cln.save(out_dir / f"{meta['sample_id']}_clean.png")
        dam_pils.append(dam)
        cln_pils.append(cln)

        prompt = build_stele_prompt(meta, is_train=False)
        inputs = pipe.processor(
            prompt=prompt, image=dam, generation_mode="image", padding=True,
            return_tensors="pt", height=args.size, width=args.size,
        )
        with torch.no_grad():
            # Run 1 branch at a time? For VLM batch=3 is tiny (<0.15 GB acts) so safe on GPU 1!
            ids_gpu = inputs["input_ids"].to(device)
            am_gpu = inputs["attention_mask"].to(device)
            pv_gpu = inputs["pixel_values"].to(device, dtype=torch.bfloat16)
            pvg_gpu = inputs["pixel_values_gen"].to(device, dtype=torch.bfloat16)
            grid_gpu = inputs["image_grid_thw_gen"].to(device)
            flags_gpu = inputs["generation_flags"].to(device)
            out = _vlm_hs_only(ids_gpu, am_gpu, pv_gpu)
            di = pipe._prepare_diffusion_inputs(
                input_ids=ids_gpu, attention_mask=am_gpu, pixel_values=pv_gpu,
                pixel_values_gen=pvg_gpu, image_grid_thw_gen=grid_gpu,
                generation_flags=flags_gpu, vlm_hidden_states=out.hidden_states,
            )
        cached_items.append({
            "meta": meta,
            "encoder_hidden_states": [t.cpu().to(torch.bfloat16) for t in di["encoder_hidden_states"]],
            "encoder_image_token_mask": [t.cpu() for t in di["encoder_image_token_mask"]],
            "image_fhw_cond": [t.cpu() for t in di["image_fhw_cond"]],
            "conditional_image": [c.cpu() if isinstance(c, torch.Tensor) else c for c in di["conditional_image"]],
        })
        print(f"  GPU1 VLM {idx+1}/{len(rows)} done (peak={torch.cuda.max_memory_allocated(device)/1e9:.2f}GB, {time.time()-t0:.1f}s)", flush=True)

    # Free VLM from GPU before running decoder
    vlm.cpu()
    torch.cuda.empty_cache()

    # Step 2: Encode VAE conditional latents on GPU (0.25 GB VRAM!)
    pipe.vae.to(device).eval()
    prepared = []
    for ci in cached_items:
        cond_lat_list = []
        for c_im in ci["conditional_image"]:
            if c_im is not None and c_im.shape[0] > 0:
                cond_lat_list.append(pipe.image_pipeline.pixels_to_latents(c_im.to(device, dtype=torch.bfloat16), max_bs=1).cpu().to(torch.bfloat16))
            else:
                cond_lat_list.append(torch.zeros((0, 16, 64, 64), dtype=torch.bfloat16))
        # Prepare padded encoder hidden states on CPU (matches generation_decoder.prepare_forward_input!)
        pipe.generation_decoder.cpu()
        with torch.no_grad():
            pe, pam, eim = pipe.generation_decoder.prepare_forward_input(
                ci["encoder_hidden_states"], encoder_image_token_mask=ci["encoder_image_token_mask"]
            )
        prepared.append({
            "meta": ci["meta"],
            "prompt_embeds": pe.cpu(),
            "prompt_attention_mask": pam.cpu(),
            "encoder_image_token_mask": eim.cpu(),
            "image_fhw_cond": ci["image_fhw_cond"],
            "conditional_input": cond_lat_list,
        })
    pipe.vae.cpu()
    torch.cuda.empty_cache()

    # Step 3: Run each checkpoint sequentially on GPU 1 (~4.1 GB peak VRAM!)
    results = {"steps": ckpt_steps, "samples": []}
    for r in rows:
        results["samples"].append({
            "sample_id": r["sample_id"],
            "character": r["character"],
            "damage_bin": r["damage_bin"],
            "seen": bool(r.get("char_seen_in_train", True)),
            "loc_mode": r.get("generator_params", {}).get("loc_mode", ""),
            "metrics": {},
        })

    latents_by_step: dict[int, list[torch.Tensor]] = {}
    for s in ckpt_steps:
        print(f"=== Running checkpoint step={s} ===", flush=True)
        pipe.generation_decoder.decoder.load_state_dict(base_state)
        if s > 0:
            lp = run_dir / f"lora_step_{s:05d}.safetensors"
            n_m = apply_lora_to_bf16_model(pipe.generation_decoder.decoder, lp)
            print(f"  Merged {n_m} LoRA layers from {lp.name}", flush=True)
        pipe.generation_decoder.to(device).eval()
        torch.cuda.reset_peak_memory_stats()
        s_lats = []
        for idx, pc in enumerate(prepared):
            lat = run_one_sample_seq_cfg(
                pipe, pc, steps=args.num_infer_steps, all_cfg=4.5, part_cfg=2.0,
                seed=args.seed + idx, device=device,
            )
            s_lats.append(lat)
        pm = torch.cuda.max_memory_allocated(device) / 1e9
        print(f"  step={s} done (peak_VRAM={pm:.2f} GB, elapsed={time.time()-t0:.1f}s)", flush=True)
        latents_by_step[s] = s_lats
        pipe.generation_decoder.cpu()
        torch.cuda.empty_cache()

    # Step 4: Decode all latents with VAE & compute PSNR/L1
    pipe.vae.to(device).eval()
    for s in ckpt_steps:
        for idx, lat in enumerate(latents_by_step[s]):
            out_t = pipe.image_pipeline.latents_to_pixels(lat.to(device, dtype=torch.bfloat16), max_bs=1)
            out_t = ((127.5 * out_t + 128.0) / 255.0).clamp(0, 1)
            arr = (out_t[0].cpu().float().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            im = Image.fromarray(arr)
            sid = rows[idx]["sample_id"]
            im.save(out_dir / f"{sid}_step_{s:05d}.png")
            l1, psnr = img_l1_psnr(im, cln_pils[idx])
            results["samples"][idx]["metrics"][str(s)] = {"l1": l1, "psnr": psnr}

    (out_dir / "poster_metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    # Print compact summary table
    for s in ckpt_steps:
        ps = [x["metrics"][str(s)]["psnr"] for x in results["samples"]]
        ls = [x["metrics"][str(s)]["l1"] for x in results["samples"]]
        print(f"SUMMARY step={s:5d}: mean_PSNR={np.mean(ps):.2f} dB  mean_L1={np.mean(ls):.4f}")
    print(f"POSTER_EVAL_DONE in {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
