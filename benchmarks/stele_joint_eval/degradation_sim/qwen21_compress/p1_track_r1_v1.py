"""P1 Zero-Training Screening: Track R1 (Resolution Sweep) + Track V1 (TE Vision Ablation).

Strictly keeps `Qwen-Image-2.1-Turbo` + `run4_simkai_v3_512_r16/lora_step_00600.safetensors`
+ 8-step Turbo scheduler + fixed seeds + ZERO STD!
Measures:
  - R1a: VAE round-trip across `512, 384, 320, 256, 192, 128` (real + synthetic)
  - R1b: Full 8-step restoration across `512/512, 384/384, 320/320, 256/256, 384/256, 192/192, 128/128`
         recording exact `lh, lw, n_tok`, `vl_len`, `s/slot`, `est_117_s`, and `peak_vram_gb`.
  - V1:  TE vision ablation on identical DiT VAE latent (`512/512`):
         V0 (orig) | V1 (gray 128) | V2 (wrong-char) | V3 (low-res 128 visual) | V4 (TRUE skip visual tower!)
         plus counterfactual test on real heavy-damaged `C22_R02` (`身` -> `華/空/眾`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg21-pkgs")
sys.path.insert(0, "/root/Test")

import numpy as np
import torch
from diffusers import (
    AutoencoderKLQwenImage21,
    FlowMatchEulerDiscreteScheduler,
    QwenImage21Pipeline,
    QwenImage21Transformer2DModel,
)
from PIL import Image, ImageDraw, ImageFont

from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_cache_v3 import (
    encode_vae_batch,
    encode_vl_batch,
    flatten_for_vl,
    quantize_qwen3vl_llm,
)
from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import (
    apply_lora_to_bf16_transformer,
    build_stele_prompt,
)
from benchmarks.stele_joint_eval.degradation_sim.qwen21_pipeline_restore import (
    crop_with_pad,
    estimate_damage_meta,
    maybe_quantize_transformer_int8,
)
from benchmarks.stele_joint_eval.repair_boxes import apply_image_policy

REAL_TOP12_IDS = [
    "C22_R02", "C15_R17", "C26_R03", "C27_R03",
    "C23_R03", "C23_R02", "C23_R01", "C23_R05",
    "C26_R17", "C21_R02", "C24_R03", "C29_R06",
]
SYN_VAL_IDS = ["val_000002", "val_000004", "val_000012", "val_000008", "val_000013", "val_000000"]


def _load_font(sz: int):
    for p in ("/root/Test/UniHIR/font/KaiXinSongA.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def _psnr_l1(a_im: Image.Image, b_im: Image.Image, sz: int = 256) -> tuple[float, float]:
    a = np.asarray(a_im.convert("L").resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    b = np.asarray(b_im.convert("L").resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    l1 = float(np.abs(a - b).mean())
    mse = float(((a - b) ** 2).mean())
    psnr = 99.0 if mse < 1e-10 else float(-10.0 * math.log10(mse))
    return round(psnr, 2), round(l1, 4)


def _load_test_cases(image_path: str, ledger_path: str, data_root: str) -> tuple[list[dict], list[dict]]:
    raw_gray = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
    led = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
    apply_image_policy(led, raw_gray)
    by_id = {s["cell_id"]: s for s in led["slots"] if s.get("disposition") == "submit"}
    real_cases = []
    for cid in REAL_TOP12_IDS:
        s = by_id[cid]
        bb = [round(v) for v in (s.get("glyph_bbox") or s["bbox"])]
        real_cases.append({
            "id": cid, "kind": "real", "char": s["recovered_character"],
            "bbox": bb, "crop_side": s["crop_side"],
            "damage_bin": s["damage_bin"], "white_fraction": s["white_fraction"],
            "raw_gray": raw_gray,
        })

    dr = Path(data_root)
    vrows = {r["sample_id"]: r for r in (json.loads(l) for l in open(dr / "index_val.jsonl", encoding="utf-8") if l.strip())}
    syn_cases = []
    for sid in SYN_VAL_IDS:
        m = vrows[sid]
        d = dr / "samples" / m["split"] / sid
        syn_cases.append({
            "id": sid, "kind": "syn", "char": m["character"],
            "dam_im": Image.open(d / "damaged.png").convert("L"),
            "cln_im": Image.open(d / "clean.png").convert("L"),
            "meta": m, "seen": int(bool(m.get("char_seen_in_train", True))),
        })
    return real_cases, syn_cases


def _make_crop_and_prompt(case: dict, cond_size: int, fov_scale: float = 3.2) -> tuple[Image.Image, str]:
    if case["kind"] == "real":
        im_rgba, _info, cbox = crop_with_pad(case["raw_gray"], case["bbox"], scale=fov_scale, size=cond_size, crop_side=case["crop_side"])
        meta = estimate_damage_meta(case["damage_bin"], case["white_fraction"], case["char"], cbox, cond_size)
        return im_rgba, build_stele_prompt(meta, is_train=False)
    dam_r = case["dam_im"].resize((cond_size, cond_size), Image.Resampling.BILINEAR).convert("RGBA")
    m = dict(case["meta"])
    orig_r = float(m.get("resolution", case["dam_im"].size[0]))
    if m.get("layout", {}).get("target_bbox_xyxy_cond"):
        sc = cond_size / max(1.0, orig_r)
        m["layout"] = dict(m["layout"])
        m["layout"]["target_bbox_xyxy_cond"] = [v * sc for v in m["layout"]["target_bbox_xyxy_cond"]]
    m["resolution"] = cond_size
    return dam_r, build_stele_prompt(m, is_train=False)


def _decode_lats(vae: AutoencoderKLQwenImage21, lats: list[torch.Tensor], lh: int, lw: int, device: torch.device) -> list[Image.Image]:
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    outs = []
    with torch.no_grad():
        for i in range(0, len(lats), 4):
            batch = torch.stack(lats[i : i + 4], dim=0).to(device=device, dtype=torch.bfloat16)
            B, _, C = batch.shape
            lat_5d = batch.transpose(1, 2).view(B, C, 1, lh, lw) * std + mean
            dec = vae.decode(lat_5d, return_dict=False)[0][:, :, 0]
            rgb = (dec[:, :3].float().clamp(-1.0, 1.0) * 0.5 + 0.5).permute(0, 2, 3, 1).cpu().numpy()
            for j in range(B):
                outs.append(Image.fromarray((rgb[j] * 255.0).round().astype(np.uint8), mode="RGB").convert("L"))
    return outs


@torch.no_grad()
def _encode_vl_skip_visual(pipe: QwenImage21Pipeline, prompts: list[str], images: list[Image.Image], device: torch.device,
                           placeholder_mode: str = "zero") -> tuple[list[tuple[torch.Tensor, torch.Tensor]], dict]:
    """TRUE skip visual tower: bypasses `text_encoder.model.visual` completely (0 calls!).
    Preserves exact token layout, RoPE position_ids, attention_mask, and `img_token_id` span.
    """
    te = pipe.text_encoder
    m = te.model
    lm = getattr(m, "language_model", m)
    vis = getattr(m, "visual", None)
    assert vis is not None, f"Could not find visual tower on {type(m)}"

    # Tokenize with exact same layout (still gets image_grid_thw for exact placeholder count, never runs ViT!)
    replace = "<image1><|vision_start|><|image_pad|><|vision_end|>"
    template = pipe.prompt_template_ti2i.replace("<image1><|vision_start|><|image_pad|><|vision_end|>", replace)
    texts = [template.format(" " if not p else p) for p in prompts]
    vl_imgs = [flatten_for_vl(im) for im in images]
    mi = pipe.processor(text=texts, images=vl_imgs, padding=True, padding_side="left", return_tensors="pt").to(device)

    input_ids = mi.input_ids
    attn_mask = mi.attention_mask
    # Count visual calls strictly
    vis_calls = {"n": 0}
    orig_vis_fwd = vis.forward
    def _fail_vis(*a, **kw):
        vis_calls["n"] += 1
        raise RuntimeError("V4 MUST NOT RUN VISUAL TOWER!")
    vis.forward = _fail_vis

    # Bypass visual tower by running LM directly on `inputs_embeds` (zero vectors at image_pad tokens!)
    handle = lm.norm.register_forward_hook(lambda mod, args, out: args[0])
    try:
        embeds = lm.embed_tokens(input_ids)
        img_pad_mask = (input_ids == pipe._img_token_id)
        if placeholder_mode == "zero":
            embeds = embeds.masked_fill(img_pad_mask.unsqueeze(-1), 0.0)
        # Note: we do NOT pass pixel_values or deepstack_visual_embeds!
        lm_out = lm(
            inputs_embeds=embeds,
            attention_mask=attn_mask,
            use_cache=False,
            output_hidden_states=True,
        )
        hs_all = lm_out.hidden_states[-1]
    finally:
        handle.remove()
        vis.forward = orig_vis_fwd

    assert vis_calls["n"] == 0, "Visual tower was unexpectedly called!"
    split_hs = list(pipe._extract_masked_hidden(hs_all, attn_mask))
    outs = []
    for hs, ids, msk in zip(split_hs, input_ids, attn_mask):
        h_trim = hs[pipe._drop_idx:].cpu().to(torch.bfloat16)
        ipm = (ids[msk.bool()] == pipe._img_token_id)[pipe._drop_idx:].cpu().to(torch.bool)
        outs.append((h_trim, ipm))
    info = {"vis_calls": vis_calls["n"], "seq_len": int(outs[0][0].shape[0]), "n_img_tok": int(outs[0][1].sum().item())}
    return outs, info


@torch.no_grad()
def _run_dit_batch(transformer, scheduler, sigmas, cond_lats, lh_c, lw_c, vl_outs, lh_o, lw_o, device, seed: int = 42):
    c_dim = cond_lats[0].shape[1]
    n_tok_c = cond_lats[0].shape[0]
    n_tok_o = lh_o * lw_o
    img_shapes = [[(1, lh_c, lw_c), (1, lh_o, lw_o)]]
    out_lats = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for idx, (clat, (pe, ipm)) in enumerate(zip(cond_lats, vl_outs)):
        scheduler.set_timesteps(sigmas=sigmas, device=device)
        timesteps = scheduler.timesteps
        gen = torch.Generator(device=device).manual_seed(seed)
        latents = torch.randn((1, n_tok_o, c_dim), generator=gen, device=device, dtype=torch.bfloat16)
        in_lat = clat.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        pe_d = pe.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        pem_d = torch.ones((1, pe.shape[0]), device=device, dtype=torch.bool)
        img_mask = torch.cat([
            ipm.unsqueeze(0).to(device=device, dtype=torch.bool),
            torch.ones((1, n_tok_o // 4), device=device, dtype=torch.bool),
        ], dim=1)
        for t in timesteps:
            model_in = torch.cat([in_lat, latents], dim=1)
            ts = t.expand(1).to(latents.dtype)
            noise_pred = transformer(
                hidden_states=model_in,
                timestep=ts / 1000.0,
                encoder_hidden_states=pe_d,
                encoder_hidden_states_mask=pem_d,
                img_shapes=img_shapes,
                img_mask=img_mask,
                return_dict=False,
            )[0]
            noise_pred = noise_pred[:, -n_tok_o:]
            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
        if idx == 0:
            torch.cuda.synchronize()
            t_warm = time.perf_counter()
        out_lats.append(latents.squeeze(0).cpu().to(torch.bfloat16))
    torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    steady_s = (time.perf_counter() - t_warm) / max(1, len(cond_lats) - 1) if len(cond_lats) > 1 else total_s
    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    return out_lats, {
        "n_tok_cond": n_tok_c, "n_tok_out": n_tok_o,
        "steady_s_per_slot": round(steady_s, 3),
        "est_117_dit_s": round(steady_s * 117.0, 1),
        "peak_vram_gb": round(peak_gb, 2),
    }


def _save_grid(out_p: Path, row_labels: list[str], col_labels: list[str], imgs_2d: list[list[Image.Image]], notes_2d: list[list[str]] | None = None, tile: int = 160, title: str = ""):
    ft = _load_font(12)
    ft_t = _load_font(17)
    lw, top_h, rl = 96, 54, 18
    W = lw + len(col_labels) * (tile + 4) + 4
    H = top_h + len(row_labels) * (tile + rl + 4) + 8
    cv = Image.new("RGB", (W, H), (14, 17, 23))
    dr = ImageDraw.Draw(cv)
    dr.text((10, 8), title, fill=(245, 200, 100), font=ft_t)
    for ci, cl in enumerate(col_labels):
        dr.text((lw + ci * (tile + 4) + 6, 34), cl, fill=(235, 238, 245), font=ft)
    for ri, rl_txt in enumerate(row_labels):
        y = top_h + ri * (tile + rl + 4)
        dr.text((8, y + tile // 2 - 8), rl_txt, fill=(220, 225, 235), font=ft)
        for ci, im in enumerate(imgs_2d[ri]):
            x = lw + ci * (tile + 4) + 4
            cv.paste(im.convert("L").convert("RGB").resize((tile, tile), Image.Resampling.BILINEAR), (x, y))
            if notes_2d and notes_2d[ri][ci]:
                dr.text((x + 3, y + tile + 1), notes_2d[ri][ci], fill=(195, 205, 220), font=ft)
    cv.save(out_p, quality=93)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/Qwen-Image-2.1-Turbo")
    ap.add_argument("--lora-path", default="/root/bagel_exp/qwen21_lora/run4_simkai_v3_512_r16/lora_step_00600.safetensors")
    ap.add_argument("--image", default="/root/Test/UniHIR/examples/FS_12_159_2.jpg")
    ap.add_argument("--ledger", default="/root/bagel_exp/qwen21_lora/hybrid_v4_iter/hybrid_v4_pass1_ledger.json")
    ap.add_argument("--data-root", default="/root/bagel_exp/stele_degradation_sim/stele_sim_v3_simkai_sw1_128k")
    ap.add_argument("--out-dir", default="/root/bagel_exp/qwen21_compress/p1_r1_v1")
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-r1", action="store_true")
    ap.add_argument("--skip-v1", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    real_cases, syn_cases = _load_test_cases(args.image, args.ledger, args.data_root)
    all_cases = real_cases[:8] + syn_cases  # 8 heaviest real + 6 synthetic val = 14 cases
    print(f"Loaded {len(real_cases[:8])} real + {len(syn_cases)} syn = {len(all_cases)} fixed cases", flush=True)

    # Load encoder pipeline once
    pipe_enc = QwenImage21Pipeline.from_pretrained(args.model_dir, transformer=None, dtype=torch.bfloat16)
    pipe_enc.vae.to(device).eval()

    # Check Qwen3-VL vision / DeepStack interface explicitly
    te_m = pipe_enc.text_encoder.model
    vis_m = getattr(te_m, "visual", None)
    deepstack_attr = getattr(getattr(pipe_enc.text_encoder.config, "vision_config", None), "deepstack_visual_indexes", None)
    print(f"TE class={type(pipe_enc.text_encoder).__name__} visual={type(vis_m).__name__} deepstack={deepstack_attr}", flush=True)

    results = {"te_info": {"class": type(pipe_enc.text_encoder).__name__, "visual": type(vis_m).__name__, "deepstack": deepstack_attr}}

    # === R1a: VAE round-trip ===
    r_sizes = [512, 384, 320, 256, 192, 128]
    print("\n=== R1a: VAE round-trip ===", flush=True)
    rt_metrics = {}
    rt_imgs_syn = [[] for _ in syn_cases]
    rt_notes_syn = [[] for _ in syn_cases]
    rt_imgs_real = [[] for _ in real_cases[:8]]
    for sz in r_sizes:
        syn_in = [_make_crop_and_prompt(c, sz)[0] for c in syn_cases]
        real_in = [_make_crop_and_prompt(c, sz)[0] for c in real_cases[:8]]
        # Encode clean synthetic GT for VAE sharpness check
        syn_cln = [c["cln_im"].resize((sz, sz), Image.Resampling.BILINEAR).convert("RGBA") for c in syn_cases]
        lats_c, lh, lw = encode_vae_batch(pipe_enc, syn_cln, device, torch.bfloat16)
        dec_c = _decode_lats(pipe_enc.vae, list(lats_c), lh, lw, device)
        psnrs = []
        for i, c in enumerate(syn_cases):
            ps, l1 = _psnr_l1(dec_c[i], c["cln_im"], sz=256)
            psnrs.append(ps)
            rt_imgs_syn[i].append(dec_c[i])
            rt_notes_syn[i].append(f"{ps:.1f}dB")
        lats_r, lhr, lwr = encode_vae_batch(pipe_enc, real_in, device, torch.bfloat16)
        dec_r = _decode_lats(pipe_enc.vae, list(lats_r), lhr, lwr, device)
        rpsnrs = []
        for i, c in enumerate(real_cases[:8]):
            ps, _ = _psnr_l1(dec_r[i], real_in[i], sz=256)
            rpsnrs.append(ps)
            rt_imgs_real[i].append(dec_r[i])
        rt_metrics[str(sz)] = {"lh_lw": [lh, lw], "n_tok": lh * lw, "syn_cln_psnr": round(float(np.mean(psnrs)), 2), "real_psnr": round(float(np.mean(rpsnrs)), 2)}
        print(f"  VAE RT {sz:3d}: lat={lh:2d}x{lw:2d} (tok={lh*lw:4d}) | syn_cln={rt_metrics[str(sz)]['syn_cln_psnr']:.2f}dB | real={rt_metrics[str(sz)]['real_psnr']:.2f}dB", flush=True)
    results["vae_roundtrip"] = rt_metrics
    _save_grid(out_dir / "r1a_vae_roundtrip_syn.jpg", [f"{c['id']}\n{c['char']}" for c in syn_cases], [f"{s} ({rt_metrics[str(s)]['n_tok']}t)" for s in r_sizes], rt_imgs_syn, rt_notes_syn, tile=160, title="R1a: VAE Round-Trip on Clean Synthetic GT")
    _save_grid(out_dir / "r1a_vae_roundtrip_real.jpg", [f"{c['id']}\n{c['char']}" for c in real_cases[:8]], [f"{s}" for s in r_sizes], rt_imgs_real, None, tile=144, title="R1a: VAE Round-Trip on Real FS_12_159_2 Heavy Slots")

    # Prepare cached VAE + VL encodings BEFORE loading transformer so VRAM stays super clean!
    r_configs = [
        ("R0_512_512", 512, 512),
        ("R1_384_384", 384, 384),
        ("R2_320_320", 320, 320),
        ("R3_256_256", 256, 256),
        ("R4_384_256", 384, 256),
    ]
    r_enc = {}
    if not args.skip_r1:
        print("\n=== Encoding VAE latents for R1 ===", flush=True)
        for name, csz, osz in r_configs:
            pairs = [_make_crop_and_prompt(c, csz) for c in all_cases]
            imgs = [p[0] for p in pairs]
            prompts = [p[1] for p in pairs]
            lats, lhc, lwc = encode_vae_batch(pipe_enc, imgs, device, torch.bfloat16)
            r_enc[name] = {"csz": csz, "osz": osz, "imgs": imgs, "prompts": prompts, "cond_lats": list(lats), "lhc": lhc, "lwc": lwc, "lho": osz // 16, "lwo": osz // 16}

    # Quantize TE LLM and encode ALL VL conditions for R1 + V1 in one pass!
    pipe_enc.vae.to("cpu")
    torch.cuda.empty_cache()
    n_q = quantize_qwen3vl_llm(pipe_enc.text_encoder)
    pipe_enc.text_encoder.to(device).eval()
    print(f"\nQuantized {n_q} Qwen3-VL LLM layers; encoding VL conditions...", flush=True)

    if not args.skip_r1:
        for name, d in r_enc.items():
            t0 = time.perf_counter()
            vls = []
            for i in range(0, len(d["prompts"]), 2):
                vls.extend(encode_vl_batch(pipe_enc, d["prompts"][i : i + 2], d["imgs"][i : i + 2], device))
            d["vl_outs"] = vls
            d["vl_enc_s"] = round(time.perf_counter() - t0, 2)
            d["vl_seq_len"] = int(vls[0][0].shape[0])
            d["vl_img_tok"] = int(vls[0][1].sum().item())
            print(f"  VL {name}: seq={d['vl_seq_len']} img_tok={d['vl_img_tok']} ({d['vl_enc_s']}s for {len(vls)})", flush=True)

    v_enc = {}
    cf_enc = {}
    if not args.skip_v1:
        print("\n=== Encoding V1 Vision Ablation (512/512, identical DiT latent!) ===", flush=True)
        pairs_512 = [_make_crop_and_prompt(c, 512) for c in all_cases]
        imgs_512 = [p[0] for p in pairs_512]
        prompts_512 = [p[1] for p in pairs_512]
        gray_512 = [Image.new("RGBA", (512, 512), (128, 128, 128, 255)) for _ in imgs_512]
        wrong_512 = imgs_512[1:] + imgs_512[:1]
        low_128 = [im.resize((128, 128), Image.Resampling.BILINEAR).resize((512, 512), Image.Resampling.BILINEAR) for im in imgs_512]

        for vn, vim in (("V0_orig", imgs_512), ("V1_gray128", gray_512), ("V2_wrong_img", wrong_512), ("V3_low128_vis", low_128)):
            vls = []
            for i in range(0, len(prompts_512), 2):
                vls.extend(encode_vl_batch(pipe_enc, prompts_512[i : i + 2], vim[i : i + 2], device))
            v_enc[vn] = {"vl_outs": vls, "seq_len": int(vls[0][0].shape[0]), "img_tok": int(vls[0][1].sum().item())}
            print(f"  {vn}: seq={v_enc[vn]['seq_len']} img_tok={v_enc[vn]['img_tok']}", flush=True)

        v4_vls = []
        for i in range(0, len(prompts_512), 2):
            vv, vinfo = _encode_vl_skip_visual(pipe_enc, prompts_512[i : i + 2], imgs_512[i : i + 2], device, placeholder_mode="zero")
            v4_vls.extend(vv)
        v_enc["V4_skip_vit_zero"] = {"vl_outs": v4_vls, "seq_len": vinfo["seq_len"], "img_tok": vinfo["n_img_tok"], "vis_calls": vinfo["vis_calls"]}
        print(f"  V4_skip_vit_zero: seq={vinfo['seq_len']} img_tok={vinfo['n_img_tok']} vis_calls={vinfo['vis_calls']} (TRUE SKIP!)", flush=True)

        # Counterfactual on C22_R02 (index 0, heavy damaged `身`) -> target chars `身, 華, 空, 眾`
        cf_chars = ["身", "華", "空", "眾"]
        cf_base_im = imgs_512[0]
        cf_prompts = [prompts_512[0].replace(f"「{all_cases[0]['char']}」", f"「{ch}」") for ch in cf_chars]
        cf_v0 = encode_vl_batch(pipe_enc, cf_prompts, [cf_base_im] * len(cf_chars), device)
        cf_v4, _ = _encode_vl_skip_visual(pipe_enc, cf_prompts, [cf_base_im] * len(cf_chars), device)
        cf_enc = {"chars": cf_chars, "V0": cf_v0, "V4": cf_v4, "im": cf_base_im}

    del pipe_enc
    gc.collect()
    torch.cuda.empty_cache()

    # Save 512 cond_lats once if skip_r1
    vae_512_lats = r_enc["R0_512_512"]["cond_lats"] if "R0_512_512" in r_enc else None
    if vae_512_lats is None:
        vae_tmp = AutoencoderKLQwenImage21.from_pretrained(args.model_dir, subfolder="vae", dtype=torch.bfloat16).to(device).eval()
        pipe_tmp = QwenImage21Pipeline.from_pretrained(args.model_dir, transformer=None, text_encoder=None, dtype=torch.bfloat16)
        pipe_tmp.vae = vae_tmp
        lats_t, _, _ = encode_vae_batch(pipe_tmp, [_make_crop_and_prompt(c, 512)[0] for c in all_cases], device, torch.bfloat16)
        vae_512_lats = list(lats_t)
        del vae_tmp, pipe_tmp
        torch.cuda.empty_cache()

    # === Phase 2: Transformer resident 8-step Turbo inference ===
    print("\n=== Loading Transformer + run4 LoRA (BF16 on free 24GB GPU 3!) ===", flush=True)
    transformer = QwenImage21Transformer2DModel.from_pretrained(args.model_dir, subfolder="transformer", dtype=torch.bfloat16)
    n_app = apply_lora_to_bf16_transformer(transformer, Path(args.lora_path), alpha=args.alpha, scale_mult=1.0)
    # Use BF16 on 24GB GPU 3 if fits (13.3GB weights!), else INT8
    free_b, _ = torch.cuda.mem_get_info(0)
    use_int8 = free_b < 16.0 * 1024**3
    if use_int8:
        maybe_quantize_transformer_int8(transformer, device)
    transformer.to(device).eval()
    print(f"Merged {n_app} LoRA layers | use_int8={use_int8}", flush=True)

    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model_dir, subfolder="scheduler")
    mi = json.loads((Path(args.model_dir) / "model_index.json").read_text(encoding="utf-8"))
    sigmas = list(mi.get("sample_sigmas") or [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568])

    r_out_lats = {}
    r_metrics = {}
    if not args.skip_r1:
        print("\n=== R1b: Full 8-step Resolution Sweep ===", flush=True)
        for name, d in r_enc.items():
            try:
                lats, tm = _run_dit_batch(transformer, scheduler, sigmas, d["cond_lats"], d["lhc"], d["lwc"], d["vl_outs"], d["lho"], d["lwo"], device, seed=args.seed)
                r_out_lats[name] = (lats, d["lho"], d["lwo"])
                r_metrics[name] = {**tm, "csz": d["csz"], "osz": d["osz"], "vl_seq_len": d["vl_seq_len"], "vl_img_tok": d["vl_img_tok"], "vl_enc_s": d["vl_enc_s"]}
                print(f"  {name:11s}: tok={tm['n_tok_cond']:4d}/{tm['n_tok_out']:4d} | {tm['steady_s_per_slot']:.3f}s/slot | est_117={tm['est_117_dit_s']:5.1f}s | VRAM={tm['peak_vram_gb']:.2f}GB", flush=True)
            except Exception as e:
                r_metrics[name] = {"error": f"{type(e).__name__}: {e}"}
                print(f"  {name:11s}: FAILED -> {type(e).__name__}: {e}", flush=True)

    v_out_lats = {}
    v_metrics = {}
    cf_out_lats = {}
    if not args.skip_v1:
        print("\n=== V1: Vision-Branch Ablation (512/512, identical DiT latent!) ===", flush=True)
        for vn, vd in v_enc.items():
            try:
                lats, tm = _run_dit_batch(transformer, scheduler, sigmas, vae_512_lats, 32, 32, vd["vl_outs"], 32, 32, device, seed=args.seed)
                v_out_lats[vn] = lats
                v_metrics[vn] = {**tm, "seq_len": vd["seq_len"], "img_tok": vd["img_tok"]}
                print(f"  {vn:18s}: seq={vd['seq_len']} img_tok={vd['img_tok']} | {tm['steady_s_per_slot']:.3f}s/slot", flush=True)
            except Exception as e:
                v_metrics[vn] = {"error": f"{type(e).__name__}: {e}"}
                print(f"  {vn:18s}: FAILED -> {type(e).__name__}: {e}", flush=True)
        # Counterfactuals
        for tag in ("V0", "V4"):
            lats_cf, _ = _run_dit_batch(transformer, scheduler, sigmas, [vae_512_lats[0]] * len(cf_enc["chars"]), 32, 32, cf_enc[tag], 32, 32, device, seed=args.seed)
            cf_out_lats[tag] = lats_cf

    del transformer
    gc.collect()
    torch.cuda.empty_cache()

    # === Phase 3: Decode & Build Visual Comparison Grids ===
    vae = AutoencoderKLQwenImage21.from_pretrained(args.model_dir, subfolder="vae", dtype=torch.bfloat16).to(device).eval()

    if r_out_lats:
        ok_names = list(r_out_lats.keys())
        real_rows = [[] for _ in range(8)]
        real_cols = ["RAW"] + ok_names
        syn_rows = [[] for _ in syn_cases]
        syn_notes = [[] for _ in syn_cases]
        syn_cols = ["Damaged"] + ok_names + ["Clean GT"]
        for i in range(8):
            real_rows[i].append(_make_crop_and_prompt(all_cases[i], 256)[0].convert("L"))
        for i, c in enumerate(syn_cases):
            syn_rows[i].append(c["dam_im"].convert("L"))
            syn_notes[i].append("input")
        for name in ok_names:
            lats, lho, lwo = r_out_lats[name]
            decs = _decode_lats(vae, lats, lho, lwo, device)
            for i in range(8):
                real_rows[i].append(decs[i])
            psnrs = []
            for i, c in enumerate(syn_cases):
                ps, _ = _psnr_l1(decs[8 + i], c["cln_im"], sz=256)
                psnrs.append(ps)
                syn_rows[i].append(decs[8 + i])
                syn_notes[i].append(f"{ps:.2f}dB")
            r_metrics[name]["syn_mean_psnr_256"] = round(float(np.mean(psnrs)), 2)
        for i, c in enumerate(syn_cases):
            syn_rows[i].append(c["cln_im"].convert("L"))
            syn_notes[i].append("GT")
        _save_grid(out_dir / "r1b_real_top8_res_sweep.jpg", [f"{c['id']}\n{c['char']}" for c in all_cases[:8]], real_cols, real_rows, None, tile=160, title="Track R1b: Real FS_12_159_2 Top-8 Heavy Slots — Resolution Sweep (8-step zero-shot)")
        _save_grid(out_dir / "r1b_syn_res_sweep.jpg", [f"{c['id']}\n{c['char']}{'' if c['seen'] else '*'}" for c in syn_cases], syn_cols, syn_rows, syn_notes, tile=160, title="Track R1b: Synthetic Val (6 glyphs) — Resolution Sweep (8-step zero-shot, PSNR @256)")
        results["track_r1"] = r_metrics

    if v_out_lats:
        vnames = list(v_out_lats.keys())
        v0_decs = _decode_lats(vae, v_out_lats["V0_orig"], 32, 32, device)
        real_vrows = [[_make_crop_and_prompt(all_cases[i], 256)[0].convert("L")] for i in range(8)]
        syn_vrows = [[c["dam_im"].convert("L")] for c in syn_cases]
        syn_vnotes = [["input"] for _ in syn_cases]
        for vn in vnames:
            decs = v0_decs if vn == "V0_orig" else _decode_lats(vae, v_out_lats[vn], 32, 32, device)
            for i in range(8):
                real_vrows[i].append(decs[i])
            ps_gt, l1_v0 = [], []
            for i, c in enumerate(syn_cases):
                ps, _ = _psnr_l1(decs[8 + i], c["cln_im"], sz=256)
                _, d0 = _psnr_l1(decs[8 + i], v0_decs[8 + i], sz=256)
                ps_gt.append(ps); l1_v0.append(d0)
                syn_vrows[i].append(decs[8 + i])
                syn_vnotes[i].append(f"{ps:.2f}dB")
            v_metrics[vn]["syn_mean_psnr_256"] = round(float(np.mean(ps_gt)), 2)
            v_metrics[vn]["syn_l1_vs_v0"] = round(float(np.mean(l1_v0)), 4)
            # Real L1 vs V0
            rl1 = [_psnr_l1(decs[i], v0_decs[i], sz=256)[1] for i in range(8)]
            v_metrics[vn]["real_l1_vs_v0"] = round(float(np.mean(rl1)), 4)
        for i, c in enumerate(syn_cases):
            syn_vrows[i].append(c["cln_im"].convert("L"))
            syn_vnotes[i].append("GT")
        _save_grid(out_dir / "v1_real_top8_vision_ablation.jpg", [f"{c['id']}\n{c['char']}" for c in all_cases[:8]], ["RAW"] + vnames, real_vrows, None, tile=160, title="Track V1: Real FS_12_159_2 Top-8 — TE Vision Branch Ablation (identical DiT latent)")
        _save_grid(out_dir / "v1_syn_vision_ablation.jpg", [f"{c['id']}\n{c['char']}{'' if c['seen'] else '*'}" for c in syn_cases], ["Damaged"] + vnames + ["GT"], syn_vrows, syn_vnotes, tile=160, title="Track V1: Synthetic Val — TE Vision Branch Ablation (identical DiT latent)")

        # Counterfactual sheet
        cf_v0_d = _decode_lats(vae, cf_out_lats["V0"], 32, 32, device)
        cf_v4_d = _decode_lats(vae, cf_out_lats["V4"], 32, 32, device)
        _save_grid(
            out_dir / "v1_counterfactual_C22_R02.jpg",
            ["V0 orig TE", "V4 skip ViT"],
            [f"target={ch}" for ch in cf_enc["chars"]],
            [cf_v0_d, cf_v4_d],
            None, tile=176,
            title="Track V1 Counterfactual: Same Heavy Damaged C22_R02 ('身') -> Different Target Characters",
        )
        results["track_v1"] = v_metrics

    (out_dir / "p1_metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== P1_ALL_DONE ===")
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
