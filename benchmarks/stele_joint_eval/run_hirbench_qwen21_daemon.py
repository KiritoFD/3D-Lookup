"""Stage 4 micro-batching Qwen-Image-2.1-Turbo LoRA daemon (GPU 0).

Infra optimization for 100-page throughput inside ~17.6 GiB free VRAM on GPU 0:
  - Loads VAE + INT8 Qwen3-VL + INT8 LoRA-merged Transformer ONCE into CPU RAM
    (4094 has >140 GiB available RAM!).
  - Processes ready pages (`<page>/stage3_done.json` without `stage4_done.json`)
    in micro-batches (`--batch-pages`, default 4):
      Phase 1a: VAE -> GPU 0 once, encode ALL slots in the batch -> CPU
      Phase 1b: Qwen3-VL -> GPU 0 once, encode ALL prompts in the batch -> CPU
      Phase 2:  INT8 Transformer -> GPU 0 once, denoise ALL slots -> CPU
      Phase 3:  VAE -> GPU 0 once, decode ALL latents -> CPU
  - Amortizes model-swap overhead across pages so GPU 0 stays near 100% compute!
  - Reads EXCLUSIVELY from `<page>/qwen_input/` so future generation models can
    drop in using the exact same handoff contract.

Outputs per page (`<page>/stage4_qwen_out/`):
  - raw_512/<cell_id>.png
  - boxes_only.png
  - nb_blend.png
  - overlay_compare.jpg (input | target_mask | boxes_only | nb_blend)
  - timings.json
  - <page>/stage4_done.json
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg21-pkgs")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from PIL import Image, ImageDraw

from benchmarks.stele_joint_eval.degradation_sim.qwen21_pipeline_restore import (
    composite_outputs,
    maybe_quantize_transformer_int8,
)


def _load_page_bundle(page_dir: Path, verified_root: Path | None = None) -> dict | None:
    qi = page_dir / "qwen_input" if verified_root is None else verified_root / page_dir.name
    if verified_root is not None:
        from benchmarks.stele_joint_eval.fphdr_handoff import check_page

        index = json.loads((verified_root / "index.json").read_text(encoding="utf-8"))
        row = next(r for r in index["pages"] if r["page_id"] == page_dir.name)
        if hashlib.sha256((qi / "page.json").read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Manifest checksum mismatch for {page_dir.name}")
        info = check_page(qi)
        if info["page_id"] != page_dir.name or info["n_slots"] != row["n_slots"]:
            raise ValueError("Page identity mismatch")
    meta_p = qi / "meta.json"
    cond_p = qi / "conditions.json"
    ci_p = qi / "crops_info.json"
    if not (meta_p.exists() and cond_p.exists() and ci_p.exists()):
        return None
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    conds = json.loads(cond_p.read_text(encoding="utf-8"))
    cinfo_list = json.loads(ci_p.read_text(encoding="utf-8"))
    if verified_root is not None and (len(conds) != info["n_slots"] or meta["page_id"] != page_dir.name):
        raise ValueError(f"Inconsistent conditions for {page_dir.name}")
    raw_rgb = Image.open(qi / meta["image_path"] if verified_root else meta["image_path"]).convert("RGB")
    raw_gray = np.asarray(raw_rgb.convert("L"), dtype=np.uint8)
    slots, crops_pil, crops_info, prompts = [], [], [], []
    for c, ci in zip(conds, cinfo_list, strict=True):
        if c["cell_id"] != ci["cell_id"]:
            raise ValueError("Mismatched crop ID")
        crop_im = Image.open(qi / c["crop_rel"]).convert("L").convert("RGBA")
        slots.append({
            "cell_id": c["cell_id"],
            "target_bbox": c["glyph_bbox"],
            "edit_bbox": c["edit_bbox"],
            "damage_bin": c["damage_bin"],
            "char": c["char"],
        })
        crops_pil.append(crop_im)
        crops_info.append((ci["gx1"], ci["gy1"], ci["gx2"], ci["gy2"], ci["side"]))
        prompts.append(c["prompt"])
    return {
        "page_dir": page_dir,
        "page_id": page_dir.name,
        "raw_rgb": raw_rgb,
        "raw_gray": raw_gray,
        "W": meta["width"],
        "H": meta["height"],
        "slots": slots,
        "crops_pil": crops_pil,
        "crops_info": crops_info,
        "prompts": prompts,
    }


def _save_page_outputs(bundle: dict, restored_512: list[Image.Image], timings: dict) -> dict:
    pdir = bundle["page_dir"]
    if len(restored_512) != len(bundle["slots"]) or any(
        im.size != crop.size for im, crop in zip(restored_512, bundle["crops_pil"], strict=True)
    ):
        raise ValueError(f"Incomplete or incorrectly sized restoration for {pdir.name}")
    out = pdir / "stage4_qwen_out"
    raw_dir = out / "raw_512"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for s, rim in zip(bundle["slots"], restored_512):
        rim.convert("L").save(raw_dir / f"{s['cell_id']}.png")

    raw_gray = bundle["raw_gray"]
    if bundle["slots"]:
        out_box, out_nb = composite_outputs(
            raw_gray, bundle["slots"], bundle["crops_info"], restored_512,
            box_pad=4, box_feather=6.0,
        )
    else:
        out_box = raw_gray.copy()
        out_nb = raw_gray.copy()

    box_im = Image.fromarray(out_box, mode="L").convert("RGB")
    nb_im = Image.fromarray(out_nb, mode="L").convert("RGB")
    box_im.save(out / "boxes_only.png")
    nb_im.save(out / "nb_blend.png")

    # 2x2 QA comparison image (input | target overlay | boxes_only | nb_blend)
    W, H = bundle["W"], bundle["H"]
    tw = min(1000, W)
    th = max(1, int(round(tw * H / W)))
    ov = bundle["raw_rgb"].copy()
    dr = ImageDraw.Draw(ov)
    for s in bundle["slots"]:
        col = (255, 165, 0) if s["damage_bin"] == "severe" else (60, 230, 120)
        dr.rectangle(s["target_bbox"], outline=col, width=2)
    grid = Image.new("RGB", (tw * 2, (th + 24) * 2), (18, 18, 18))
    gdr = ImageDraw.Draw(grid)
    panels = [
        (f"{bundle['page_id']} input ({len(bundle['slots'])} slots)", bundle["raw_rgb"]),
        ("targets (green=light/med, orange=severe)", ov),
        ("Qwen21 run4 boxes_only", box_im),
        ("Qwen21 run4 nb_blend", nb_im),
    ]
    for i, (lbl, im) in enumerate(panels):
        px, py = (i % 2) * tw, (i // 2) * (th + 24)
        gdr.text((px + 6, py + 4), lbl, fill=(255, 230, 120))
        grid.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (px, py + 24))
    grid.save(out / "overlay_compare.jpg", quality=88)

    for name in ("boxes_only.png", "nb_blend.png"):
        with Image.open(out / name) as image:
            if image.size != (W, H):
                raise ValueError(f"Output size mismatch for {pdir.name}/{name}")
            image.verify()

    (out / "timings.json").write_text(json.dumps(timings, ensure_ascii=False, indent=2), encoding="utf-8")
    row = {"page_id": bundle["page_id"], **timings}
    marker = pdir / "stage4_done.json"
    marker.with_suffix(".tmp").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    marker.with_suffix(".tmp").replace(marker)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("/root/bagel_exp/hirbench_pass1_runs/dgl_real_100"))
    ap.add_argument("--lora-path", default="/root/bagel_exp/qwen21_lora/run4_simkai_v3_512_r16/lora_step_00600.safetensors")
    ap.add_argument("--model-dir", default="/root/models/Qwen-Image-2.1-Turbo")
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--steps", type=int, choices=[8], default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--transformer-dtype", choices=("bf16", "int8"), default="int8",
                    help="Denoiser weights after merging LoRA. The VL encoder remains INT8.")
    ap.add_argument("--vae-bs", type=int, default=8)
    ap.add_argument("--vl-bs", type=int, default=4)
    ap.add_argument("--batch-pages", type=int, default=4, help="Pages to micro-batch per model swap")
    ap.add_argument("--batch-wait-s", type=float, default=15.0, help="Wait briefly to fill a micro-batch when watching")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--target-total", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verified-root", type=Path, help="Use only integrity-checked portable image inputs")
    args = ap.parse_args()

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
    )

    device = torch.device("cuda:0")
    out_root = args.out_root
    pages_root = out_root / "pages"
    summary_p = out_root / "stage4_summary.jsonl"
    progress_p = out_root / "stage4_progress.json"

    t_load = time.perf_counter()
    print("[S4] Loading VAE + INT8 Qwen3-VL encoder into CPU RAM...", flush=True)
    pipe_enc = QwenImage21Pipeline.from_pretrained(args.model_dir, transformer=None, dtype=torch.bfloat16)
    n_q = quantize_qwen3vl_llm(pipe_enc.text_encoder)
    print(f"[S4] Qwen3-VL quantized ({n_q} layers). Loading Transformer + LoRA ({args.lora_path})...", flush=True)

    transformer = QwenImage21Transformer2DModel.from_pretrained(
        args.model_dir, subfolder="transformer", dtype=torch.bfloat16
    )
    n_app = apply_lora_to_bf16_transformer(transformer, Path(args.lora_path), alpha=args.alpha, scale_mult=1.0)
    n_tq = 0
    if args.transformer_dtype == "int8":
        n_tq = maybe_quantize_transformer_int8(transformer, torch.device("cpu"))
    else:
        transformer.to(dtype=torch.bfloat16)
        if any(p.dtype != torch.bfloat16 for p in transformer.parameters() if p.is_floating_point()):
            raise RuntimeError("unexpected mixed denoiser weights")
    precision = {"transformer_dtype": args.transformer_dtype, "vl_encoder_dtype": "int8",
                 "vae_dtype": "bf16", "steps": args.steps, "seed": args.seed}
    print(f"[S4] precision={precision}", flush=True)
    transformer.eval()
    print(f"[S4] Transformer ready on CPU (LoRA={n_app}, INT8={n_tq}) in {time.perf_counter()-t_load:.1f}s", flush=True)

    vae_dec: AutoencoderKLQwenImage21 = pipe_enc.vae
    vae_dec.eval()
    lat_mean = torch.tensor(vae_dec.config.latents_mean, device=device, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    lat_std = torch.tensor(vae_dec.config.latents_std, device=device, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)

    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model_dir, subfolder="scheduler")
    mi = json.loads((Path(args.model_dir) / "model_index.json").read_text(encoding="utf-8"))
    sigmas = list(mi.get("sample_sigmas") or [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568])
    kv_cache_cls = QwenImage21Pipeline.__call__.__globals__.get("QwenImage21KVCache")
    cache_enabled = (kv_cache_cls is not None) and bool(getattr(transformer.config, "causal_condition", False))
    num_blocks = len(transformer.transformer_blocks)
    print(f"[S4] Daemon ready! cache_enabled={cache_enabled}, blocks={num_blocks}, steps={len(sigmas)}, batch_pages={args.batch_pages}", flush=True)

    n_run = 0
    total_slots = 0
    t_all = time.perf_counter()
    errors = []

    def pending():
        if args.verified_root:
            index = args.verified_root / "index.json"
            if not index.exists():
                return []
            entries = json.loads(index.read_text(encoding="utf-8"))["pages"]
            dirs = [pages_root / entry["page_id"] for entry in entries]
        else:
            dirs = sorted(p.parent for p in pages_root.glob("*/stage3_done.json"))
        return [p for p in dirs if not (p / "stage4_done.json").exists()]

    while True:
        if (out_root / "stop_render_after_batch").exists():
            print("[S4] Stopping at batch boundary", flush=True)
            return
        ready = pending()
        done_total = len(list(pages_root.glob("*/stage4_done.json")))
        if not ready:
            if args.limit > 0 and n_run >= args.limit:
                break
            if (not args.watch) or done_total >= args.target_total:
                print(f"[S4] Finished: done_total={done_total}/{args.target_total}, run={n_run}", flush=True)
                break
            time.sleep(8.0)
            continue

        # If watching and fewer than batch_pages ready (and not near end), wait briefly to batch efficiently
        if args.watch and len(ready) < args.batch_pages and args.limit == 0 and (done_total + len(ready) < args.target_total):
            t_w = time.perf_counter()
            while len(ready) < args.batch_pages and time.perf_counter() - t_w < args.batch_wait_s:
                time.sleep(3.0)
                ready = pending()

        if args.limit > 0:
            take = min(args.batch_pages, max(0, args.limit - n_run))
            batch_dirs = ready[:take]
        else:
            batch_dirs = ready[:args.batch_pages]
        if not batch_dirs:
            break

        bundles = []
        for pdir in batch_dirs:
            try:
                b = _load_page_bundle(pdir, args.verified_root)
                if b is None:
                    raise ValueError("missing qwen_input files")
                if not b["slots"]:
                    row = _save_page_outputs(b, [], {**precision, "n_slots": 0, "encode_s": 0.0, "denoise_s": 0.0, "decode_s": 0.0, "total_s": 0.0, "s_per_slot": 0.0})
                    with summary_p.open("a", encoding="utf-8") as sf:
                        sf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_run += 1
                else:
                    bundles.append(b)
            except Exception as e:
                errors.append({"page_id": pdir.name, "error": repr(e)})
                print(f"[S4 ERR load] {pdir.name}: {e!r}", flush=True)
                if args.verified_root:
                    raise

        if not bundles:
            continue

        all_crops = [im for b in bundles for im in b["crops_pil"]]
        all_prompts = [pr for b in bundles for pr in b["prompts"]]
        counts = [len(b["slots"]) for b in bundles]
        n_b_slots = len(all_crops)
        print(f"[S4 batch] {[b['page_id'] for b in bundles]} -> {n_b_slots} slots total", flush=True)

        try:
            torch.cuda.reset_peak_memory_stats(device)
            # Phase 1a: VAE encode
            t1 = time.perf_counter()
            pipe_enc.vae.to(device)
            cond_lats = []
            lh = lw = None
            with torch.no_grad():
                for i in range(0, n_b_slots, args.vae_bs):
                    lats, lh, lw = encode_vae_batch(pipe_enc, all_crops[i:i + args.vae_bs], device, torch.bfloat16)
                    cond_lats.extend([x.cpu() for x in lats])
            pipe_enc.vae.to("cpu")
            torch.cuda.empty_cache()

            # Phase 1b: Qwen3-VL encode
            pipe_enc.text_encoder.to(device)
            vl_outs = []
            with torch.no_grad():
                for i in range(0, n_b_slots, args.vl_bs):
                    outs = encode_vl_batch(pipe_enc, all_prompts[i:i + args.vl_bs], all_crops[i:i + args.vl_bs], device)
                    vl_outs.extend([(pe.cpu(), ipm.cpu()) for pe, ipm in outs])
            pipe_enc.text_encoder.to("cpu")
            torch.cuda.empty_cache()
            enc_s = time.perf_counter() - t1

            # Phase 2: Transformer denoise
            t2 = time.perf_counter()
            transformer.to(device)
            print(f"[S4] denoiser on GPU: {next(transformer.parameters()).dtype}, "
                  f"{torch.cuda.memory_allocated(device)/2**30:.2f} GiB allocated", flush=True)
            n_tok = cond_lats[0].shape[0]
            c_dim = cond_lats[0].shape[1]
            img_shapes = [[(1, lh, lw), (1, lh, lw)]]
            out_lats = []
            with torch.no_grad():
                for idx, (clat, (pe, ipm)) in enumerate(zip(cond_lats, vl_outs, strict=True)):
                    scheduler.set_timesteps(sigmas=sigmas, device=device)
                    timesteps = scheduler.timesteps
                    gen = torch.Generator(device=device).manual_seed(args.seed)
                    latents = torch.randn((1, n_tok, c_dim), generator=gen, device=device, dtype=torch.bfloat16)
                    in_lat = clat.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                    pe_d = pe.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                    pem_d = torch.ones((1, pe.shape[0]), device=device, dtype=torch.bool)
                    img_mask = torch.cat([
                        ipm.unsqueeze(0).to(device=device, dtype=torch.bool),
                        torch.ones((1, n_tok // 4), device=device, dtype=torch.bool),
                    ], dim=1)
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
                    if (idx + 1) % 30 == 0 or (idx + 1) == n_b_slots:
                        dt = time.perf_counter() - t2
                        print(f"  [S4 denoise] {idx+1}/{n_b_slots} ({dt/(idx+1):.2f}s/slot)", flush=True)
            transformer.to("cpu")
            torch.cuda.empty_cache()
            den_s = time.perf_counter() - t2

            # Phase 3: VAE decode
            t3 = time.perf_counter()
            vae_dec.to(device)
            restored_all = []
            with torch.no_grad():
                for i in range(0, n_b_slots, args.vae_bs):
                    batch = torch.stack(out_lats[i:i + args.vae_bs], dim=0).to(device=device, dtype=torch.bfloat16)
                    B = batch.shape[0]
                    lat_5d = batch.transpose(1, 2).view(B, c_dim, 1, lh, lw)
                    lat_5d = lat_5d * lat_std + lat_mean
                    dec = vae_dec.decode(lat_5d, return_dict=False)[0][:, :, 0]
                    dec_rgb = (dec[:, :3].float().clamp(-1.0, 1.0) * 0.5 + 0.5)
                    dec_u8 = (dec_rgb.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                    for j in range(B):
                        restored_all.append(Image.fromarray(dec_u8[j], mode="RGB").convert("L"))
            vae_dec.to("cpu")
            torch.cuda.empty_cache()
            dec_s = time.perf_counter() - t3

            # Split & save per page
            off = 0
            b_tot = enc_s + den_s + dec_s
            for b, cnt in zip(bundles, counts):
                frac = cnt / max(1, n_b_slots)
                timings = {
                    **precision,
                    "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20),
                    "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20),
                    "n_slots": cnt,
                    "batch_pages": len(bundles),
                    "encode_s": round(enc_s * frac, 2),
                    "denoise_s": round(den_s * frac, 2),
                    "decode_s": round(dec_s * frac, 2),
                    "total_s": round(b_tot * frac, 2),
                    "s_per_slot": round((b_tot * frac) / max(1, cnt), 2),
                }
                row = _save_page_outputs(b, restored_all[off:off + cnt], timings)
                off += cnt
                with summary_p.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_run += 1
                total_slots += cnt
                done_total = len(list(pages_root.glob("*/stage4_done.json")))
                elapsed = time.perf_counter() - t_all
                print(
                    f"[S4 {done_total}/{args.target_total}] {b['page_id']} slots={cnt} "
                    f"tot={timings['total_s']}s ({timings['s_per_slot']}s/slot) "
                    f"batch_wall={b_tot:.1f}s",
                    flush=True,
                )
            progress_p.write_text(json.dumps({
                **precision,
                "done_total": done_total,
                "target_total": args.target_total,
                "done_this_run": n_run,
                "total_slots": total_slots,
                "errors": len(errors),
                "elapsed_s": round(time.perf_counter() - t_all, 1),
                "avg_s_per_slot": round((time.perf_counter() - t_all) / max(1, total_slots), 2),
                "last_batch": [b["page_id"] for b in bundles],
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            gc.collect()
        except Exception as e:
            for b in bundles:
                errors.append({"page_id": b["page_id"], "error": repr(e)})
                with (out_root / "stage4_errors.jsonl").open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps({"page_id": b["page_id"], "error": repr(e), "ts": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
            print(f"[S4 ERR batch] {e!r}", flush=True)
            if args.verified_root:
                raise
            for mod in (pipe_enc.vae, pipe_enc.text_encoder, transformer):
                try:
                    mod.to("cpu")
                except Exception:
                    pass
            gc.collect()
            torch.cuda.empty_cache()

    print(f"ALL_STAGE4_DONE: run={n_run} slots={total_slots} errors={len(errors)} elapsed={(time.perf_counter()-t_all)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
