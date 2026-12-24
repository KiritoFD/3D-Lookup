"""Drop-in replacement test: swap ONLY Qwen-Image-2.1 with InternVL-U 13K LoRA (4.3B, BF16, 20-step)
on the exact saved FS_12_159_2.jpg ledger (119 slots) using the exact same crop/composite pipeline.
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
from PIL import Image, ImageDraw, ImageFont

from internvlu import InternVLUPipeline
from benchmarks.stele_joint_eval.degradation_sim.internvlu_lora_utils import (
    apply_lora_to_bf16_model,
    enable_fast_sdpa_for_decoder,
    enable_vlm_sdpa_if_needed,
)
from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import (
    build_stele_prompt,
)
from benchmarks.stele_joint_eval.degradation_sim.qwen21_pipeline_restore import (
    composite_outputs,
    crop_with_pad,
    estimate_damage_meta,
)
from benchmarks.stele_joint_eval.repair_boxes import apply_image_policy


def _load_font(sz: int):
    for p in ("/root/Test/UniHIR/font/KaiXinSongA.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="/root/Test/UniHIR/examples/FS_12_159_2.jpg")
    ap.add_argument("--ledger", default="/root/bagel_exp/qwen21_lora/hybrid_v4_iter/hybrid_v4_pass1_ledger.json")
    ap.add_argument("--model-dir", default="/root/models/InternVL-U")
    ap.add_argument("--lora-path", default="/root/bagel_exp/internvlu_lora/run1_vaecache_onlinevlm_r64_24k/lora_step_13000.safetensors")
    ap.add_argument("--qwen-nb", default="/root/bagel_exp/qwen21_lora/hybrid_v4_iter/pass1_hybrid_nb.png")
    ap.add_argument("--s1-nb", default="/root/bagel_exp/std_unet/fs159_s1_22k_dropin/s1_s068_nb.png")
    ap.add_argument("--m4-stele", default="/root/Test/results/demo_jobs/97bec79166/M4_stele.png")
    ap.add_argument("--out-dir", default="/root/bagel_exp/internvlu_lora/fs159_internvlu_13k_dropin")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--fov-scale", type=float, default=3.2)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--all-cfg", type=float, default=4.5)
    ap.add_argument("--part-cfg", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-slots", type=int, default=0)
    ap.add_argument("--top-k-heavy", action="store_true", help="Process heaviest slots first for quick early look")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slot_dir = out_dir / "slots"
    slot_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    raw_rgb = Image.open(args.image).convert("RGB")
    raw_gray = np.asarray(raw_rgb.convert("L"), dtype=np.uint8)
    H, W = raw_gray.shape

    ledger = json.loads(Path(args.ledger).read_text(encoding="utf-8"))
    apply_image_policy(ledger, raw_gray)
    slots = []
    for s in ledger.get("slots", []):
        if s.get("disposition") != "submit":
            continue
        ch = (s.get("recovered_character") or "").strip()
        bb = s.get("glyph_bbox") or s.get("bbox")
        if len(ch) != 1 or not bb or len(bb) != 4:
            continue
        slots.append({
            "cell_id": s["cell_id"],
            "target_bbox": [round(v) for v in bb],
            "edit_bbox": s["edit_bbox"],
            "damage_bin": s["damage_bin"],
            "white_fraction": s["white_fraction"],
            "crop_side": s["crop_side"],
            "char": ch,
        })
    if args.top_k_heavy:
        slots.sort(key=lambda x: (-x["white_fraction"], x["cell_id"]))
    if args.max_slots > 0:
        slots = slots[:args.max_slots]
    print(f"Loaded {len(slots)} submit slots (size={args.size}, steps={args.steps}, cfg=({args.all_cfg},{args.part_cfg}))", flush=True)

    t_ld0 = time.perf_counter()
    pipe = InternVLUPipeline.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16)
    enable_vlm_sdpa_if_needed(pipe)
    enable_fast_sdpa_for_decoder(pipe.generation_decoder.decoder)
    n_merged = apply_lora_to_bf16_model(pipe.generation_decoder.decoder, args.lora_path, alpha=None, scale_mult=1.0)
    pipe.to(device)
    t_load = time.perf_counter() - t_ld0
    print(f"Loaded InternVL-U + merged {n_merged} LoRA layers in {t_load:.2f}s", flush=True)

    crops_info = []
    restored = []
    t_inf0 = time.perf_counter()
    for i, s in enumerate(slots):
        t_s0 = time.perf_counter()
        im_rgba, cinfo, cbox = crop_with_pad(raw_gray, s["target_bbox"], scale=args.fov_scale, size=args.size, crop_side=s["crop_side"])
        crops_info.append(cinfo)
        dam_rgb = im_rgba.convert("RGB")
        meta = estimate_damage_meta(s["damage_bin"], s["white_fraction"], s["char"], cbox, args.size)
        prompt = build_stele_prompt(meta, is_train=False)
        out_p = slot_dir / f"{i:03d}_{s['cell_id']}.png"
        if out_p.exists():
            rim = Image.open(out_p).convert("RGB")
        else:
            with torch.no_grad():
                rim = pipe(
                    prompt=prompt,
                    image=dam_rgb,
                    generation_mode="image",
                    height=args.size,
                    width=args.size,
                    num_inference_steps=args.steps,
                    all_cfg_scale=args.all_cfg,
                    part_cfg_scale=args.part_cfg,
                    generator=torch.Generator(device=device).manual_seed(args.seed + i),
                ).images[0]
            rim.save(out_p)
        restored.append(rim)
        dt = time.perf_counter() - t_s0
        if i in (0, 1, 4, 9) or (i + 1) % 10 == 0 or (i + 1) == len(slots):
            el = time.perf_counter() - t_inf0
            rate = (i + 1) / max(1e-6, el)
            eta_s = (len(slots) - i - 1) / max(1e-6, rate)
            print(f"[{i+1:3d}/{len(slots)}] {s['cell_id']} {s['char']} {s['damage_bin']:6s} w={s['white_fraction']:.2f} | slot={dt:.2f}s avg={1/rate:.2f}s ETA={eta_s:.0f}s", flush=True)

    t_inf = time.perf_counter() - t_inf0
    t_comp0 = time.perf_counter()
    out_box, out_nb = composite_outputs(raw_gray, slots, crops_info, restored, box_pad=4, box_feather=6.0)
    t_comp = time.perf_counter() - t_comp0

    Image.fromarray(out_box, mode="L").convert("RGB").save(out_dir / "fs159_internvlu_box.png")
    Image.fromarray(out_nb, mode="L").convert("RGB").save(out_dir / "fs159_internvlu_nb.png")

    # Build top-16 severe slots comparison: RAW | S1 22K | InternVL-U 13K | Qwen2.1 Pass1
    order = sorted(range(len(slots)), key=lambda i: (-slots[i]["white_fraction"], slots[i]["cell_id"]))[:16]
    s1_arr = np.asarray(Image.open(args.s1_nb).convert("L"), dtype=np.uint8)
    qw_arr = np.asarray(Image.open(args.qwen_nb).convert("L"), dtype=np.uint8)
    m4_im = Image.open(args.m4_stele).convert("L").resize((W, H), Image.Resampling.LANCZOS)

    sz = 144
    cs = Image.new("RGB", (sz * 4, len(order) * (sz + 18) + 28), (14, 17, 23))
    cd = ImageDraw.Draw(cs)
    ft = _load_font(12)
    for ci, lbl in enumerate(("RAW", "S1 22K (0.47s)", "InternVL-U 13K", "Qwen2.1 Pass1")):
        cd.text((ci * sz + 4, 6), lbl, fill=(245, 200, 100), font=ft)
    for ri, idx in enumerate(order):
        s = slots[idx]
        bb = s["target_bbox"]
        bw, bh = max(1.0, bb[2] - bb[0]), max(1.0, bb[3] - bb[1])
        cside = max(48, int(round(max(bw, bh) / 0.68)))
        if cside % 2 == 1:
            cside += 1
        y = 28 + ri * (sz + 18)
        for ci, src in enumerate((raw_gray, s1_arr, out_nb, qw_arr)):
            im_c, _, _ = crop_with_pad(src, bb, scale=3.2, size=sz, crop_side=cside)
            cs.paste(im_c.convert("L").convert("RGB"), (ci * sz, y))
        cd.text((4, y + sz + 2), f"{s['cell_id']} {s['char']} {s['damage_bin']} w={s['white_fraction']:.2f}", fill=(220, 225, 235), font=ft)
    cs.save(out_dir / "fs159_top16_4way.jpg", quality=93)

    # Zoomed damaged left regions
    regions = [
        ("left_bot_C24_C29", (50, 360, 560, 990)),
        ("left_top_C20_C28", (100, 30, 680, 460)),
    ]
    cols = [
        ("RAW", raw_rgb.convert("L").convert("RGB")),
        ("S1 22K (0.47s)", Image.fromarray(s1_arr, mode="L").convert("RGB")),
        (f"InternVL-U 13K ({t_inf:.1f}s)", Image.fromarray(out_nb, mode="L").convert("RGB")),
        ("Qwen2.1 Pass1 (390.2s)", Image.fromarray(qw_arr, mode="L").convert("RGB")),
    ]
    zw, zh = 360, 400
    zp = Image.new("RGB", (zw * len(cols), (zh + 26) * len(regions)), (14, 17, 23))
    zd = ImageDraw.Draw(zp)
    for ri, (rn, bx) in enumerate(regions):
        y0 = ri * (zh + 26)
        for ci, (cn, im) in enumerate(cols):
            x0 = ci * zw
            zd.text((x0 + 6, y0 + 5), f"{rn} | {cn}", fill=(245, 200, 100), font=ft)
            zp.paste(im.crop(bx).resize((zw, zh), Image.Resampling.LANCZOS), (x0, y0 + 26))
    zp.save(out_dir / "fs159_zoom_4way.jpg", quality=93)

    # Full 4-way
    tw, th = 1000, int(round(1000 * H / W))
    fg = Image.new("RGB", (tw * 2, (th + 28) * 2), (14, 17, 23))
    fd = ImageDraw.Draw(fg)
    ft_h = _load_font(15)
    for i, (lbl, im) in enumerate([
        ("RAW FS_12_159_2", raw_rgb.convert("L").convert("RGB")),
        (f"InternVL-U 13K LoRA nb ({t_inf:.1f}s for {len(slots)} slots)", Image.fromarray(out_nb, mode="L").convert("RGB")),
        ("Qwen-Image-2.1 Pass1 nb (390.2s for 119 slots)", Image.fromarray(qw_arr, mode="L").convert("RGB")),
        ("Online M4_stele", m4_im.convert("RGB")),
    ]):
        px, py = (i % 2) * tw, (i // 2) * (th + 28)
        fd.text((px + 8, py + 6), lbl, fill=(245, 200, 100), font=ft_h)
        fg.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (px, py + 28))
    fg.save(out_dir / "fs159_full_4way.jpg", quality=92)

    meta = {
        "image": args.image,
        "ledger": args.ledger,
        "lora_path": args.lora_path,
        "n_slots": len(slots),
        "steps": args.steps,
        "cfg": [args.all_cfg, args.part_cfg],
        "model_load_s": round(t_load, 2),
        "infer_total_s": round(t_inf, 2),
        "s_per_slot": round(t_inf / max(1, len(slots)), 2),
        "composite_s": round(t_comp, 3),
        "e2e_no_load_s": round(t_inf + t_comp, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ALL_DONE:", json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
