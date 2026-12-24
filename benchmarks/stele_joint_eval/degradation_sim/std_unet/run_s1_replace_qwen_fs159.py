"""Drop-in replacement test: swap ONLY Qwen-Image-2.1 with fixed-center S1 22K (36.54M, 1-step)
on the exact saved FS_12_159_2.jpg ledger (119 slots) using the exact same crop/composite pipeline.

Tests two crop modes on GPU 3 (both take ~1-2 seconds!):
  - Mode A (`policy_fov`): exact same `fov_scale=3.2` / `severe crop_side` as `qwen21_pipeline_restore.py`
  - Mode B (`scale_068`): tight crop `side = max(bw, bh) / 0.68` matching S1's exact training glyph ratio
Also checks `edit_bbox` neighborhood blend vs strict box-only feather blend (`target_bbox + 4px`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/Test")
sys.path.insert(0, "/root/bagel_exp/qimg-pkgs")

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from benchmarks.stele_joint_eval.degradation_sim.qwen21_pipeline_restore import (
    composite_outputs,
    crop_with_pad,
)
from benchmarks.stele_joint_eval.degradation_sim.std_unet.dataset import (
    STD_VAL_FONT,
    _available_std_fonts,
    build_bbox_mask,
    render_std_canonical,
)
from benchmarks.stele_joint_eval.degradation_sim.std_unet.model import build_std_unet
from benchmarks.stele_joint_eval.repair_boxes import apply_image_policy


def _load_font(sz: int):
    for p in ("/root/Test/UniHIR/font/KaiXinSongA.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, sz)
            except Exception:
                pass
    return ImageFont.load_default()


@torch.no_grad()
def run_mode(
    name: str,
    model: torch.nn.Module,
    device: torch.device,
    raw_gray: np.ndarray,
    slots: list[dict],
    font_name: str,
    font_path: str,
    fb_fonts: list[tuple[str, str]],
    size: int = 128,
    fov_scale: float = 3.2,
    fixed_glyph_ratio: float = 0.0,
    batch_size: int = 32,
):
    t_prep0 = time.perf_counter()
    crops_info = []
    dams = []
    stds = []
    bmasks = []
    for s in slots:
        bb = s["target_bbox"]
        bw, bh = max(1.0, bb[2] - bb[0]), max(1.0, bb[3] - bb[1])
        if fixed_glyph_ratio > 0:
            cside = max(48, int(round(max(bw, bh) / fixed_glyph_ratio)))
            if cside % 2 == 1:
                cside += 1
        else:
            cside = s["crop_side"]
        im_pil, cinfo, cbox = crop_with_pad(raw_gray, bb, scale=fov_scale, size=size, crop_side=cside)
        crops_info.append(cinfo)
        dam = np.asarray(im_pil.convert("L"), dtype=np.float32) / 255.0
        std = render_std_canonical(s["char"], size, font_name, font_path, fb_fonts, shift_x=0.0, shift_y=0.0, scale=1.0, stroke_w=0)
        bm = build_bbox_mask(cbox, size)
        dams.append(dam)
        stds.append(std)
        bmasks.append(bm)
    t_prep = time.perf_counter() - t_prep0

    dam_t = torch.from_numpy(np.stack(dams)[:, None]).to(device)
    std_t = torch.from_numpy(np.stack(stds)[:, None]).to(device)
    bm_t = torch.from_numpy(np.stack(bmasks)[:, None]).to(device)

    # Warmup once
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _ = model(torch.cat([dam_t[:1], std_t[:1], bm_t[:1]], dim=1))
    torch.cuda.synchronize()

    # Measure batched forward
    t_gpu0 = time.perf_counter()
    preds = []
    for i in range(0, len(slots), batch_size):
        inp = torch.cat([dam_t[i : i + batch_size], std_t[i : i + batch_size], bm_t[i : i + batch_size]], dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            delta = model(inp)
        p = (dam_t[i : i + batch_size] + delta.float()).clamp(0.0, 1.0)
        preds.append(p)
    torch.cuda.synchronize()
    t_gpu_batched = time.perf_counter() - t_gpu0
    preds_np = torch.cat(preds, dim=0)[:, 0].cpu().numpy()

    # Measure bs=1 sequential forward (fair latency reference)
    torch.cuda.synchronize()
    t_bs1_0 = time.perf_counter()
    for i in range(len(slots)):
        inp1 = torch.cat([dam_t[i : i + 1], std_t[i : i + 1], bm_t[i : i + 1]], dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _ = model(inp1)
    torch.cuda.synchronize()
    t_gpu_bs1 = time.perf_counter() - t_bs1_0

    t_comp0 = time.perf_counter()
    restored_imgs = [Image.fromarray((np.clip(preds_np[i], 0, 1) * 255.0 + 0.5).astype(np.uint8), mode="L") for i in range(len(slots))]
    if fixed_glyph_ratio > 0:
        # For tight crops, clamp edit_bbox inside the crop window cleanly
        slots_comp = []
        for s, (gx1, gy1, gx2, gy2, _side) in zip(slots, crops_info):
            sc = dict(s)
            eb = s["edit_bbox"]
            sc["edit_bbox"] = [max(0, gx1, eb[0]), max(0, gy1, eb[1]), min(raw_gray.shape[1], gx2, eb[2]), min(raw_gray.shape[0], gy2, eb[3])]
            slots_comp.append(sc)
    else:
        slots_comp = slots
    out_box, out_nb = composite_outputs(raw_gray, slots_comp, crops_info, restored_imgs, box_pad=4, box_feather=6.0)
    t_comp = time.perf_counter() - t_comp0

    timing = {
        "mode": name,
        "n_slots": len(slots),
        "prep_s": round(t_prep, 3),
        "gpu_batched_s": round(t_gpu_batched, 3),
        "gpu_bs1_total_s": round(t_gpu_bs1, 3),
        "gpu_bs1_ms_per_slot": round(t_gpu_bs1 / max(1, len(slots)) * 1000.0, 2),
        "composite_s": round(t_comp, 3),
        "e2e_batched_s": round(t_prep + t_gpu_batched + t_comp, 3),
        "e2e_bs1_s": round(t_prep + t_gpu_bs1 + t_comp, 3),
    }
    print(f"[{name}] {json.dumps(timing)}", flush=True)
    return out_box, out_nb, timing, dams, stds, preds_np, crops_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="/root/Test/UniHIR/examples/FS_12_159_2.jpg")
    ap.add_argument("--ledger", default="/root/bagel_exp/qwen21_lora/hybrid_v4_iter/hybrid_v4_pass1_ledger.json")
    ap.add_argument("--ckpt", default="/root/bagel_exp/std_unet/exp128_b80_fixedcenter_22k/s1/ckpt_step_22000.pt")
    ap.add_argument("--qwen-nb", default="/root/bagel_exp/qwen21_lora/hybrid_v4_iter/pass1_hybrid_nb.png")
    ap.add_argument("--m4-stele", default="/root/Test/results/demo_jobs/97bec79166/M4_stele.png")
    ap.add_argument("--out-dir", default="/root/bagel_exp/std_unet/fs159_s1_22k_dropin")
    ap.add_argument("--size", type=int, default=128)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    raw_rgb = Image.open(args.image).convert("RGB")
    raw_gray = np.asarray(raw_rgb.convert("L"), dtype=np.uint8)
    H, W = raw_gray.shape
    p10, p50, p90 = [float(x) for x in np.percentile(raw_gray, [10, 50, 90])]
    print(f"Image {args.image}: {W}x{H} gray p10={p10:.1f} p50={p50:.1f} p90={p90:.1f}", flush=True)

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
    bins = {}
    for s in slots:
        bins[s["damage_bin"]] = bins.get(s["damage_bin"], 0) + 1
    print(f"Loaded {len(slots)} submit slots, bins={bins}", flush=True)

    # Load S1 22K checkpoint
    t_ld0 = time.perf_counter()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {})
    base_ch = int(ck_args.get("base_channels", 80))
    cmult = tuple(int(x) for x in str(ck_args.get("channel_mult", "1,2,4,4")).split(","))
    model = build_std_unet("s1", base_channels=base_ch, channel_mult=cmult).to(device).eval()
    model.load_state_dict(ck["model"])
    t_load = time.perf_counter() - t_ld0
    print(f"Loaded S1 ckpt step={ck.get('step')} params={ck.get('params_m', 0):.2f}M in {t_load:.2f}s", flush=True)

    val_fonts = _available_std_fonts((STD_VAL_FONT,))
    fb_fonts = _available_std_fonts(("KaiXinSongA", "TH-Tshyn-P0"))
    fn, fp = val_fonts[0]

    # Mode A: exact policy_fov (same crops as Qwen-Image)
    a_box, a_nb, a_t, a_dams, a_stds, a_preds, a_info = run_mode(
        "policy_fov", model, device, raw_gray, slots, fn, fp, fb_fonts, size=args.size, fov_scale=3.2, fixed_glyph_ratio=0.0, batch_size=32
    )
    # Mode B: scale_068 (exact glyph ratio match to S1's training distribution!)
    b_box, b_nb, b_t, b_dams, b_stds, b_preds, b_info = run_mode(
        "scale_068", model, device, raw_gray, slots, fn, fp, fb_fonts, size=args.size, fov_scale=3.2, fixed_glyph_ratio=0.68, batch_size=32
    )

    Image.fromarray(a_box, mode="L").convert("RGB").save(out_dir / "s1_policy_box.png")
    Image.fromarray(a_nb, mode="L").convert("RGB").save(out_dir / "s1_policy_nb.png")
    Image.fromarray(b_box, mode="L").convert("RGB").save(out_dir / "s1_s068_box.png")
    Image.fromarray(b_nb, mode="L").convert("RGB").save(out_dir / "s1_s068_nb.png")

    # Save 16-slot contact sheet (heaviest damage first)
    order = sorted(range(len(slots)), key=lambda i: (-slots[i]["white_fraction"], slots[i]["cell_id"]))[:16]
    qwen_im = Image.open(args.qwen_nb).convert("L")
    qwen_arr = np.asarray(qwen_im, dtype=np.uint8)
    m4_im = Image.open(args.m4_stele).convert("L").resize((W, H), Image.Resampling.LANCZOS)

    sz = 128
    # Columns: RAW(0.68) | STD | S1(policy) | S1(0.68) | Qwen2.1(nb)
    cs = Image.new("RGB", (sz * 5, len(order) * (sz + 18) + 28), (14, 17, 23))
    cd = ImageDraw.Draw(cs)
    ft = _load_font(12)
    for ci, lbl in enumerate(("RAW", "STD (center)", "S1 policy_fov", "S1 scale_068", "Qwen2.1 Pass1")):
        cd.text((ci * sz + 4, 6), lbl, fill=(245, 200, 100), font=ft)
    for ri, idx in enumerate(order):
        s = slots[idx]
        y = 28 + ri * (sz + 18)
        q_crop, _, _ = crop_with_pad(qwen_arr, s["target_bbox"], scale=3.2, size=sz, crop_side=b_info[idx][4])
        a_crop, _, _ = crop_with_pad(a_nb, s["target_bbox"], scale=3.2, size=sz, crop_side=b_info[idx][4])
        tiles = [
            b_dams[idx],
            b_stds[idx],
            np.asarray(a_crop.convert("L"), dtype=np.float32) / 255.0,
            b_preds[idx],
            np.asarray(q_crop.convert("L"), dtype=np.float32) / 255.0,
        ]
        for ci, arr in enumerate(tiles):
            im = Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8), mode="L").convert("RGB")
            cs.paste(im, (ci * sz, y))
        cd.text((4, y + sz + 2), f"{s['cell_id']} {s['char']} {s['damage_bin']} w={s['white_fraction']:.2f}", fill=(220, 225, 235), font=ft)
    cs.save(out_dir / "fs159_slots_top16_compare.jpg", quality=93)

    # Full 4-way comparison
    tw, th = 1000, int(round(1000 * H / W))
    fg = Image.new("RGB", (tw * 2, (th + 28) * 2), (14, 17, 23))
    fd = ImageDraw.Draw(fg)
    ft_h = _load_font(15)
    panels = [
        ("RAW FS_12_159_2", raw_rgb.convert("L").convert("RGB")),
        (f"S1 22K scale_068 nb ({b_t['e2e_batched_s']:.2f}s batched / {b_t['e2e_bs1_s']:.2f}s bs=1)", Image.fromarray(b_nb, mode="L").convert("RGB")),
        ("Qwen-Image-2.1 Pass1 nb (390.2s for 119 slots)", qwen_im.convert("RGB")),
        ("Online M4_stele", m4_im.convert("RGB")),
    ]
    for i, (lbl, im) in enumerate(panels):
        px, py = (i % 2) * tw, (i // 2) * (th + 28)
        fd.text((px + 8, py + 6), lbl, fill=(245, 200, 100), font=ft_h)
        fg.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (px, py + 28))
    fg.save(out_dir / "fs159_compare_full_4way.jpg", quality=92)

    # Zoomed damaged left region (C20-C29)
    regions = [
        ("left_bot_C24_C29", (50, 360, 560, 990)),
        ("left_top_C20_C28", (100, 30, 680, 460)),
    ]
    cols = [
        ("RAW", raw_rgb.convert("L").convert("RGB")),
        ("S1 policy_fov nb", Image.fromarray(a_nb, mode="L").convert("RGB")),
        ("S1 scale_068 nb", Image.fromarray(b_nb, mode="L").convert("RGB")),
        ("S1 scale_068 box", Image.fromarray(b_box, mode="L").convert("RGB")),
        ("Qwen2.1 Pass1 nb", qwen_im.convert("RGB")),
    ]
    zw, zh = 330, 370
    zp = Image.new("RGB", (zw * len(cols), (zh + 26) * len(regions)), (14, 17, 23))
    zd = ImageDraw.Draw(zp)
    for ri, (rn, bx) in enumerate(regions):
        y0 = ri * (zh + 26)
        for ci, (cn, im) in enumerate(cols):
            x0 = ci * zw
            zd.text((x0 + 6, y0 + 5), f"{rn} | {cn}", fill=(245, 200, 100), font=ft)
            zp.paste(im.crop(bx).resize((zw, zh), Image.Resampling.LANCZOS), (x0, y0 + 26))
    zp.save(out_dir / "fs159_compare_zoom.jpg", quality=93)

    meta = {
        "image": args.image,
        "ledger": args.ledger,
        "ckpt": args.ckpt,
        "n_slots": len(slots),
        "bins": bins,
        "model_load_s": round(t_load, 3),
        "policy_fov": a_t,
        "scale_068": b_t,
        "qwen21_baseline_s": 390.2,
        "speedup_e2e_batched": round(390.2 / max(0.01, b_t["e2e_batched_s"]), 1),
        "speedup_e2e_bs1": round(390.2 / max(0.01, b_t["e2e_bs1_s"]), 1),
        "speedup_gpu_only_batched": round(390.2 / max(0.01, b_t["gpu_batched_s"]), 1),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ALL_DONE:", json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
