"""Drop-in replacement test for StdAlignUNet v2 (simkai sw=1 fixed-center STD + CrossAttn2d)
on the exact saved FS_12_159_2.jpg ledger (119 slots) vs S1 v1, InternVL-U 13K, and Qwen-Image-2.1.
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
from benchmarks.stele_joint_eval.degradation_sim.std_unet.dataset_v2 import (
    build_bbox_mask,
    render_std_simkai_sw1_center,
)
from benchmarks.stele_joint_eval.degradation_sim.std_unet.model_v2 import StdAlignUNet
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
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="/root/Test/UniHIR/examples/FS_12_159_2.jpg")
    ap.add_argument("--ledger", default="/root/bagel_exp/qwen21_lora/hybrid_v4_iter/hybrid_v4_pass1_ledger.json")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--qwen-nb", default="/root/bagel_exp/qwen21_lora/hybrid_v4_iter/pass1_hybrid_nb.png")
    ap.add_argument("--ivu-nb", default="/root/bagel_exp/internvlu_lora/fs159_internvlu_13k_dropin/fs159_internvlu_nb.png")
    ap.add_argument("--s1-nb", default="/root/bagel_exp/std_unet/fs159_s1_22k_dropin/s1_s068_nb.png")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--glyph-ratio", type=float, default=0.68)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    size = args.size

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

    t_ld0 = time.perf_counter()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ca = ck.get("args", {})
    cmult = tuple(int(x) for x in str(ca.get("channel_mult", "1,2,4,4")).split(","))
    model = StdAlignUNet(
        in_channels=2, out_channels=1,
        base_channels=int(ca.get("base_channels", 80)),
        channel_mult=cmult,
        std_base_channels=int(ca.get("std_base_channels", 48)),
        xattn_levels=(2, 3),
    ).to(device).eval()
    model.load_state_dict(ck["model"])
    t_load = time.perf_counter() - t_ld0

    t_p0 = time.perf_counter()
    crops_info, dams, stds, bmasks = [], [], [], []
    for s in slots:
        bb = s["target_bbox"]
        bw, bh = max(1.0, bb[2] - bb[0]), max(1.0, bb[3] - bb[1])
        cside = max(48, int(round(max(bw, bh) / args.glyph_ratio)))
        if cside % 2 == 1:
            cside += 1
        im_pil, cinfo, cbox = crop_with_pad(raw_gray, bb, scale=3.2, size=size, crop_side=cside)
        crops_info.append(cinfo)
        dams.append(np.asarray(im_pil.convert("L"), dtype=np.float32) / 255.0)
        stds.append(render_std_simkai_sw1_center(s["char"], size, stroke_w=1))
        bmasks.append(build_bbox_mask(cbox, size))
    t_prep = time.perf_counter() - t_p0

    dam_t = torch.from_numpy(np.stack(dams)[:, None]).to(device)
    std_t = torch.from_numpy(np.stack(stds)[:, None]).to(device)
    bm_t = torch.from_numpy(np.stack(bmasks)[:, None]).to(device)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        _ = model(torch.cat([dam_t[:1], bm_t[:1]], dim=1), std_t[:1])
    torch.cuda.synchronize()

    t_g0 = time.perf_counter()
    preds, preds_wrong = [], []
    std_wrong = std_t.roll(1, dims=0)
    for i in range(0, len(slots), args.batch_size):
        inp = torch.cat([dam_t[i : i + args.batch_size], bm_t[i : i + args.batch_size]], dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = (dam_t[i : i + args.batch_size] + model(inp, std_t[i : i + args.batch_size]).float()).clamp(0, 1)
        preds.append(p)
    torch.cuda.synchronize()
    t_gpu = time.perf_counter() - t_g0
    preds_np = torch.cat(preds, dim=0)[:, 0].cpu().numpy()

    # Causal check directly on the real 16 heaviest slots!
    order = sorted(range(len(slots)), key=lambda i: (-slots[i]["white_fraction"], slots[i]["cell_id"]))[:16]
    idx_t = torch.tensor(order, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pw = (dam_t[idx_t] + model(torch.cat([dam_t[idx_t], bm_t[idx_t]], dim=1), std_wrong[idx_t]).float()).clamp(0, 1)
        pok = (dam_t[idx_t] + model(torch.cat([dam_t[idx_t], bm_t[idx_t]], dim=1), std_t[idx_t]).float()).clamp(0, 1)
    real_causal_l1 = float((pok - pw).abs().mean().item())

    t_c0 = time.perf_counter()
    slots_comp = []
    for s, (gx1, gy1, gx2, gy2, _side) in zip(slots, crops_info):
        sc = dict(s)
        eb = s["edit_bbox"]
        sc["edit_bbox"] = [max(0, gx1, eb[0]), max(0, gy1, eb[1]), min(W, gx2, eb[2]), min(H, gy2, eb[3])]
        slots_comp.append(sc)
    rims = [Image.fromarray((np.clip(preds_np[i], 0, 1) * 255.0 + 0.5).astype(np.uint8), mode="L") for i in range(len(slots))]
    out_box, out_nb = composite_outputs(raw_gray, slots_comp, crops_info, rims, box_pad=4, box_feather=6.0)
    t_comp = time.perf_counter() - t_c0

    Image.fromarray(out_box, mode="L").convert("RGB").save(out_dir / "v2_box.png")
    Image.fromarray(out_nb, mode="L").convert("RGB").save(out_dir / "v2_nb.png")

    s1_arr = np.asarray(Image.open(args.s1_nb).convert("L"), dtype=np.uint8)
    ivu_arr = np.asarray(Image.open(args.ivu_nb).convert("L"), dtype=np.uint8)
    qw_arr = np.asarray(Image.open(args.qwen_nb).convert("L"), dtype=np.uint8)

    # Top-16 6-way contact sheet: RAW | STD(simkai sw=1) | S1 v1 | v2 Align | InternVL-U | Qwen2.1
    sz = 136
    ft = _load_font(12)
    cs = Image.new("RGB", (sz * 6, len(order) * (sz + 18) + 28), (14, 17, 23))
    cd = ImageDraw.Draw(cs)
    for ci, lbl in enumerate(("RAW", "STD(simkai sw1)", "S1 v1 (0.47s)", f"v2 s={ck.get('step')}", "InternVL-U 13K", "Qwen2.1 Pass1")):
        cd.text((ci * sz + 4, 6), lbl, fill=(245, 200, 100), font=ft)
    for ri, idx in enumerate(order):
        s = slots[idx]
        bb = s["target_bbox"]
        cside = crops_info[idx][4]
        y = 28 + ri * (sz + 18)
        im_q, _, _ = crop_with_pad(qw_arr, bb, scale=3.2, size=sz, crop_side=cside)
        im_i, _, _ = crop_with_pad(ivu_arr, bb, scale=3.2, size=sz, crop_side=cside)
        im_1, _, _ = crop_with_pad(s1_arr, bb, scale=3.2, size=sz, crop_side=cside)
        tiles = [
            dams[idx],
            stds[idx],
            np.asarray(im_1.convert("L"), dtype=np.float32) / 255.0,
            preds_np[idx],
            np.asarray(im_i.convert("L"), dtype=np.float32) / 255.0,
            np.asarray(im_q.convert("L"), dtype=np.float32) / 255.0,
        ]
        for ci, arr in enumerate(tiles):
            im = Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8), mode="L").convert("RGB")
            cs.paste(im.resize((sz, sz), Image.Resampling.BILINEAR), (ci * sz, y))
        cd.text((4, y + sz + 2), f"{s['cell_id']} {s['char']} {s['damage_bin']} w={s['white_fraction']:.2f}", fill=(220, 225, 235), font=ft)
    cs.save(out_dir / "fs159_top16_6way.jpg", quality=93)

    # Zoomed damaged left regions
    regions = [("left_bot_C24_C29", (50, 360, 560, 990)), ("left_top_C20_C28", (100, 30, 680, 460))]
    cols = [
        ("RAW", raw_rgb.convert("L").convert("RGB")),
        ("S1 v1 (0.47s)", Image.fromarray(s1_arr, mode="L").convert("RGB")),
        (f"v2 s={ck.get('step')} ({t_prep+t_gpu+t_comp:.2f}s)", Image.fromarray(out_nb, mode="L").convert("RGB")),
        ("InternVL-U 13K (520s)", Image.fromarray(ivu_arr, mode="L").convert("RGB")),
        ("Qwen2.1 Pass1 (390s)", Image.fromarray(qw_arr, mode="L").convert("RGB")),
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
    zp.save(out_dir / "fs159_zoom_5way.jpg", quality=93)

    meta = {
        "ckpt": args.ckpt, "step": ck.get("step"), "params_m": round(float(ck.get("params_m", 0)), 2),
        "n_slots": len(slots), "model_load_s": round(t_load, 3),
        "prep_s": round(t_prep, 3), "gpu_batched_s": round(t_gpu, 3), "composite_s": round(t_comp, 3),
        "e2e_batched_s": round(t_prep + t_gpu + t_comp, 3),
        "real_top16_causal_l1_ok_vs_wrong": round(real_causal_l1, 5),
        "speedup_vs_qwen21": round(390.2 / max(0.01, t_prep + t_gpu + t_comp), 1),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("ALL_DONE:", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
