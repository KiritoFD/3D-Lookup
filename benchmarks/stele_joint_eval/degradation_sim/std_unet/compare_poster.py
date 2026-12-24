"""Build unified S0 vs S1 vs S2 vs B0 (InternVL-U 13K) comparison poster & metrics."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

POSTER_IDS = ["val_000002", "val_000004", "val_000012", "val_000008", "val_000013", "val_000000"]


def _load_font(sz: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/root/Test/UniHIR/font/KaiXinSongA.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def _load_gray(p: Path, size: int) -> np.ndarray:
    im = Image.open(p).convert("L")
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def _psnr_l1(pred: np.ndarray, tgt: np.ndarray) -> tuple[float, float]:
    l1 = float(np.abs(pred - tgt).mean())
    mse = float(((pred - tgt) ** 2).mean())
    psnr = 99.0 if mse < 1e-10 else float(-10.0 * math.log10(mse))
    return l1, psnr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", default="/root/bagel_exp/std_unet/exp128_b80_4k")
    ap.add_argument("--b0-dir", default="/root/bagel_exp/internvlu_lora/run1_vaecache_onlinevlm_r64_24k/poster_13k")
    ap.add_argument("--step", type=int, default=4000)
    ap.add_argument("--eval-size", type=int, default=128)
    ap.add_argument("--out-prefix", default="/root/bagel_exp/std_unet/exp128_b80_4k/compare_s0_s1_s2_b0")
    ap.add_argument("--modes", default="s0,s1,s2")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir)
    b0_dir = Path(args.b0_dir)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    sz_ev = int(args.eval_size)

    # Read metadata from s1/eval_00000 or first available mode
    meta_src = None
    for m in modes:
        cand = exp_dir / m / "eval_00000" / "metrics.json"
        if cand.exists():
            meta_src = json.loads(cand.read_text(encoding="utf-8"))
            break
    if meta_src is None:
        raise FileNotFoundError("No eval_00000/metrics.json found")
    by_id = {r["sample_id"]: r for r in meta_src["poster_per_sample"]}

    b0_meta_p = b0_dir / "poster_metrics.json"
    b0_meta = json.loads(b0_meta_p.read_text(encoding="utf-8")) if b0_meta_p.exists() else {}

    # Columns: damaged | STD | modes... | B0 (InternVL-U 13K) | clean GT
    col_defs = [("damaged", "Damaged"), ("std", "STD (canon center)")]
    for m in modes:
        lbl = {
            "s0": f"S0 Blind ({args.step})",
            "s1": f"S1 +STD 1-step ({args.step})",
            "s2": f"S2 +STD FM16 ({args.step})",
        }.get(m, f"{m.upper()} ({args.step})")
        col_defs.append((m, lbl))
    col_defs.append(("b0", "B0 InternVL-U (13K)"))
    col_defs.append(("clean", "Clean GT (simkai)"))

    tile = 224
    pad = 8
    top_h = 84
    row_lbl_h = 26
    left_w = 132
    W = left_w + len(col_defs) * (tile + pad) + pad
    H = top_h + len(POSTER_IDS) * (tile + row_lbl_h + pad) + 46

    canvas = Image.new("RGB", (W, H), (14, 17, 23))
    dr = ImageDraw.Draw(canvas)
    ft_title = _load_font(22)
    ft_sub = _load_font(13)
    ft_hdr = _load_font(14)
    ft_cell = _load_font(12)

    dr.text((16, 14), f"TE-Free Canonical-STD Pixel U-Net (exp128, b=80, step {args.step}) vs InternVL-U 4.3B (B0, 13K)", fill=(245, 200, 100), font=ft_title)
    dr.text((16, 44), f"Metrics on aligned {sz_ev}x{sz_ev} grid. STD rendered strictly centered (NO bbox offset/scale leak); B0 downsampled from 512x512. Fixed 6 val glyphs (3 seen / 3 unseen*).", fill=(175, 185, 200), font=ft_sub)

    for ci, (_, lbl) in enumerate(col_defs):
        x = left_w + ci * (tile + pad) + pad
        dr.text((x + 4, 62), lbl, fill=(235, 238, 245), font=ft_hdr)

    summary = {"step": args.step, "eval_size": sz_ev, "models": {}, "per_sample": []}
    for key, _ in col_defs:
        if key in modes or key == "b0":
            summary["models"][key] = {"psnr": [], "l1": [], "seen_psnr": [], "unseen_psnr": []}

    ref_ev0 = exp_dir / (modes[0] if "s1" not in modes else "s1") / "eval_00000"

    for ri, sid in enumerate(POSTER_IDS):
        rmeta = by_id[sid]
        ch = rmeta.get("character", "?")
        dbin = rmeta.get("damage_bin", "")
        seen = int(rmeta.get("seen", 1))
        star = "" if seen else "*"
        y = top_h + ri * (tile + row_lbl_h + pad)

        dr.text((14, y + 66), f"{ch}{star}", fill=(245, 245, 250), font=_load_font(42))
        dr.text((14, y + 122), f"{sid}", fill=(165, 175, 190), font=ft_cell)
        dr.text((14, y + 140), f"{dbin} | {'seen' if seen else 'unseen'}", fill=(120, 205, 155) if seen else (245, 165, 110), font=ft_cell)

        dam_arr = _load_gray(ref_ev0 / f"{sid}_damaged.png", sz_ev)
        std_arr = _load_gray(ref_ev0 / f"{sid}_std.png", sz_ev)
        cln_arr = _load_gray(ref_ev0 / f"{sid}_clean.png", sz_ev)

        row_rec = {"sample_id": sid, "character": ch, "damage_bin": dbin, "seen": seen, "scores": {}}

        for ci, (key, _) in enumerate(col_defs):
            x = left_w + ci * (tile + pad) + pad
            arr = None
            note = ""
            if key == "damaged":
                arr = dam_arr
                l1, ps = _psnr_l1(dam_arr, cln_arr)
                note = f"{ps:.2f} dB | L1 {l1:.3f}"
            elif key == "std":
                arr = std_arr
                note = f"font: {rmeta.get('std_font', 'KaiXinSongA')}"
            elif key == "clean":
                arr = cln_arr
                note = "target GT"
            elif key == "b0":
                bp = b0_dir / f"{sid}_step_13000.png"
                if bp.exists():
                    arr = _load_gray(bp, sz_ev)
                    l1, ps = _psnr_l1(arr, cln_arr)
                    summary["models"][key]["psnr"].append(ps)
                    summary["models"][key]["l1"].append(l1)
                    summary["models"][key]["seen_psnr" if seen else "unseen_psnr"].append(ps)
                    row_rec["scores"][key] = {"psnr": round(ps, 2), "l1": round(l1, 4)}
                    note = f"{ps:.2f} dB | L1 {l1:.3f}"
                else:
                    note = "missing"
            else:
                mp = exp_dir / key / f"eval_{args.step:05d}" / f"{sid}.png"
                if mp.exists():
                    arr = _load_gray(mp, sz_ev)
                    l1, ps = _psnr_l1(arr, cln_arr)
                    summary["models"][key]["psnr"].append(ps)
                    summary["models"][key]["l1"].append(l1)
                    summary["models"][key]["seen_psnr" if seen else "unseen_psnr"].append(ps)
                    row_rec["scores"][key] = {"psnr": round(ps, 2), "l1": round(l1, 4)}
                    note = f"{ps:.2f} dB | L1 {l1:.3f}"
                else:
                    note = "missing"

            if arr is not None:
                im = Image.fromarray((np.clip(arr, 0, 1) * 255.0 + 0.5).astype(np.uint8), mode="L").convert("RGB")
                im = im.resize((tile, tile), Image.Resampling.NEAREST if sz_ev == 128 else Image.Resampling.BILINEAR)
                canvas.paste(im, (x, y))
            else:
                dr.rectangle([x, y, x + tile, y + tile], fill=(30, 34, 42))
            dr.text((x + 4, y + tile + 4), note, fill=(215, 222, 232), font=ft_cell)
        summary["per_sample"].append(row_rec)

    # Footer mean bar
    fy = H - 36
    parts = ["Mean (6 glyphs):"]
    for key, _ in col_defs:
        if key in summary["models"] and summary["models"][key]["psnr"]:
            d = summary["models"][key]
            d["mean_psnr"] = round(float(np.mean(d["psnr"])), 2)
            d["mean_l1"] = round(float(np.mean(d["l1"])), 4)
            d["mean_seen_psnr"] = round(float(np.mean(d["seen_psnr"])), 2) if d["seen_psnr"] else 0.0
            d["mean_unseen_psnr"] = round(float(np.mean(d["unseen_psnr"])), 2) if d["unseen_psnr"] else 0.0
            parts.append(f"{key.upper()}: {d['mean_psnr']:.2f} dB (L1 {d['mean_l1']:.4f}, S {d['mean_seen_psnr']:.2f} / U {d['mean_unseen_psnr']:.2f})")
            del d["psnr"], d["l1"], d["seen_psnr"], d["unseen_psnr"]
    dr.text((16, fy), "   |   ".join(parts), fill=(245, 200, 100), font=ft_hdr)

    out_png = Path(f"{args.out_prefix}.png")
    out_json = Path(f"{args.out_prefix}.json")
    canvas.save(out_png)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED {out_png} ({canvas.size[0]}x{canvas.size[1]})")
    print(json.dumps(summary["models"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
