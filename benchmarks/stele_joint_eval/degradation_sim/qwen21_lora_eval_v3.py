"""Stage 3 (V3): Fixed eval for Qwen-Image-2.1-Turbo LoRA.

CRITICAL FIX: Always passes `output_resolution=size` explicitly to `QwenImage21Pipeline`
so condition image resolution matches training & target resolution (prevents the 16x
1024-cond vs 256-tgt mismatch bug that smeared real steles in V2 eval!).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg21-pkgs")
sys.path.insert(0, "/root/Test")

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from diffusers import QwenImage21Pipeline

from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import (
    apply_lora_to_bf16_transformer,
    build_stele_prompt,
)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-8:
        return 45.0
    return 10.0 * math.log10(1.0 / mse)


def lap_var(u8: np.ndarray) -> float:
    return float(cv2.Laplacian(u8, cv2.CV_32F).var())


def run_cases(pipe: QwenImage21Pipeline, cases: list[dict], size: int, steps: int = 8,
              seed: int = 42) -> list[Image.Image]:
    outs = []
    for c in cases:
        gen = torch.Generator(device="cuda:0").manual_seed(seed)
        im = pipe(
            prompt=c["prompt"],
            image=[c["image"]],
            width=size,
            height=size,
            output_resolution=size,  # CRITICAL: keep cond resolution matched!
            num_inference_steps=steps,
            generator=gen,
        ).images[0]
        outs.append(im.convert("L"))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora-path", required=True)
    ap.add_argument("--data-root", default="/root/bagel_exp/stele_degradation_sim/stele_sim_v3_32k")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-dir", default="/root/models/Qwen-Image-2.1-Turbo")
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--scale-mult", type=float, default=1.0)
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)
    size = args.size

    va_rows = [json.loads(l) for l in open(data_root / "index_val.jsonl", encoding="utf-8") if l.strip()]
    nat = [r for r in va_rows if int(r.get("resolution", 0)) == 256]
    pool = nat if len(nat) >= 20 else va_rows
    picked = []
    used = set()
    for target in [("none",), ("light", "C"), ("light", "D"), ("medium", "B"),
                   ("medium", "C"), ("medium", "A"), ("severe", "C"), ("severe", "A")]:
        for r in pool:
            if r["sample_id"] in used:
                continue
            if len(target) == 1 and r.get("damage_bin") == target[0]:
                picked.append(r); used.add(r["sample_id"]); break
            if len(target) == 2 and r.get("damage_bin") == target[0] and r.get("condition_scenario") == target[1]:
                picked.append(r); used.add(r["sample_id"]); break

    val_cases = []
    for r in picked:
        d = data_root / "samples" / r["split"] / r["sample_id"]
        dam = Image.open(d / "damaged.png").convert("RGBA").resize((size, size), Image.Resampling.BILINEAR)
        cln = Image.open(d / "clean.png").convert("L").resize((size, size), Image.Resampling.BILINEAR)
        val_cases.append({"meta": r, "image": dam, "clean": cln, "prompt": build_stele_prompt(r)})

    cf_meta = next((r for r in picked if r.get("damage_bin") == "severe"), picked[-1])
    cf_idx = picked.index(cf_meta)
    cf_dam = val_cases[cf_idx]["image"]
    wrong_char = "佛" if cf_meta["character"] != "佛" else "心"
    cf_cases = [
        {"name": "true_char", "image": cf_dam, "prompt": build_stele_prompt(cf_meta)},
        {"name": "wrong_char", "image": cf_dam, "prompt": build_stele_prompt(cf_meta, override={"character": wrong_char})},
        {"name": "light_10pct", "image": cf_dam, "prompt": build_stele_prompt(cf_meta, override={"damage_bin": "light", "ratio": 0.10, "depth_level": "D0", "residual_depth": 1.0})},
    ]

    real_specs = [
        ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", 320, 620, 100, "師", "block", "medium", 0.30, "FS159_shi"),
        ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", 420, 520, 100, "坐", "block", "medium", 0.25, "FS159_zuo"),
        ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", 200, 380, 100, "觀", "block", "severe", 0.45, "FS138_guan"),
        ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", 1250, 400, 100, "生", "block", "light", 0.08, "FS138_sheng"),
    ]
    real_cases = []
    for pp, cx, cy, hs, ch, app, tier, rat, lbl in real_specs:
        arr = np.asarray(Image.open(pp).convert("L"), dtype=np.uint8)
        crop = arr[max(0, cy - hs):cy + hs, max(0, cx - hs):cx + hs]
        im = Image.fromarray(crop, mode="L").resize((size, size), Image.Resampling.BILINEAR).convert("RGBA")
        fm = {"character": ch, "damage_bin": tier, "appearance_types": [app], "physical_damage_types": [],
              "severity": {"effective_stroke_loss_ratio": rat},
              "geometry": {"depth_level": "unknown", "residual_depth_ratio": 0.0},
              "resolution": size}
        real_cases.append({"label": lbl, "char": ch, "image": im, "prompt": build_stele_prompt(fm)})

    print(f"Loading BASE QwenImage21Pipeline (size={size}, output_resolution={size})...", flush=True)
    pipe = QwenImage21Pipeline.from_pretrained(args.model_dir, dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload(gpu_id=0)
    base_val = run_cases(pipe, val_cases, size=size, steps=8, seed=42)
    base_real = run_cases(pipe, real_cases, size=size, steps=8, seed=42)

    del pipe; torch.cuda.empty_cache()
    print(f"Loading & merging LORA {args.lora_path} (alpha={args.alpha}, scale_mult={args.scale_mult})...", flush=True)
    pipe = QwenImage21Pipeline.from_pretrained(args.model_dir, dtype=torch.bfloat16)
    n_app = apply_lora_to_bf16_transformer(pipe.transformer, Path(args.lora_path),
                                           alpha=args.alpha, scale_mult=args.scale_mult)
    print(f"Merged {n_app} LoRA layers.", flush=True)
    pipe.enable_sequential_cpu_offload(gpu_id=0)
    lora_val = run_cases(pipe, val_cases, size=size, steps=8, seed=42)
    lora_cf = run_cases(pipe, cf_cases, size=size, steps=8, seed=42)
    lora_real = run_cases(pipe, real_cases, size=size, steps=8, seed=42)

    disp = 256
    sheet = Image.new("RGB", (disp * 4, len(val_cases) * (disp + 22) + 22), (16, 16, 16))
    dr = ImageDraw.Draw(sheet)
    for ci, lbl in enumerate(["damaged", f"base_{size}", f"lora_{size}", "clean_gt"]):
        dr.text((ci * disp + 4, 3), lbl, fill=(255, 230, 120))
    metrics = []
    for i, c in enumerate(val_cases):
        gt = np.asarray(c["clean"], dtype=np.float32) / 255.0
        bv = np.asarray(base_val[i], dtype=np.float32) / 255.0
        lv = np.asarray(lora_val[i], dtype=np.float32) / 255.0
        dm = np.asarray(c["image"].convert("L"), dtype=np.float32) / 255.0
        p_in, p_b, p_l = psnr(dm, gt), psnr(bv, gt), psnr(lv, gt)
        metrics.append({
            "id": c["meta"]["sample_id"], "bin": c["meta"]["damage_bin"],
            "scenario": c["meta"].get("condition_scenario", ""),
            "psnr_in": round(p_in, 2), "psnr_base": round(p_b, 2), "psnr_lora": round(p_l, 2),
            "gain_vs_base": round(p_l - p_b, 2), "gain_vs_in": round(p_l - p_in, 2),
        })
        y = 22 + i * (disp + 22)
        for ci, im in enumerate([c["image"].convert("L"), base_val[i], lora_val[i], c["clean"]]):
            sheet.paste(im.resize((disp, disp), Image.Resampling.BILINEAR).convert("RGB"), (ci * disp, y))
        dr.text((4, y + disp + 2),
                f"{c['meta']['sample_id']} {c['meta']['damage_bin']} sc={c['meta'].get('condition_scenario','')} "
                f"in={p_in:.1f} base={p_b:.1f} lora={p_l:.1f}", fill=(255, 255, 255))
    sheet.save(out_dir / "qwen21_val_compare.jpg", quality=92)

    csheet = Image.new("RGB", (disp * 5, disp + 24), (16, 16, 16))
    cdr = ImageDraw.Draw(csheet)
    for ci, (lbl, im) in enumerate([
        ("damaged", cf_dam.convert("L")), ("lora_true_char", lora_cf[0]),
        (f"lora_wrong({wrong_char})", lora_cf[1]), ("lora_light_10pct", lora_cf[2]),
        ("clean_gt", val_cases[cf_idx]["clean"]),
    ]):
        cdr.text((ci * disp + 4, 3), lbl, fill=(255, 230, 120))
        csheet.paste(im.resize((disp, disp), Image.Resampling.BILINEAR).convert("RGB"), (ci * disp, 22))
    csheet.save(out_dir / "qwen21_counterfactual.jpg", quality=92)
    cf_a = np.asarray(lora_cf[0], dtype=np.float32) / 255.0
    cf_w = np.asarray(lora_cf[1], dtype=np.float32) / 255.0
    cf_l = np.asarray(lora_cf[2], dtype=np.float32) / 255.0

    rsheet = Image.new("RGB", (disp * 3, len(real_cases) * (disp + 22) + 22), (16, 16, 16))
    rdr = ImageDraw.Draw(rsheet)
    for ci, lbl in enumerate(["real_crop", f"base_{size}", f"lora_{size}"]):
        rdr.text((ci * disp + 4, 3), lbl, fill=(255, 230, 120))
    real_sharp = []
    for i, c in enumerate(real_cases):
        y = 22 + i * (disp + 22)
        for ci, im in enumerate([c["image"].convert("L"), base_real[i], lora_real[i]]):
            rsheet.paste(im.resize((disp, disp), Image.Resampling.BILINEAR).convert("RGB"), (ci * disp, y))
        sl = lap_var(np.asarray(lora_real[i], dtype=np.uint8))
        sb = lap_var(np.asarray(base_real[i], dtype=np.uint8))
        real_sharp.append({"label": c["label"], "sharp_ratio_lora_vs_base": round(sl / max(1e-6, sb), 3)})
        rdr.text((4, y + disp + 2), f"{c['label']} sharp_ratio={sl/max(1e-6,sb):.2f}", fill=(255, 255, 255))
    rsheet.save(out_dir / "qwen21_real_stele.jpg", quality=92)

    report = {
        "lora": args.lora_path, "size": size, "output_resolution": size,
        "val_metrics": metrics,
        "mean_psnr_in": round(float(np.mean([m["psnr_in"] for m in metrics])), 2),
        "mean_psnr_base": round(float(np.mean([m["psnr_base"] for m in metrics])), 2),
        "mean_psnr_lora": round(float(np.mean([m["psnr_lora"] for m in metrics])), 2),
        "mean_gain_vs_base": round(float(np.mean([m["gain_vs_base"] for m in metrics])), 2),
        "mean_gain_vs_in": round(float(np.mean([m["gain_vs_in"] for m in metrics])), 2),
        "cf_l1_true_vs_wrong_char": round(float(np.mean(np.abs(cf_a - cf_w))), 4),
        "cf_l1_true_vs_light10": round(float(np.mean(np.abs(cf_a - cf_l))), 4),
        "real_sharpness": real_sharp,
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
