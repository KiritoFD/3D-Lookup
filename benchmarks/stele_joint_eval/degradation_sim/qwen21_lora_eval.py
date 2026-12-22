"""Stage 3: Side-by-side eval of Base Qwen-Image-2.1-Turbo vs LoRA (synthetic unseen val
+ counterfactual character prompt check + real FS159/FS138 stele crops).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg21-pkgs")
sys.path.insert(0, "/root/Test")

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


def run_cases(pipe: QwenImage21Pipeline, cases: list[dict], size: int, steps: int = 8, seed: int = 42) -> list[Image.Image]:
    outs = []
    for c in cases:
        gen = torch.Generator(device="cuda:0").manual_seed(seed)
        im = pipe(
            prompt=c["prompt"],
            image=[c["image"]],
            width=size,
            height=size,
            num_inference_steps=steps,
            generator=gen,
        ).images[0]
        outs.append(im.convert("L"))
    return outs


def main():
    lora_path = Path(sys.argv[1])
    data_root = Path(sys.argv[2])
    out_dir = Path(sys.argv[3])
    alpha = float(sys.argv[4]) if len(sys.argv) > 4 else 16.0
    size = 256
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pick 6 diverse native-256 val samples
    va_rows = [json.loads(l) for l in open(data_root / "index_val.jsonl", encoding="utf-8") if l.strip()]
    nat = [r for r in va_rows if int(r.get("resolution", 0)) == 256]
    picked = []
    for target_b in ("none", "light", "light", "medium", "medium", "severe"):
        for r in nat:
            if r.get("damage_bin") == target_b and r["sample_id"] not in {x["sample_id"] for x in picked}:
                picked.append(r)
                break

    val_cases = []
    for r in picked:
        d = data_root / "samples" / r["split"] / r["sample_id"]
        dam = Image.open(d / "damaged.png").convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        cln = Image.open(d / "clean.png").convert("L").resize((size, size), Image.Resampling.BILINEAR)
        val_cases.append({"meta": r, "image": dam, "clean": cln, "prompt": build_stele_prompt(r)})

    # Counterfactual: same damaged image with wrong char prompt!
    cf_meta = picked[-1]
    cf_dam = val_cases[-1]["image"]
    wrong_char = "佛" if cf_meta["character"] != "佛" else "心"
    cf_case = [
        {"name": "true_char", "image": cf_dam, "prompt": build_stele_prompt(cf_meta)},
        {"name": "wrong_char", "image": cf_dam, "prompt": build_stele_prompt(cf_meta, override={"character": wrong_char})},
        {"name": "light_10pct", "image": cf_dam, "prompt": build_stele_prompt(cf_meta, override={"damage_bin": "light", "ratio": 0.10, "depth_level": "D0", "residual_depth": 1.0})},
    ]

    # Real FS159 / FS138 crops
    real_specs = [
        ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", 320, 620, 100, "師", "block", "medium", 0.35, "FS159_shi"),
        ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", 420, 520, 100, "坐", "block", "medium", 0.30, "FS159_zuo"),
        ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", 200, 380, 100, "觀", "block", "severe", 0.50, "FS138_guan"),
        ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", 1250, 400, 100, "生", "block", "light", 0.08, "FS138_sheng"),
    ]
    real_cases = []
    for pp, cx, cy, hs, ch, app, tier, rat, lbl in real_specs:
        arr = np.asarray(Image.open(pp).convert("L"), dtype=np.uint8)
        crop = arr[max(0, cy - hs):cy + hs, max(0, cx - hs):cx + hs]
        im = Image.fromarray(crop, mode="L").resize((size, size), Image.Resampling.BILINEAR).convert("RGB")
        fake_meta = {"character": ch, "damage_bin": tier, "appearance_types": [app], "physical_damage_types": [],
                     "severity": {"effective_stroke_loss_ratio": rat}, "geometry": {"depth_level": "unknown", "residual_depth_ratio": 0.0},
                     "resolution": size}
        real_cases.append({"label": lbl, "char": ch, "image": im, "prompt": build_stele_prompt(fake_meta)})

    model_dir = "/root/models/Qwen-Image-2.1-Turbo"
    print("Loading BASE QwenImage21Pipeline (sequential_cpu_offload)...", flush=True)
    pipe = QwenImage21Pipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload(gpu_id=0)

    print("Running BASE on val + real...", flush=True)
    base_val = run_cases(pipe, val_cases, size=size, steps=8, seed=42)
    base_real = run_cases(pipe, real_cases, size=size, steps=8, seed=42)

    print(f"Loading LORA {lora_path} and merging into fresh BF16 transformer...", flush=True)
    # Reload fresh transformer on CPU, merge LoRA, re-attach sequential offload
    del pipe
    torch.cuda.empty_cache()
    pipe = QwenImage21Pipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    n_app = apply_lora_to_bf16_transformer(pipe.transformer, lora_path, alpha=alpha, scale_mult=1.0)
    print(f"Merged {n_app} LoRA layers into BF16 transformer.", flush=True)
    pipe.enable_sequential_cpu_offload(gpu_id=0)

    print("Running LORA on val + counterfactual + real...", flush=True)
    lora_val = run_cases(pipe, val_cases, size=size, steps=8, seed=42)
    lora_cf = run_cases(pipe, cf_case, size=size, steps=8, seed=42)
    lora_real = run_cases(pipe, real_cases, size=size, steps=8, seed=42)

    # Save val comparison sheet: damaged | base | lora | clean_gt
    sheet = Image.new("RGB", (size * 4, len(val_cases) * (size + 20) + 20), (16, 16, 16))
    dr = ImageDraw.Draw(sheet)
    for ci, lbl in enumerate(["damaged", "base_qwen21", "lora_qwen21", "clean_gt"]):
        dr.text((ci * size + 4, 2), lbl, fill=(255, 230, 120))
    metrics = []
    for i, c in enumerate(val_cases):
        gt = np.asarray(c["clean"], dtype=np.float32) / 255.0
        bv = np.asarray(base_val[i], dtype=np.float32) / 255.0
        lv = np.asarray(lora_val[i], dtype=np.float32) / 255.0
        dm = np.asarray(c["image"].convert("L"), dtype=np.float32) / 255.0
        p_in, p_b, p_l = psnr(dm, gt), psnr(bv, gt), psnr(lv, gt)
        metrics.append({"id": c["meta"]["sample_id"], "bin": c["meta"]["damage_bin"],
                        "psnr_in": round(p_in, 2), "psnr_base": round(p_b, 2), "psnr_lora": round(p_l, 2),
                        "gain_lora_vs_base": round(p_l - p_b, 2)})
        y = 20 + i * (size + 20)
        for ci, im in enumerate([c["image"].convert("L"), base_val[i], lora_val[i], c["clean"]]):
            sheet.paste(im.convert("RGB"), (ci * size, y))
        dr.text((4, y + size + 2), f"{c['meta']['sample_id']} {c['meta']['damage_bin']} in={p_in:.1f} base={p_b:.1f} lora={p_l:.1f}", fill=(255, 255, 255))
    sheet.save(out_dir / "qwen21_val_compare.jpg", quality=92)

    # Save counterfactual sheet: damaged | true_char | wrong_char | light_10pct | clean_gt
    csheet = Image.new("RGB", (size * 5, size + 24), (16, 16, 16))
    cdr = ImageDraw.Draw(csheet)
    for ci, (lbl, im) in enumerate([("damaged", cf_dam.convert("L")), ("lora_true_char", lora_cf[0]),
                                    ("lora_wrong_char", lora_cf[1]), ("lora_light_10pct", lora_cf[2]),
                                    ("clean_gt", val_cases[-1]["clean"])]):
        cdr.text((ci * size + 4, 2), lbl, fill=(255, 230, 120))
        csheet.paste(im.convert("RGB"), (ci * size, 20))
    csheet.save(out_dir / "qwen21_counterfactual.jpg", quality=92)
    cf_a = np.asarray(lora_cf[0], dtype=np.float32) / 255.0
    cf_w = np.asarray(lora_cf[1], dtype=np.float32) / 255.0
    cf_l = np.asarray(lora_cf[2], dtype=np.float32) / 255.0

    # Save real stele sheet: real_crop | base | lora
    rsheet = Image.new("RGB", (size * 3, len(real_cases) * (size + 20) + 20), (16, 16, 16))
    rdr = ImageDraw.Draw(rsheet)
    for ci, lbl in enumerate(["real_crop", "base_qwen21", "lora_qwen21"]):
        rdr.text((ci * size + 4, 2), lbl, fill=(255, 230, 120))
    for i, c in enumerate(real_cases):
        y = 20 + i * (size + 20)
        for ci, im in enumerate([c["image"].convert("L"), base_real[i], lora_real[i]]):
            rsheet.paste(im.convert("RGB"), (ci * size, y))
        rdr.text((4, y + size + 2), c["label"], fill=(255, 255, 255))
    rsheet.save(out_dir / "qwen21_real_stele.jpg", quality=92)

    report = {
        "lora": str(lora_path),
        "val_metrics": metrics,
        "mean_psnr_in": round(float(np.mean([m["psnr_in"] for m in metrics])), 2),
        "mean_psnr_base": round(float(np.mean([m["psnr_base"] for m in metrics])), 2),
        "mean_psnr_lora": round(float(np.mean([m["psnr_lora"] for m in metrics])), 2),
        "mean_gain_lora_vs_base": round(float(np.mean([m["gain_lora_vs_base"] for m in metrics])), 2),
        "cf_l1_true_vs_wrong_char": round(float(np.mean(np.abs(cf_a - cf_w))), 4),
        "cf_l1_true_vs_light10": round(float(np.mean(np.abs(cf_a - cf_l))), 4),
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
