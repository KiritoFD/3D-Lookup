"""Run 36h Stage 1 (training-free arms A/B/C/D + Telea) on the unified manifest."""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from data.transforms import ExactImageTransform, ImageTransform
from local_ar import _align_roi_tone, _match_source_palette
from utils import UniHIRInferencer, invert_image, load_model


def _psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    m = mask > 0
    if not m.any():
        return 0.0
    mse = float(np.mean((a[m].astype(np.float32) - b[m].astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-10 else float(10.0 * np.log10((255.0 ** 2) / mse))


def _band_mae(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, width_px: int) -> float:
    m = (mask > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (width_px * 2 + 1, width_px * 2 + 1))
    band = cv2.dilate(m, k) - m
    if not band.any():
        return 0.0
    return float(np.mean(np.abs(pred[band > 0].astype(np.float32) - gt[band > 0].astype(np.float32))))


def _grad_seam(comp: np.ndarray, mask: np.ndarray) -> float:
    m = (mask > 127).astype(np.uint8)
    outer = cv2.dilate(m, np.ones((3, 3), np.uint8)) - m
    inner = m - cv2.erode(m, np.ones((3, 3), np.uint8))
    if not outer.any() or not inner.any():
        return 0.0
    f = comp.astype(np.float32)
    return float(abs(f[inner > 0].mean() - f[outer > 0].mean()))


def _outside_diff(comp: np.ndarray, orig: np.ndarray, mask: np.ndarray) -> tuple[int, int]:
    out = mask == 0
    diff = np.abs(comp.astype(np.int32) - orig.astype(np.int32))
    changed = int(np.any(diff[out] > 0, axis=1).sum())
    max_abs = int(diff[out].max()) if out.any() else 0
    return changed, max_abs


def _eval_row(case: dict, arm: str, pred_roi: np.ndarray, gt_roi: np.ndarray, orig_roi: np.ndarray, mask_roi: np.ndarray, sec: float, peak_gib: float):
    changed_out, max_out = _outside_diff(pred_roi, orig_roi, mask_roi)
    return {
        "case_id": case["case_id"],
        "damage_type": case["damage_type"],
        "damage_scale": case["damage_scale"],
        "mask_pixels": case["mask_pixels"],
        "arm": arm,
        "masked_psnr": round(_psnr(pred_roi, gt_roi, mask_roi), 3),
        "band4_mae": round(_band_mae(pred_roi, gt_roi, mask_roi, 4), 3),
        "band8_mae": round(_band_mae(pred_roi, gt_roi, mask_roi, 8), 3),
        "grad_seam": round(_grad_seam(pred_roi, mask_roi), 3),
        "outside_changed_px": changed_out,
        "outside_max_abs": max_out,
        "seconds": round(sec, 2),
        "peak_allocated_gib": round(peak_gib, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", default="UniHIR")
    parser.add_argument("--output", required=True)
    parser.add_argument("--arms", nargs="+", default=["A_full", "B_full_mask", "C_phase_b", "D_global_ctx", "telea"])
    parser.add_argument("--num-timesteps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    need_model = any(a != "telea" for a in args.arms)
    inferencer = None
    if need_model:
        model, tok, vae, vt, vtg, vitt, ntid = load_model(args.model, residency="expert")
        inferencer = UniHIRInferencer(model, vae, tok, vt, vtg, vitt, ntid)

    ref_transform = ImageTransform(384, 224, 16, True)
    rows = []

    for case in manifest:
        cdir = out_root / case["case_id"]
        cdir.mkdir(parents=True, exist_ok=True)
        clean_roi = np.asarray(Image.open(case["clean_roi"]).convert("RGB"))
        dmg_roi_pil = Image.open(case["damaged_roi"]).convert("RGB")
        dmg_roi = np.asarray(dmg_roi_pil)
        m_roi_pil = Image.open(case["m_pixel"]).convert("L")
        m_roi = np.asarray(m_roi_pil)
        rx1, ry1, rx2, ry2 = case["roi_bbox"]
        roi_size = rx2 - rx1
        roi_transform = ExactImageTransform(roi_size, 16)

        full_gen_rgb = None
        if "A_full" in args.arms or "B_full_mask" in args.arms:
            cond_full = invert_image(Image.open(case["condition_full"]).convert("RGB"))
            dmg_full = Image.open(case["damaged_image"]).convert("RGB")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            gen_int = inferencer.run_ar_conditioned_image(
                cond_full, num_timesteps=args.num_timesteps, seed=args.seed
            ).convert("RGB")
            torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / (1 << 30)
            full_gen_rgb = invert_image(gen_int).resize(dmg_full.size, Image.Resampling.LANCZOS)
            full_roi = np.asarray(full_gen_rgb.crop((rx1, ry1, rx2, ry2)))
            if "A_full" in args.arms:
                Image.fromarray(full_roi).save(cdir / "A_full.png")
                rows.append(_eval_row(case, "A_full", full_roi, clean_roi, dmg_roi, m_roi, sec, peak))
            if "B_full_mask" in args.arms:
                b_roi_pil = Image.composite(Image.fromarray(full_roi), dmg_roi_pil, m_roi_pil)
                b_roi_pil.save(cdir / "B_full_mask.png")
                rows.append(_eval_row(case, "B_full_mask", np.asarray(b_roi_pil), clean_roi, dmg_roi, m_roi, sec, peak))

        for arm in ("C_phase_b", "D_global_ctx"):
            if arm not in args.arms:
                continue
            cond_roi = invert_image(Image.open(case["condition_image"]).convert("RGB"))
            dmg_roi_int = invert_image(dmg_roi_pil)
            gctx_int = invert_image(Image.open(case["global_context"]).convert("RGB")) if arm == "D_global_ctx" else None
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            gen_int = inferencer.run_ar_conditioned_image(
                cond_roi,
                generation_size=(roi_size, roi_size),
                vae_transform=roi_transform,
                num_timesteps=args.num_timesteps,
                seed=args.seed,
                reference_image=gctx_int,
                reference_vae_transform=ref_transform if gctx_int is not None else None,
                inpaint_source_image=dmg_roi_int,
                inpaint_mask_image=m_roi_pil,
                inpaint_mask_mode="dilated",
            ).convert("RGB")
            torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / (1 << 30)
            matched = _match_source_palette(dmg_roi_int, gen_int)
            aligned = _align_roi_tone(dmg_roi_int, matched, m_roi_pil)
            comp_rgb = invert_image(Image.composite(aligned, dmg_roi_int, m_roi_pil))
            comp_rgb.save(cdir / f"{arm}.png")
            rows.append(_eval_row(case, arm, np.asarray(comp_rgb), clean_roi, dmg_roi, m_roi, sec, peak))

        if "telea" in args.arms:
            t0 = time.perf_counter()
            telea_bgr = cv2.inpaint(cv2.cvtColor(dmg_roi, cv2.COLOR_RGB2BGR), (m_roi > 0).astype(np.uint8), 3, cv2.INPAINT_TELEA)
            telea_rgb = cv2.cvtColor(telea_bgr, cv2.COLOR_BGR2RGB)
            sec = time.perf_counter() - t0
            Image.fromarray(telea_rgb).save(cdir / "telea.png")
            rows.append(_eval_row(case, "telea", telea_rgb, clean_roi, dmg_roi, m_roi, sec, 0.0))

    (out_root / "stage1_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("UNIHIR_SDPA_BACKENDS", "efficient,math")
    os.environ.setdefault("UNIHIR_SDPA_QUERY_CHUNK", "128")
    main()
