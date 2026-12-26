"""Re-score Phase 1 EMAs with the original V7.1 validation operators and frozen O1."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from PIL import Image

from phase1_build_p5_cache import FINAL_DIR, EXPECTED_YD_SHA, REAL_BANK, pyd, sha256_file
from phase1_rakeocr_runner import IMG_DIR, LABELS_DIR, OLD_OCR_DIR, eval_split, s3o
from stele_train.eval_v71 import evaluate_phantom_suite, evaluate_synth_split
from stele_train.kai_bank import KaiBank


@torch.no_grad()
def val2(model, renderer, ocr, vocab, device, work):
    pages = [p for p in json.loads((REAL_BANK / "pages.json").read_text()) if p["split"] == "val"]
    if len(pages) != 38 or len({p["stem"] for p in pages}) != 38:
        raise ValueError("val2 page inventory mismatch")
    residuals = []
    with TemporaryDirectory(dir=work) as cache:
        for page in pages:
            gray = np.asarray(Image.open(page["path"]).convert("L"), dtype=np.uint8)
            d, drw, prv, residual = pyd.infer_page(model, renderer, gray, device, stride=384, bs=12)
            residuals.append(float(residual.mean()))
            half_size = (gray.shape[1] // 2, gray.shape[0] // 2)

            def half(arr):
                return cv2.resize(arr, half_size, interpolation=cv2.INTER_AREA)

            np.savez(Path(cache) / (page["stem"] + ".npz"), d_half=half(d).astype(np.float16),
                     drw_half=np.clip(half(drw) * 255, 0, 255).astype(np.uint8),
                     prv_half=np.clip(half(prv) * 255, 0, 255).astype(np.uint8))
        images, samples = s3o.preload_pages_and_samples(
            [p["stem"] for p in pages], IMG_DIR, Path(cache), LABELS_DIR, {c: i for i, c in enumerate(vocab)}
        )
    if len(images) != 38 or len(samples) != 50572:
        raise ValueError("incomplete OCR input")
    ds = s3o.MultiLightCharDataset(images, samples, img_size=96, train=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=False, num_workers=4)
    metrics, hits, grades, _ = eval_split(ocr, dl, "P5_O1_Raking4", device)
    metrics.update(real_l1_page_mean=float(np.mean(residuals)), n_pages=len(pages))
    for name, mask in (("dmg", grades > 0), ("severe", grades == 3)):
        metrics[name + "_counts"] = [int(hits[mask].sum()), int(mask.sum())]
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=["P5", "J0", "J1P", "J1L", "J2"])
    ap.add_argument("--gpu", type=int, default=3)
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    cv2.setNumThreads(1)
    kai = KaiBank(REAL_BANK.parent / "kai_sw1")
    cr = json.loads((FINAL_DIR / "rubbing.json").read_text())
    model = pyd.YDNet(channels=(48, 96, 192, 384, 512), attention=True, use_grid=True, grid_amp=0.12,
                      grid_size=8, eta_defaults={"fixed_" + k: cr[k] for k in ("tau", "temp", "psf", "gamma")})
    model.to(device).eval()
    renderer = pyd.Renderer(mode="R1s", fast=True, eps=0.08, drop=0.75).to(device).eval()
    vocab = json.loads((OLD_OCR_DIR / "vocab.json").read_text())
    ocr = s3o.Stele3DOCRNet(in_ch=8, num_classes=len(vocab)).to(device).eval()
    ocr_path = OLD_OCR_DIR / "O1_3D_Raking4_best.pt"
    ocr.load_state_dict(torch.load(ocr_path, map_location="cpu", weights_only=False)["model"])
    for arm in args.arms:
        path = FINAL_DIR / "yd_ema.pt" if arm == "P5" else args.root / "weights" / f"{arm}.pt"
        digest = sha256_file(path)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if arm == "P5":
            if digest != EXPECTED_YD_SHA:
                raise ValueError("P5 mismatch")
        elif ck["arm"] != arm or ck["steps"] != 3000:
            raise ValueError(f"checkpoint identity mismatch for {arm}")
        model.load_state_dict(ck["ema"], strict=True)
        record = dict(arm=arm, sha256=digest, frozen_o1_sha256=sha256_file(ocr_path), views=2,
                      scales=[3, 9, 17], parent=608, roi=512, split="val")
        print(f"[{arm}] {digest}", flush=True)
        for op in ("v3", "holdout"):
            ev = evaluate_synth_split(model, renderer, kai, cr, None, 512, device, operator=op,
                                      n_samples=128, scales=(3, 9, 17), multi_ink_views=2,
                                      split="val", parent_size=608, native_scale=True)
            record[op] = ev
            print(arm, op, ev["mae"], ev["normal_deg"], ev["multi_ink_mae_diff"], flush=True)
        record["phantom"] = evaluate_phantom_suite(model, renderer, cr, 512, device, (3, 9, 17),
                                                    parent_size=608, native_scale=True)
        record["val2"] = val2(model, renderer, ocr, vocab, device, args.root)
        print(arm, record["val2"], flush=True)
        tmp = args.root / f"{arm}.json.tmp"
        tmp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(args.root / f"{arm}.json")


if __name__ == "__main__":
    main()
