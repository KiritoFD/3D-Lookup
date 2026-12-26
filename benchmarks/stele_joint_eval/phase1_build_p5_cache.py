"""Phase-1 24H: Build unified P5 YD cache across train (1,062), val2 (38), test21 (74), and HSR50 (50).

Strictly uses ONE frozen checkpoint (`final/yd_ema.pt`, SHA-256 verified) and ONE `rubbing.json`
so RakeOCR and YD evaluation never mix multi-epoch YD caches.
Saves compact half-res npz (`y_half, d_half, drw_half, prv_half, r_half, orig_hw`) matching
`stele3d_ocr.py`, plus `manifest.json` with SHA-256 provenance.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/root/bagel_exp/ggl_exp/region_exp")
import precompute_yd as pyd

REAL_BANK = Path("/root/bagel_exp/stele_v71/release/runs/v61/real_full_fphdr")
FINAL_DIR = Path("/root/bagel_exp/stele_v71/release/runs/yd_ds_v71_64h/final")
HSR_ROOT = Path("/root/bagel_exp/hsr50_bf16_1224")
OUT_ROOT = Path("/root/bagel_exp/ggl_exp/phase1_24h/yd_cache_p5")
EXPECTED_YD_SHA = "16e4afea61546c1d10afc44d06963f88e2269f4da38b0d980b0cfb878e2409ae"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    gpu = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    device = torch.device(f"cuda:{gpu}")
    t0 = time.perf_counter()

    yd_ckpt = FINAL_DIR / "yd_ema.pt"
    yd_sha = sha256_file(yd_ckpt)
    assert yd_sha == EXPECTED_YD_SHA, f"YD SHA mismatch: {yd_sha} != {EXPECTED_YD_SHA}"
    cr = json.loads((FINAL_DIR / "rubbing.json").read_text(encoding="utf-8"))

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val", "test", "hsr50"):
        (OUT_ROOT / sp).mkdir(parents=True, exist_ok=True)

    yd_model = pyd.YDNet(
        channels=(48, 96, 192, 384, 512),
        attention=True,
        use_grid=True,
        grid_amp=0.12,
        grid_size=8,
        eta_defaults={
            "fixed_tau": cr["tau"],
            "fixed_temp": cr["temp"],
            "fixed_psf": cr["psf"],
            "fixed_gamma": cr["gamma"],
        },
    ).to(device)
    ck = torch.load(yd_ckpt, map_location="cpu", weights_only=False)
    state = ck["ema"] if isinstance(ck, dict) and "ema" in ck else ck
    yd_model.load_state_dict(state, strict=True)
    yd_model.eval()
    renderer = pyd.Renderer(mode="R1s", fast=True, eps=0.08, drop=0.75).to(device).eval()

    pages_meta = json.loads((REAL_BANK / "pages.json").read_text(encoding="utf-8"))
    jobs: list[tuple[str, str, Path]] = []
    for rec in pages_meta:
        jobs.append((rec["split"], rec["stem"], Path(rec["path"])))
    hsr_in = json.loads((HSR_ROOT / "inputs.json").read_text(encoding="utf-8"))
    for rec in hsr_in:
        pid = rec["page_id"]
        jobs.append(("hsr50", pid, HSR_ROOT / "image_inputs" / pid / "page.png"))

    counts = {"train": 0, "val": 0, "test": 0, "hsr50": 0}
    done = skipped = 0
    for idx, (sp, stem, im_path) in enumerate(jobs, 1):
        out_npz = OUT_ROOT / sp / f"{stem}.npz"
        counts[sp] += 1
        if out_npz.exists():
            skipped += 1
            continue
        img_u8 = np.asarray(Image.open(im_path).convert("L"), dtype=np.uint8)
        H, W = img_u8.shape
        h2, w2 = max(1, H // 2), max(1, W // 2)
        depth, dr_wide, preserve, resid = pyd.infer_page(yd_model, renderer, img_u8, device, stride=384, bs=12)
        tmp = out_npz.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            y_half=cv2.resize(img_u8, (w2, h2), interpolation=cv2.INTER_AREA),
            d_half=cv2.resize(depth, (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float16),
            drw_half=np.clip(cv2.resize(dr_wide, (w2, h2), interpolation=cv2.INTER_AREA) * 255.0, 0, 255).astype(np.uint8),
            prv_half=np.clip(cv2.resize(preserve, (w2, h2), interpolation=cv2.INTER_AREA) * 255.0, 0, 255).astype(np.uint8),
            r_half=np.clip(cv2.resize(resid, (w2, h2), interpolation=cv2.INTER_AREA) * 255.0, 0, 255).astype(np.uint8),
            orig_hw=np.array([H, W], dtype=np.int32),
        )
        tmp.replace(out_npz)
        done += 1
        if idx % 100 == 0 or idx == len(jobs):
            el = time.perf_counter() - t0
            rate = max(1, done) / max(1e-6, el)
            rem = (len(jobs) - idx) / rate
            print(f"[P5 Cache] {idx:4d}/{len(jobs)} (new={done} skip={skipped}) | {el:.1f}s ({rate:.2f} p/s, ETA={rem:.0f}s)", flush=True)

    assert counts == {"train": 1062, "val": 38, "test": 74, "hsr50": 50}, f"Unexpected counts: {counts}"
    manifest = {
        "cache_version": "p5_unified_v1",
        "yd_ckpt": str(yd_ckpt),
        "yd_sha256": yd_sha,
        "rubbing": cr,
        "renderer": {"mode": "R1s", "fast": True, "eps": 0.08, "drop": 0.75},
        "stride": 384,
        "preprocess": "half_res_inter_area_f16_d_u8_prv_drw_r",
        "counts": counts,
        "total_pages": len(jobs),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[P5 Cache DONE] {counts} in {manifest['wall_s']}s -> {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
