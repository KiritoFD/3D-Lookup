"""Compare Real Steles vs V2 (stele_sim_v2_3tier_32k) vs V3 (fracture-floor).

Produces:
  1) compare_real_v2_v3.png: side-by-side Real refs | V2 samples | V3 round4 | V3 upgraded (3-tier)
  2) v3_severity_and_scenarios.png: V3 upgraded intact / light(~10%) / medium(~30%) / severe(~60%)
     + pure-2D rubbing_artifact (depth=0) + crack + composite
  3) v3_geometry_disambiguation.png: identical observation/ink failure across depth=0 / 0.25 / 0.65 / 1.15
     (shows height, normal, raking light)
  4) v3_metrics.json: full quantitative comparison on BOTH validate_dataset.py metrics
     (gray mean/std/quantiles, wb_area, dark_in_wb, edge_roughness) AND stele_visual_v3
     features() metrics (white, contrast, gradient, edge, islands, local8, local24, mid,
     feat_dist, hist_cdf_dist).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .simulator_v3 import (
    FONTS,
    ROUND4_RECIPES,
    FractureFloorScene,
    generate_sample_v3,
    load_or_build_psd,
    normals_and_raking,
    resolve_font_for_char,
)

REAL_PAGES = {
    "FS159": "/root/Test/UniHIR/examples/FS_12_159_2.jpg",
    "FS138": "/root/Test/UniHIR/examples/FS_12_138_2.jpg",
}


def v3_features(a_u8: np.ndarray) -> dict:
    a = np.asarray(a_u8, dtype=np.float32) / 255.0
    m = (a > 0.5).astype(np.uint8)
    b = 1 - m
    grad = float((np.abs(np.diff(a, axis=0)).mean() + np.abs(np.diff(a, axis=1)).mean()) * 0.5)
    edge = float((np.abs(np.diff(m.astype(np.float32), axis=0)).mean()
                  + np.abs(np.diff(m.astype(np.float32), axis=1)).mean()) * 0.5)
    n, lab, cc, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    bd = set(np.unique(np.r_[lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]).tolist())
    areas = [int(cc[i, cv2.CC_STAT_AREA]) for i in range(1, n)
             if i not in bd and cc[i, cv2.CC_STAT_AREA] >= 3]
    local = lambda k: float(cv2.blur(m.astype(np.float32), (k, k)).std())
    hist = np.histogram(a, bins=np.linspace(0, 1, 11))[0] / float(a.size)
    return dict(
        white=float(m.mean()),
        contrast=float(np.quantile(a, 0.9) - np.quantile(a, 0.1)),
        gradient=grad,
        edge=edge,
        islands=float(sum(areas) / max(1, b.sum())),
        local8=local(8),
        local24=local(24),
        mid=float(((a > 0.25) & (a < 0.75)).mean()),
        island_count=len(areas),
        hist=hist.tolist(),
    )


V3_KEYS = ["white", "contrast", "gradient", "edge", "islands", "local8", "local24", "mid"]
V3_SCALES = np.array([0.20, 0.20, 0.055, 0.07, 0.22, 0.15, 0.15, 0.20])


def blotch_stats(a_u8: np.ndarray, mask: np.ndarray | None = None) -> dict:
    a = np.asarray(a_u8, dtype=np.uint8)
    wb = (a > 140).astype(np.uint8)
    wb_eval = wb & (mask > 0.35).astype(np.uint8) if mask is not None else wb
    n, lab, st, _ = cv2.connectedComponentsWithStats(wb_eval, 8)
    areas, roughs = [], []
    for i in range(1, n):
        area = int(st[i, 4])
        if area < 16:
            continue
        areas.append(area)
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        per = float(sum(cv2.arcLength(c, True) for c in cnts))
        roughs.append((per * per) / max(1.0, 4.0 * math.pi * float(area)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(wb_eval, cv2.MORPH_CLOSE, k)
    dark_in_wb = float((a[closed > 0] < 90).mean()) if (closed > 0).any() else 0.0
    return {"areas": areas, "roughs": roughs, "dark_in_wb": dark_in_wb}


def summarize_group(imgs: list[np.ndarray], masks: list[np.ndarray] | None = None,
                    ref_feats: list[dict] | None = None) -> dict:
    pix = np.concatenate([im.ravel()[::4] for im in imgs])
    qs = [round(float(x), 1) for x in np.percentile(pix, [5, 10, 25, 50, 75, 90, 95])]
    areas, roughs, darks = [], [], []
    feats = []
    for i, im in enumerate(imgs):
        mk = masks[i] if masks is not None else None
        st = blotch_stats(im, mk)
        areas.extend(st["areas"])
        roughs.extend(st["roughs"])
        if st["areas"]:
            darks.append(st["dark_in_wb"])
        feats.append(v3_features(im))
    mf = {k: round(float(np.mean([f[k] for f in feats])), 4) for k in V3_KEYS}
    out = {
        "n": len(imgs),
        "gray_mean": round(float(pix.mean()), 1),
        "gray_std": round(float(pix.std()), 1),
        "gray_q": qs,
        "wb_area_med": round(float(np.median(areas)), 1) if areas else 0.0,
        "wb_area_p90": round(float(np.percentile(areas, 90)), 1) if areas else 0.0,
        "dark_in_wb": round(float(np.mean(darks)), 3) if darks else 0.0,
        "edge_roughness": round(float(np.mean(roughs)), 3) if roughs else 0.0,
        "island_count_mean": round(float(np.mean([f["island_count"] for f in feats])), 1),
        "v3_feat_mean": mf,
    }
    if ref_feats is not None:
        mv = np.mean([[f[k] for k in V3_KEYS] for f in feats], axis=0)
        mr = np.mean([[f[k] for k in V3_KEYS] for f in ref_feats], axis=0)
        out["dist_to_ref"] = round(float(np.mean(np.abs(mv - mr) / V3_SCALES)), 4)
        hf = np.mean([f["hist"] for f in feats], axis=0)
        hr = np.mean([f["hist"] for f in ref_feats], axis=0)
        out["hist_cdf_dist"] = round(float(np.abs(np.cumsum(hf) - np.cumsum(hr)).mean()), 4)
    return out


def make_sheet(path: Path, rows: list[list[np.ndarray]], heads: list[str],
               labels: list[str], sz: int = 192):
    gap, hdr, lh = 6, 24, 20
    im = Image.new("RGB", (len(heads) * (sz + gap) + gap, hdr + len(rows) * (sz + lh + gap) + gap), (18, 20, 24))
    dr = ImageDraw.Draw(im)
    for j, h in enumerate(heads):
        dr.text((gap + j * (sz + gap), 5), h, fill=(255, 232, 140))
    for i, row in enumerate(rows):
        y = hdr + i * (sz + lh + gap)
        for j, x in enumerate(row):
            if isinstance(x, Image.Image):
                pim = x.convert("RGB")
            else:
                arr = np.asarray(x)
                if arr.dtype != np.uint8:
                    arr = (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)
                pim = Image.fromarray(arr).convert("RGB")
            pim = pim.resize((sz, sz), Image.Resampling.NEAREST)
            im.paste(pim, (gap + j * (sz + gap), y))
        dr.text((gap, y + sz + 2), labels[i][:180], fill=(220, 225, 230))
    im.save(path)


def main():
    v2_root = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    ref_npz = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Real references (stele_visual_v3 refs + FS159/FS138 damaged crops)
    real_npz_imgs = []
    if ref_npz and ref_npz.exists():
        with np.load(ref_npz) as z:
            real_npz_imgs = [(np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8) for x in z["refs"]]
    psd_npz = load_or_build_psd(ref_npz)
    psd_fs = load_or_build_psd(None, REAL_PAGES)

    rng = np.random.default_rng(42)
    real_fs_imgs = []
    for pp in REAL_PAGES.values():
        arr = np.asarray(Image.open(pp).convert("L"), dtype=np.uint8)
        H, W = arr.shape
        for _ in range(30):
            y0 = int(rng.integers(int(0.08 * H), max(int(0.08 * H) + 1, int(0.92 * H) - 128)))
            x0 = int(rng.integers(int(0.08 * W), max(int(0.08 * W) + 1, int(0.92 * W) - 128)))
            c = arr[y0:y0 + 128, x0:x0 + 128]
            if float((c > 140).mean()) > 0.12:
                real_fs_imgs.append(c)

    # 2) Sample 60 damaged V2 images (native 128) from val index
    va_rows = [json.loads(l) for l in open(v2_root / "index_val.jsonl", encoding="utf-8") if l.strip()]
    v2_dmg = [r for r in va_rows if r["damage_group"] != "intact" and int(r.get("resolution", 0)) == 128]
    v2_picks = [v2_dmg[i] for i in np.linspace(0, len(v2_dmg) - 1, min(60, len(v2_dmg)), dtype=int)]
    v2_imgs, v2_masks, v2_vis = [], [], []
    for r in v2_picks:
        d = v2_root / "samples" / r["split"] / r["sample_id"]
        v2_imgs.append(np.asarray(Image.open(d / "damaged.png").convert("L"), dtype=np.uint8))
        v2_masks.append(np.asarray(Image.open(d / "damage_mask_2d.png").convert("L"), dtype=np.float32) / 255.0)
        if len(v2_vis) < 6 and r["damage_bin"] in ("medium", "severe"):
            v2_vis.append((np.asarray(Image.open(d / "clean.png").convert("L"), dtype=np.uint8),
                           v2_imgs[-1], r))

    # 3) Generate 60 V3 upgraded (3-tier capped, organic_bg=True, multi-family texture)
    chars = list("生已善觀法福佛天薩來德苦無量業經如")
    v3_imgs, v3_masks, v3_clean_imgs = [], [], []
    v3_tiers = ["light"] * 18 + ["medium"] * 22 + ["severe"] * 20
    v3_scens = ["C", "E", "B", "A", "D"]
    v3_rows_meta = []
    for i in range(60):
        tier = v3_tiers[i]
        scen = v3_scens[i % len(v3_scens)] if tier != "severe" else ["C", "E", "A"][i % 3]
        font_name = ["KaiXinSongA", "TH-Tshyn-P0", "MaShanZheng", "ZCOOLXiaoWei"][i % 4]
        s = generate_sample_v3(
            f"v3_{i:04d}", chars[i % len(chars)], font_name, "val", 128,
            seed=20000 + i, psd=psd_fs, tier=tier, scenario=scen,
        )
        v3_imgs.append(np.asarray(s["files"]["damaged.png"], dtype=np.uint8))
        v3_clean_imgs.append(np.asarray(s["files"]["clean.png"], dtype=np.uint8))
        v3_masks.append(np.asarray(s["files"]["damage_mask_2d.png"], dtype=np.float32) / 255.0)
        v3_rows_meta.append(s["metadata"])

    # 4) Generate 60 V3 round4_raw (verbatim recipes, organic_bg=False, psd_npz)
    v3r4_imgs, v3r4_vis = [], []
    for i in range(60):
        k = ["partial", "heavy", "extreme"][i % 3]
        _, fp_r4 = resolve_font_for_char(["KaiXinSongA", "ZCOOLXiaoWei"][i % 2], chars[i % len(chars)])
        sc = FractureFloorScene(30000 + i, psd_npz, chars[i % len(chars)], fp_r4,
                                size=128, dense=True, organic_bg=False)
        res = sc.render(**ROUND4_RECIPES[k], loc_mode="uniform", loc_strength=0.0)
        u8 = (np.clip(res["damaged"], 0, 1) * 255 + 0.5).astype(np.uint8)
        v3r4_imgs.append(u8)
        if len(v3r4_vis) < 6:
            v3r4_vis.append(((np.clip(res["clean"], 0, 1) * 255 + 0.5).astype(np.uint8), u8, k))

    # 5) Visual Sheet 1: Real | V2 damaged | V3 round4 verbatim | V3 upgraded (3-tier)
    rows1, lbl1 = [], []
    for i in range(6):
        real_im = real_npz_imgs[i % len(real_npz_imgs)] if real_npz_imgs else real_fs_imgs[i]
        fs_im = real_fs_imgs[i * 3]
        v2_im = v2_vis[i][1] if i < len(v2_vis) else v2_imgs[i]
        _, fp_cmp = resolve_font_for_char(["KaiXinSongA", "ZCOOLXiaoWei"][i % 2], chars[i])
        sc_cmp = FractureFloorScene(40000 + i, psd_fs, chars[i], fp_cmp,
                                    size=128, dense=True, organic_bg=True)
        # Same char/layout: compare round4_raw vs upgraded lighter off-center
        r_raw = sc_cmp.render(**ROUND4_RECIPES["heavy" if i % 2 == 0 else "partial"], loc_mode="uniform", loc_strength=0.0)
        ang = [0.4, 2.3, 4.1, 5.2, 1.3, 3.6][i]
        lmode = ["corner", "edge", "spot", "diagonal", "corner", "edge"][i]
        r_up = sc_cmp.render(cov=0.38 if i % 2 == 0 else 0.26, depth=0.48 if i % 2 == 0 else 0.30,
                             rough=0.72, texture="mixed_soft", ink=0.56, pressure=0.115,
                             grain=1.10, contact="mixed_support", edge=0.80, depth_var=0.85,
                             tone="dark_stele", loc_mode=lmode, loc_angle=ang,
                             loc_offset=(0.75 * math.cos(ang), 0.75 * math.sin(ang)), loc_strength=1.25)
        rows1.append([
            real_im, fs_im, v2_im,
            (np.clip(r_up["clean"], 0, 1) * 255 + 0.5).astype(np.uint8),
            (np.clip(r_raw["damaged"], 0, 1) * 255 + 0.5).astype(np.uint8),
            (np.clip(r_up["damaged"], 0, 1) * 255 + 0.5).astype(np.uint8),
        ])
        lbl1.append(f"Case {i+1} '{chars[i]}' | V3 up: vis_loss={r_up['vis_loss']:.2f} groove_loss={r_up['groove_loss']:.2f}")
    make_sheet(out_dir / "compare_real_v2_v3.png", rows1,
               ["Real (v3 npz)", "Real (FS159/138)", "V2 (old)", "V3 Clean", "V3 round4 raw", "V3 upgraded"],
               lbl1, sz=192)

    # 6) Visual Sheet 2: V3 upgraded severity tiers & scenarios (same glyph)
    rows2, lbl2 = [], []
    for i, ch in enumerate(["佛", "觀", "善", "生"]):
        s_none = generate_sample_v3("n", ch, "KaiXinSongA", "val", 128, 50000 + i, psd_fs, "none", "intact")
        s_l = generate_sample_v3("l", ch, "KaiXinSongA", "val", 128, 50000 + i, psd_fs, "light", "C")
        s_m = generate_sample_v3("m", ch, "KaiXinSongA", "val", 128, 50000 + i, psd_fs, "medium", "C")
        s_s = generate_sample_v3("s", ch, "KaiXinSongA", "val", 128, 50000 + i, psd_fs, "severe", "C")
        s_2d = generate_sample_v3("a", ch, "KaiXinSongA", "val", 128, 50000 + i, psd_fs, "severe", "A")
        s_ck = generate_sample_v3("d", ch, "KaiXinSongA", "val", 128, 50000 + i, psd_fs, "medium", "D")
        rows2.append([
            np.asarray(s_none["files"]["damaged.png"]),
            np.asarray(s_l["files"]["damaged.png"]),
            np.asarray(s_m["files"]["damaged.png"]),
            np.asarray(s_s["files"]["damaged.png"]),
            np.asarray(s_2d["files"]["damaged.png"]),
            np.asarray(s_ck["files"]["damaged.png"]),
        ])
        cx, cy = (s_l["metadata"]["layout"]["target_bbox_xyxy"][0] + s_l["metadata"]["layout"]["target_bbox_xyxy"][2]) // 2, (s_l["metadata"]["layout"]["target_bbox_xyxy"][1] + s_l["metadata"]["layout"]["target_bbox_xyxy"][3]) // 2
        lbl2.append(f"'{ch}' c=({cx},{cy}) loc={s_m['metadata']['generator_params']['loc_mode']} | "
                    f"L={s_l['metadata']['severity']['effective_stroke_loss_ratio']:.2f} "
                    f"M={s_m['metadata']['severity']['effective_stroke_loss_ratio']:.2f} "
                    f"S={s_s['metadata']['severity']['effective_stroke_loss_ratio']:.2f} "
                    f"2D_rd={s_2d['metadata']['geometry']['residual_depth_ratio']:.2f}")
    make_sheet(out_dir / "v3_severity_and_scenarios.png", rows2,
               ["Intact", "Light (4-15%)", "Medium (18-32%)", "Severe (40-58%)", "Pure 2D (d=0)", "Crack (D)"],
               lbl2, sz=192)

    # 7) Visual Sheet 3: 3D depth disambiguation (same ink-loss & obs field, varying depth/rough)
    rows3, lbl3 = [], []
    sc_geo = FractureFloorScene(60001, psd_fs, "觀", FONTS["KaiXinSongA"], size=128, dense=True, organic_bg=True)
    for dep, rgh in ((0.0, 0.0), (0.25, 0.20), (0.60, 0.55), (1.10, 0.95)):
        res = sc_geo.render(cov=0.66, depth=dep, rough=rgh, texture="mixed_soft",
                            ink=0.88, obs_cov=0.72, pressure=0.10, contact="mixed_support",
                            tone="dark_stele", sharp_2d=(dep == 0.0 and rgh == 0.0))
        nrm, rk = normals_and_raking(res["damaged_h"], k=4.0)
        rows3.append([
            (np.clip(res["clean"], 0, 1) * 255 + 0.5).astype(np.uint8),
            (np.clip(res["damaged"], 0, 1) * 255 + 0.5).astype(np.uint8),
            (np.clip(res["material_loss"] / 2.2, 0, 1) * 255 + 0.5).astype(np.uint8),
            (np.clip((res["damaged_h"] + 2.5) / 3.0, 0, 1) * 255 + 0.5).astype(np.uint8),
            nrm,
            rk["az000"],
        ])
        lbl3.append(f"depth={dep:.2f} rough={rgh:.2f} | groove_loss={res['groove_loss']:.2f} vis_loss={res['vis_loss']:.2f}")
    make_sheet(out_dir / "v3_geometry_disambiguation.png", rows3,
               ["Clean", "Damaged 2D", "Material loss", "Height", "Normal", "Raking az000"],
               lbl3, sz=192)

    # 8) Quantitative comparison against BOTH real reference sets
    rf_fs = [v3_features(x) for x in real_fs_imgs]
    rf_npz = [v3_features(x) for x in real_npz_imgs] if real_npz_imgs else rf_fs
    metrics = {
        "real_FS159_138": summarize_group(real_fs_imgs),
        "real_v3_npz": summarize_group(real_npz_imgs) if real_npz_imgs else {},
        "vs_FS159_138": {
            "v2_old": summarize_group(v2_imgs, v2_masks, ref_feats=rf_fs),
            "v3_round4_raw": summarize_group(v3r4_imgs, ref_feats=rf_fs),
            "v3_upgraded_3tier": summarize_group(v3_imgs, v3_masks, ref_feats=rf_fs),
        },
        "vs_v3_npz": {
            "v2_old": summarize_group(v2_imgs, v2_masks, ref_feats=rf_npz),
            "v3_round4_raw": summarize_group(v3r4_imgs, ref_feats=rf_npz),
            "v3_upgraded_3tier": summarize_group(v3_imgs, v3_masks, ref_feats=rf_npz),
        },
        "v3_tier_stats": {
            t: {
                "mean": round(float(np.mean(vals)), 3),
                "min": round(float(np.min(vals)), 3),
                "max": round(float(np.max(vals)), 3),
                "n": len(vals),
            }
            for t in ("light", "medium", "severe")
            for vals in [[m["severity"]["effective_stroke_loss_ratio"]
                          for m in v3_rows_meta if m["damage_bin"] == t]]
        },
        "v3_char_center_offset_px_mean": round(float(np.mean([
            math.hypot(0.5 * (m["layout"]["target_bbox_xyxy"][0] + m["layout"]["target_bbox_xyxy"][2]) - 64.0,
                       0.5 * (m["layout"]["target_bbox_xyxy"][1] + m["layout"]["target_bbox_xyxy"][3]) - 64.0)
            for m in v3_rows_meta
        ])), 1),
    }
    (out_dir / "v3_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
