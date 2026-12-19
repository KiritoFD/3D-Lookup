"""Agent v7 CPU controlled suite:
  1. C1: >=1,200 alignment stress tests (long windows 256/1024/4096, OCR ambig 10/20/40%,
     consecutive erasures 1/3/5, layout shifts, similar passages, out-of-corpus).
  2. B1/B2: 800 strictly paired same-stele glyph & damage-diagnosis tests (G0/G1/G2/G3,
     frozen target/damage/shuffled candidates, ties -> uncertain, exact pixel Mask IoU/F1).
  3. 12 controlled damaged rubbing pages (+ 2 unmodified negative controls) from FS159 & FS138
     with exact pixel damage_mask.png and per-cell GT.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.agent_v5_core import smith_waterman  # noqa: E402
from benchmarks.stele_joint_eval.agent_v7_align import find_topk_distinct_paths  # noqa: E402
from benchmarks.stele_joint_eval.chinese_variants import canonical_char  # noqa: E402
from benchmarks.stele_joint_eval.glyph_bank_v7 import GlyphBankV7  # noqa: E402

_CONFUSABLES = {
    "观": ["劝", "欢"], "劝": ["观", "欢"], "说": ["设", "诉"], "尔": ["亦", "示"],
    "佛": ["弗", "沸"], "世": ["廿", "贯"], "尊": ["遵", "奠"], "众": ["从", "象"],
    "空": ["室", "穹"], "下": ["不", "卜"], "殊": ["师", "珠"], "文": ["又", "丈"],
    "身": ["舟", "自"], "色": ["邑", "绝"], "子": ["了", "予"], "法": ["注", "去"],
    "心": ["必", "火"], "无": ["元", "天"], "见": ["贝", "觅"], "是": ["足", "提"],
    "如": ["始", "知"], "来": ["未", "束"], "生": ["主", "牛"], "一": ["二", "十"],
}


def _make_damage_patch(crop: Image.Image, dmg_type: str, severity: float, rng: random.Random) -> tuple[Image.Image, np.ndarray]:
    """Apply deterministic synthetic rubbing damage and return (damaged_rgb, exact_gt_mask_bool)."""
    im = crop.convert("RGB").copy()
    arr = np.asarray(im, dtype=np.float32)
    h, w = arr.shape[:2]
    stone_bg = float(np.percentile(arr, 25))
    mask_im = Image.new("L", (w, h), 0)
    mdr = ImageDraw.Draw(mask_im)
    dr = ImageDraw.Draw(im)

    if severity > 0:
        if dmg_type == "stroke_missing":
            area = int(h * w * severity)
            cov = 0
            while cov < area:
                pw = rng.randint(max(5, w // 4), max(7, int(w * 0.6)))
                ph = rng.randint(max(5, h // 4), max(7, int(h * 0.5)))
                x0 = rng.randint(0, max(0, w - pw))
                y0 = rng.randint(0, max(0, h - ph))
                c = int(stone_bg)
                dr.rectangle((x0, y0, x0 + pw, y0 + ph), fill=(c, c, c))
                mdr.rectangle((x0, y0, x0 + pw, y0 + ph), fill=255)
                cov += pw * ph
        elif dmg_type == "occlusion":
            area = int(h * w * min(0.55, severity * 0.8))
            cov = 0
            while cov < area:
                pw = rng.randint(max(6, w // 4), max(8, int(w * 0.5)))
                ph = rng.randint(max(6, h // 4), max(8, int(h * 0.5)))
                x0 = rng.randint(0, max(0, w - pw))
                y0 = rng.randint(0, max(0, h - ph))
                c = int(min(245, float(np.percentile(arr, 96))))
                dr.ellipse((x0, y0, x0 + pw, y0 + ph), fill=(c, c, c))
                mdr.ellipse((x0, y0, x0 + pw, y0 + ph), fill=255)
                cov += int(pw * ph * 0.78)
        elif dmg_type == "blur":
            blurred = im.filter(ImageFilter.GaussianBlur(radius=1.0 + severity * 3.0))
            im = blurred
            mdr.rectangle((0, 0, w - 1, h - 1), fill=255)
        elif dmg_type == "speckle_noise":
            np_rng = np.random.default_rng(rng.randint(0, 10**9))
            noise = np_rng.normal(0.0, 20.0 + severity * 60.0, size=arr.shape)
            noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
            im = Image.fromarray(noisy)
            mdr.rectangle((0, 0, w - 1, h - 1), fill=255)

    # Small translation jitter (±2px) shared identically across G0..G3!
    dx, dy = rng.randint(-2, 2), rng.randint(-2, 2)
    if dx != 0 or dy != 0:
        c = int(stone_bg)
        out_im = Image.new("RGB", (w, h), (c, c, c))
        out_im.paste(im, (dx, dy))
        out_m = Image.new("L", (w, h), 0)
        out_m.paste(mask_im, (dx, dy))
        im, mask_im = out_im, out_m
    return im, (np.asarray(mask_im, dtype=np.uint8) > 127)


# ---------------------------------------------------------------------------
# 1. C1: >=1,200 CPU Alignment Stress Tests
# ---------------------------------------------------------------------------

def run_c1_alignment_stress(results_root: Path, n_tests: int = 1200, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    # Build a rich real sutra character pool from FS159 & FS138 aligned sequences.
    pool_chars = []
    for rel in (
        "agent_rollouts/fs159_wave1/fs159_U2_dgl_full/ledger.json",
        "agent_rollouts/wave2_holdout/fs138_U2_dgl_full/ledger.json",
    ):
        p = results_root / rel
        if p.exists():
            led = json.loads(p.read_text(encoding="utf-8"))
            pool_chars.extend([canonical_char((c.get("alignment") or {}).get("character")) for c in led["cells"] if (c.get("alignment") or {}).get("character")])
    pool = "".join(ch for ch in pool_chars if ch)
    if len(pool) < 200:
        pool = "觀佛三昧海經卷九念佛故十方諸佛常立其前為說正法此人即為能生三世諸如來種何況具足念佛色身如來亦有無量法身十力無畏三昧解脫" * 8
    # Repeat pool to support 4096-char long windows.
    while len(pool) < 5000:
        pool += pool
    vocab = sorted(set(pool))

    scenarios = [
        "long_256", "long_1024", "long_4096",
        "ambig_10", "ambig_20", "ambig_40",
        "consec_erase_1", "consec_erase_3", "consec_erase_5",
        "layout_shift", "duplicate_passage", "out_of_corpus",
    ]
    per_sc = max(1, n_tests // len(scenarios))
    agg = {sc: {m: defaultdict(int) for m in ("legacy_sw", "v7_semiglobal")} for sc in scenarios}
    t0 = time.perf_counter()

    for sc in scenarios:
        for _ in range(per_sc):
            q_len = 24
            win_len = 256 if sc != "long_1024" and sc != "long_4096" else (1024 if sc == "long_1024" else 4096)
            base_off = rng.randint(0, len(pool) - win_len - 1)
            window = pool[base_off:base_off + win_len]
            if sc == "duplicate_passage":
                # Inject a near-duplicate copy 120 chars later with 2 differing chars.
                pos_gt = rng.randint(15, 60)
                gt_seq = window[pos_gt:pos_gt + q_len]
                alt = list(gt_seq)
                alt[5] = rng.choice([v for v in vocab if v != alt[5]])
                alt[14] = rng.choice([v for v in vocab if v != alt[14]])
                w_list = list(window)
                dup_pos = min(win_len - q_len - 1, pos_gt + 120)
                w_list[dup_pos:dup_pos + q_len] = alt
                window = "".join(w_list)
            else:
                pos_gt = rng.randint(12, max(12, win_len - q_len - 12))
                gt_seq = window[pos_gt:pos_gt + q_len]

            # Build perturbed cells
            p_amb = 0.10 if sc == "ambig_10" else (0.20 if sc == "ambig_20" else (0.40 if sc == "ambig_40" else 0.10))
            er_run = 1 if sc == "consec_erase_1" else (3 if sc == "consec_erase_3" else (5 if sc == "consec_erase_5" else 0))
            erase_set = set()
            if er_run > 0:
                es = rng.randint(2, q_len - er_run - 2)
                erase_set.update(range(es, es + er_run))
            elif sc != "out_of_corpus":
                # light random erasure
                for idx in range(q_len):
                    if rng.random() < 0.08:
                        erase_set.add(idx)

            cells = []
            gt_offs: list[int | None] = []
            gt_chars: list[str | None] = []
            flags: list[str] = []
            for idx, ch in enumerate(gt_seq):
                if idx in erase_set:
                    cells.append({
                        "cell_id": f"C{idx}", "ink_fraction": 0.0,
                        "visual_char": None, "visual_candidates": [],
                        "v7_state": {"occupancy": "occupied", "integrity": "severe_missing"},
                    })
                    flags.append("erased")
                elif rng.random() < p_amb:
                    ds = _CONFUSABLES.get(ch) or rng.sample([v for v in vocab if v != ch], 2)
                    wrong = ds[0]
                    cands = [{"char": wrong, "canon": wrong, "norm_share": 0.55}, {"char": ch, "canon": ch, "norm_share": 0.40}]
                    cells.append({
                        "cell_id": f"C{idx}", "ink_fraction": 0.12,
                        "visual_char": wrong, "visual_candidates": cands,
                        "visual_ambiguous": True,
                        "v7_state": {"occupancy": "occupied", "integrity": "partial_stroke"},
                    })
                    flags.append("ambig")
                else:
                    cells.append({
                        "cell_id": f"C{idx}", "ink_fraction": 0.15,
                        "visual_char": ch, "visual_candidates": [{"char": ch, "canon": ch, "norm_share": 1.0}],
                        "v7_state": {"occupancy": "occupied", "integrity": "intact"},
                    })
                    flags.append("intact")
                gt_offs.append(pos_gt + idx)
                gt_chars.append(ch)

            if sc == "layout_shift":
                # Insert 1 genuine blank margin cell & delete 1 char cell at random interior spot
                bpos = rng.randint(5, 16)
                cells.insert(bpos, {
                    "cell_id": "BLANK", "ink_fraction": 0.0,
                    "visual_char": None, "visual_candidates": [],
                    "v7_state": {"occupancy": "blank_margin", "integrity": "unknown"},
                })
                gt_offs.insert(bpos, None)
                gt_chars.insert(bpos, None)
                flags.insert(bpos, "blank")

            if sc == "out_of_corpus":
                # Replace target window with unrelated shuffled/different text
                alt_chars = [rng.choice([v for v in vocab if v != gt_seq[k % len(gt_seq)]]) for k in range(win_len)]
                window = "".join(alt_chars)

            # Run Legacy SW
            sw = smith_waterman([c["visual_char"] for c in cells], window)
            sw_offs = {ci: tj for ci, tj in sw.pairs}
            # Run v7 anchored semi-global banded DP
            paths = find_topk_distinct_paths(cells, window, doc_id="win", k=2, min_separation=16, band_width=24)
            v7 = paths[0] if paths else None
            # Reject OOC if anchor ratio < 0.30 or score/n < 0.35
            v7_rejected = (v7 is None) or (v7.anchor_ratio < 0.30) or ((v7.score / max(1, len(cells))) < 0.35)
            sw_rejected = sw.score < (0.65 * len(cells))

            if sc == "out_of_corpus":
                agg[sc]["legacy_sw"]["ooc_tot"] += 1
                agg[sc]["legacy_sw"]["ooc_rej"] += int(sw_rejected)
                agg[sc]["v7_semiglobal"]["ooc_tot"] += 1
                agg[sc]["v7_semiglobal"]["ooc_rej"] += int(v7_rejected)
                continue

            for mname, mp_ch, mp_off, rej in [
                ("legacy_sw", sw.cell_to_text, sw_offs, False),
                ("v7_semiglobal", v7.cell_to_text if (v7 and not v7_rejected) else {}, v7.cell_to_offset if (v7 and not v7_rejected) else {}, v7_rejected),
            ]:
                st = agg[sc][mname]
                for i, (gc, go, fl) in enumerate(zip(gt_chars, gt_offs, flags)):
                    pc = mp_ch.get(i)
                    po = mp_off.get(i)
                    if fl == "blank":
                        st["blank_tot"] += 1
                        st["blank_fp"] += int(pc is not None)
                        continue
                    st["tot"] += 1
                    st["ok"] += int(pc == gc)
                    st["off_ok"] += int(po == go)
                    if fl == "erased":
                        st["er_tot"] += 1; st["er_ok"] += int(pc == gc)
                    elif fl == "ambig":
                        st["amb_tot"] += 1; st["amb_ok"] += int(pc == gc)

    rows = []
    for sc in scenarios:
        for mname in ("legacy_sw", "v7_semiglobal"):
            st = agg[sc][mname]
            if sc == "out_of_corpus":
                rows.append({
                    "scenario": sc, "method": mname, "n_tests": st["ooc_tot"],
                    "ooc_reject_rate": round(st["ooc_rej"] / max(1, st["ooc_tot"]), 4),
                })
            else:
                rows.append({
                    "scenario": sc, "method": mname, "n_tests": per_sc,
                    "char_acc": round(st["ok"] / max(1, st["tot"]), 4),
                    "offset_acc": round(st["off_ok"] / max(1, st["tot"]), 4),
                    "erased_acc": round(st["er_ok"] / max(1, st["er_tot"]), 4) if st["er_tot"] else None,
                    "ambig_acc": round(st["amb_ok"] / max(1, st["amb_tot"]), 4) if st["amb_tot"] else None,
                    "blank_fp_rate": round(st["blank_fp"] / max(1, st["blank_tot"]), 4) if st["blank_tot"] else None,
                })
    return {"total_tests": per_sc * len(scenarios), "wall_s": round(time.perf_counter() - t0, 2), "results": rows}


# ---------------------------------------------------------------------------
# 2. B1/B2: 800 strictly paired same-stele glyph & damage-mask tests (G0-G3)
# ---------------------------------------------------------------------------

def run_b1_b2_paired_glyph(results_root: Path, seed: int = 42) -> dict[str, Any]:
    """Strictly paired: frozen target, frozen damaged image, frozen shuffled 6 candidates; ties -> uncertain."""
    rng = random.Random(seed)
    rows = []
    mask_evals = []
    total_trials = 0

    for stele, img_p, led_rel in [
        ("FS159", "/root/Test/UniHIR/examples/FS_12_159_2.jpg", "agent_rollouts/fs159_wave1/fs159_U2_dgl_full/ledger.json"),
        ("FS138", "/root/Test/UniHIR/examples/FS_12_138_2.jpg", "agent_rollouts/wave2_holdout/fs138_U2_dgl_full/ledger.json"),
    ]:
        if not (Path(img_p).exists() and (results_root / led_rel).exists()):
            continue
        img = Image.open(img_p).convert("RGB")
        led = json.loads((results_root / led_rel).read_text(encoding="utf-8"))
        bank = GlyphBankV7.build_from_cells(img, led["cells"], min_conf=0.50)
        repeated = [(ck, insts) for ck, insts in bank.by_canon.items() if len(insts) >= 2]
        rng.shuffle(repeated)
        targets = repeated[:25]
        all_keys = list(bank.by_canon.keys())

        # 25 chars * 4 damage types * 4 severities? Use 25 chars * 4 dmg_types = 100 paired trials per stele x 4 methods = 800!
        specs = [
            ("stroke_missing", 0.35),
            ("stroke_missing", 0.60),
            ("occlusion", 0.35),
            ("speckle_noise", 0.50),
        ]
        # Pre-generate FROZEN paired dataset!
        frozen = []
        for ck, insts in targets:
            probe = insts[0]
            for dt, sev in specs:
                dmg_crop, gt_mask = _make_damage_patch(probe.crop, dt, sev, rng)
                dist_keys = rng.sample([k for k in all_keys if k != ck], min(5, len(all_keys) - 1))
                cands = [(probe.char, True)] + [(bank.by_canon[d][0].char, False) for d in dist_keys]
                rng.shuffle(cands)  # random order — NEVER fixed at index 0!
                frozen.append((probe.cell_id, probe.char, dt, sev, dmg_crop, gt_mask, cands))

        for dt, sev in specs:
            subset = [f for f in frozen if f[2] == dt and f[3] == sev]
            for method in ("G0", "G1", "G2", "G3"):
                top1 = top3 = unc = 0
                margins = []
                for cid, gt_ch, _, _, dmg_crop, _, cands in subset:
                    scored = []
                    for ch, is_gt in cands:
                        res = bank.score_candidate(dmg_crop, ch, method=method, exclude_cell_id=cid)
                        scored.append((res["score"], is_gt))
                    total_trials += 1
                    valid = [(s, g) for s, g in scored if s is not None]
                    if len(valid) < 2:
                        unc += 1
                        continue
                    valid.sort(key=lambda x: -x[0])
                    # Ties strictly counted as UNCERTAIN (not correct!)
                    if abs(valid[0][0] - valid[1][0]) < 1e-4:
                        unc += 1
                    else:
                        if valid[0][1]:
                            top1 += 1
                    if any(g for _, g in valid[:3]) and sum(1 for s, _ in valid if s >= valid[min(2, len(valid) - 1)][0]) <= 3:
                        top3 += 1
                    gt_s = next((s for s, g in valid if g), None)
                    dist_s = [s for s, g in valid if not g]
                    if gt_s is not None and dist_s:
                        margins.append(gt_s - max(dist_s))
                n = len(subset)
                rows.append({
                    "stele": stele, "damage_type": dt, "severity": sev, "method": method,
                    "n_paired": n, "top1": round(top1 / max(1, n), 4),
                    "top3": round(top3 / max(1, n), 4),
                    "uncertain_rate": round(unc / max(1, n), 4),
                    "mean_margin": round(float(np.mean(margins)), 4) if margins else None,
                })

        # B2 Mask IoU / pixel F1 of M_missing (on stroke_missing) & M_extra (on occlusion)
        for dt, sev, map_key in [("stroke_missing", 0.35, "missing"), ("stroke_missing", 0.60, "missing"), ("occlusion", 0.35, "extra")]:
            subset = [f for f in frozen if f[2] == dt and f[3] == sev]
            ious, f1s, abstain = [], [], 0
            for cid, gt_ch, _, _, dmg_crop, gt_mask, _ in subset:
                diag = bank.diagnose_damage(dmg_crop, gt_ch, exclude_cell_id=cid)
                if diag.get("status") != "diagnosed":
                    abstain += 1
                    continue
                pred_m = diag["maps"][map_key]
                th = 0.25 if map_key == "missing" else 0.30
                pb = pred_m >= th
                # Resize exact gt_mask to 64x64 to match map
                gm = np.asarray(Image.fromarray((gt_mask.astype(np.uint8) * 255)).resize(pb.shape[::-1], Image.Resampling.NEAREST)) > 127
                inter = int((pb & gm).sum())
                union = int((pb | gm).sum())
                ps, gs = int(pb.sum()), int(gm.sum())
                ious.append(inter / max(1, union))
                f1s.append((2 * inter) / max(1, ps + gs))
            mask_evals.append({
                "stele": stele, "damage_type": dt, "severity": sev, "map": map_key,
                "n_eval": len(ious), "abstain": abstain,
                "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
                "mean_f1": round(float(np.mean(f1s)), 4) if f1s else 0.0,
            })
    return {"total_paired_evaluations": total_trials, "b1_matching": rows, "b2_damage_maps": mask_evals}


# ---------------------------------------------------------------------------
# 3. Build 12 controlled damaged rubbing pages (+ 2 unmodified negative controls)
# ---------------------------------------------------------------------------

def build_controlled_damaged_pages(results_root: Path, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    out_root = results_root / "v7_controlled_pages"
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = []

    for stele, img_p, led_rel in [
        ("FS159", "/root/Test/UniHIR/examples/FS_12_159_2.jpg", "agent_rollouts/fs159_wave1/fs159_U2_dgl_full/ledger.json"),
        ("FS138", "/root/Test/UniHIR/examples/FS_12_138_2.jpg", "agent_rollouts/wave2_holdout/fs138_U2_dgl_full/ledger.json"),
    ]:
        if not (Path(img_p).exists() and (results_root / led_rel).exists()):
            continue
        img = Image.open(img_p).convert("RGB")
        led = json.loads((results_root / led_rel).read_text(encoding="utf-8"))
        # Negative control (unmodified real page)
        neg_dir = out_root / f"{stele}_neg_control"
        neg_dir.mkdir(parents=True, exist_ok=True)
        img.save(neg_dir / "image.png")
        Image.new("L", img.size, 0).save(neg_dir / "injected_mask.png")
        manifest.append({"id": f"{stele}_neg_control", "stele": stele, "damage_type": "none", "count": 0, "dir": str(neg_dir), "injected_cells": []})

        # Select intact, unflagged, aligned cells as clean injection targets
        intact = [
            c for c in led["cells"]
            if c.get("visual_status") == "intact"
            and not (c.get("dgl_draft") or {}).get("damaged")
            and (c.get("alignment") or {}).get("character")
        ]
        configs = [
            ("stroke_missing", 12, 0.45),
            ("stroke_missing", 24, 0.55),
            ("occlusion", 12, 0.40),
            ("blur", 12, 0.65),
            ("mixed", 16, 0.50),
            ("mixed", 28, 0.60),
        ]
        for dt, count, sev in configs:
            chosen = rng.sample(intact, min(count, len(intact)))
            page = img.copy()
            full_mask = Image.new("L", img.size, 0)
            inj_records = []
            for c in chosen:
                x0, y0, x1, y1 = c["bbox_px"]
                crop = img.crop((x0, y0, x1, y1))
                eff_dt = rng.choice(["stroke_missing", "occlusion", "blur"]) if dt == "mixed" else dt
                d_crop, d_mask = _make_damage_patch(crop, eff_dt, sev, rng)
                page.paste(d_crop, (x0, y0))
                full_mask.paste(Image.fromarray((d_mask.astype(np.uint8) * 255)), (x0, y0))
                inj_records.append({
                    "cell_id": c["cell_id"],
                    "bbox_px": c["bbox_px"],
                    "gt_char": (c.get("alignment") or {}).get("source_character") or (c.get("alignment") or {}).get("character"),
                    "damage_type": eff_dt,
                })
            pid = f"{stele}_{dt}_{count}"
            pd = out_root / pid
            pd.mkdir(parents=True, exist_ok=True)
            page.save(pd / "image.png")
            full_mask.save(pd / "injected_mask.png")
            (pd / "injected_gt.json").write_text(json.dumps({"id": pid, "stele": stele, "damage_type": dt, "cells": inj_records}, ensure_ascii=False, indent=2), encoding="utf-8")
            manifest.append({"id": pid, "stele": stele, "damage_type": dt, "count": len(inj_records), "dir": str(pd), "injected_cells": inj_records})

    mp = out_root / "manifest.json"
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"pages_built": len(manifest), "manifest_path": str(mp)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", default="/root/Test/results/full_pipeline_16h")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.results_root)

    out = {}
    print("[v7-cpu] 1/3 running C1 1,200 alignment stress tests...", flush=True)
    out["c1_alignment_stress"] = run_c1_alignment_stress(root, n_tests=1200)
    print(f"  done {out['c1_alignment_stress']['total_tests']} tests in {out['c1_alignment_stress']['wall_s']}s", flush=True)

    print("[v7-cpu] 2/3 running B1/B2 800 strictly paired glyph tests...", flush=True)
    out["b1_b2_paired_glyph"] = run_b1_b2_paired_glyph(root)
    print(f"  done {out['b1_b2_paired_glyph']['total_paired_evaluations']} paired evals", flush=True)

    print("[v7-cpu] 3/3 building 12 controlled damaged rubbing pages + 2 negative controls...", flush=True)
    out["controlled_pages"] = build_controlled_damaged_pages(root)
    print(f"  built {out['controlled_pages']['pages_built']} pages", flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v7-cpu] ALL DONE -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
