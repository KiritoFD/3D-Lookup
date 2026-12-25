"""Track 2.3: Epigraphic Evidence Ethics & Zero-Corpus Blind Benchmark.

Part A (HSR50, 50 pages, 4,953 damaged chars):
  Zero-leak Same-Stele Variant Consistency — learns per-stele & per-volume
  orthographic/variant mappings (e.g. 說->説, 教->敎, 藏->蔵) strictly from
  intact high-confidence AutoHDR cells on the SAME stele/volume (NEVER GT),
  and measures exact Unicode variant recovery & precision on damaged slots.

Part B (manifest_read_300, 300 non-corpus damaged chars):
  Three-State Physical Output Contract (PRESERVE / RECOVERABLE / ABSTAIN □)
  comparing 5 orthogonal reliability signals under strict 5-fold CV:
    P0_none           : Forced guessing (100% coverage)
    P1_vlm_conf       : VLM self-reported confidence alone
    P2_ocr_p1         : AutoHDR top-1 probability alone
    P3_yd_phys        : Pure YD physical geometry (d_full, prv_full, r_full) alone
    P4_joint_contract : Physical YD + AutoHDR + VLM consensus gate
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/Test")
from benchmarks.stele_joint_eval.run_hirbench_stage3 import _trad_eq

LABELS_DIR = Path("/root/Downloads/FPHDR_ACL2025/FPHDR/labels")
REAL490_PAGES = Path("/root/bagel_exp/fphdr_ours_1223/real490/pages")
V3_DIR = Path("/root/bagel_exp/ggl_exp/yd_plus_vlm_v3")
DIRB_DIR = Path("/root/bagel_exp/ggl_exp/dirB_reading")
OUT_DIR = Path("/root/bagel_exp/ggl_exp/epigraphy_ethics_v4")


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def run_part_a_same_stele_variant() -> dict:
    """Zero-leak Same-Stele & Same-Volume Variant Consistency on HSR50."""
    top5_data = json.loads((V3_DIR / "top5_taisho_and_yd_gaps.json").read_text(encoding="utf-8"))
    taisho_maps = top5_data["taisho_maps"]
    c4_npz = np.load(V3_DIR / "C4_hsr50_tta_yd_p5new.npz", allow_pickle=True)
    hsr_stems = sorted(taisho_maps.keys())

    # Collect per-page cell observations: (cell_id, bbox, c_taisho, top1, p1, top5, c4_prob, gt_char, gt_grade)
    page_cells = {}
    for stem in hsr_stems:
        tmap = taisho_maps[stem].get("map", {})
        ocr_list = json.loads((REAL490_PAGES / stem / "stage3_ocr_align" / "autohdr_ocr.json").read_text(encoding="utf-8"))
        ocr_by_id = {x["cell_id"]: x for x in ocr_list}
        fused_obj = json.loads((REAL490_PAGES / stem / "stage3_ocr_align" / "fused_cells.json").read_text(encoding="utf-8"))
        fused = fused_obj["cells"] if isinstance(fused_obj, dict) else fused_obj
        lbl = json.loads((LABELS_DIR / f"{stem}.json").read_text(encoding="utf-8"))
        gt_chars = [
            {
                "bbox": [float(c["x"]), float(c["y"]), float(c["x"]) + float(c["w"]), float(c["y"]) + float(c["h"])],
                "txt": c.get("txt", ""),
                "grade": c.get("grade"),
            }
            for c in lbl.get("chars", [])
        ]

        cells = []
        for fc in fused:
            cid = fc["cell_id"]
            bbox = fc.get("bbox_px") or fc.get("bbox")
            o = ocr_by_id.get(cid, {})
            t10 = o.get("top10_chars", [])
            p10 = o.get("top10_probs", [])
            top1 = t10[0] if t10 else ""
            p1 = float(p10[0]) if p10 else 0.0
            c4p = float(fc.get("blue_frac", 0.0))

            # Match to GT strictly for evaluation (NEVER used to build variant maps!)
            best_iou, best_gt = 0.0, None
            for g in gt_chars:
                v = _iou(bbox, g["bbox"])
                if v > best_iou:
                    best_iou, best_gt = v, g
            gt_txt = best_gt["txt"] if (best_gt and best_iou >= 0.30) else None
            gt_grade = best_gt["grade"] if (best_gt and best_iou >= 0.30) else None

            cells.append({
                "cell_id": cid,
                "bbox": bbox,
                "c_taisho": tmap.get(cid, ""),
                "top1": top1,
                "p1": p1,
                "top5": t10[:5],
                "c4_prob": c4p,
                "gt_txt": gt_txt,
                "gt_grade": gt_grade,
            })
        page_cells[stem] = cells

    # Build zero-leak variant maps from INTACT high-conf cells ONLY (p1 >= 0.85, c4_prob < 0.30)
    def build_variant_map(cell_lists: list[list[dict]], min_obs: int, min_ratio: float, require_trad_eq: bool) -> dict[str, str]:
        obs_counts: dict[str, Counter] = defaultdict(Counter)
        for cl in cell_lists:
            for c in cl:
                ct = c["c_taisho"]
                t1 = c["top1"]
                if not ct or not t1 or len(ct) != 1 or len(t1) != 1:
                    continue
                if c["p1"] >= 0.85 and c["c4_prob"] < 0.30:
                    obs_counts[ct][t1] += 1
        vmap = {}
        for ct, cnt in obs_counts.items():
            tot = sum(cnt.values())
            best_ch, best_n = cnt.most_common(1)[0]
            if best_ch == ct:
                continue
            if best_n < min_obs or (best_n / tot) < min_ratio:
                continue
            if require_trad_eq and not _trad_eq(ct, best_ch):
                continue
            vmap[ct] = best_ch
        return vmap

    # Group pages by volume prefix (e.g., FS_13)
    by_vol = defaultdict(list)
    for st in hsr_stems:
        vol = "_".join(st.split("_")[:2])
        by_vol[vol].append(st)

    configs = [
        ("page_strict_ge2", "page", 2, 0.70, False),
        ("page_trad_ge1", "page", 1, 0.70, True),
        ("vol_strict_ge2", "vol", 2, 0.70, False),
        ("vol_strict_ge3", "vol", 3, 0.75, False),
        ("vol_trad_ge2", "vol", 2, 0.70, True),
        ("global_strict_ge3", "global", 3, 0.75, False),
    ]

    # Baseline on Taisho-aligned damaged cells (strict exact Unicode vs _trad_eq)
    dmg_aligned = []
    for st in hsr_stems:
        for c in page_cells[st]:
            if c["c_taisho"] and c["gt_txt"] and c["gt_grade"] in ("light", "medium", "severe"):
                dmg_aligned.append((st, c))

    base_exact = sum(1 for _, c in dmg_aligned if c["c_taisho"] == c["gt_txt"])
    base_trad = sum(1 for _, c in dmg_aligned if _trad_eq(c["c_taisho"], c["gt_txt"]))
    n_dmg = len(dmg_aligned)

    # Audit exact mismatches where _trad_eq is True or Ext-B/variant
    mismatch_pairs = Counter()
    for _, c in dmg_aligned:
        if c["c_taisho"] != c["gt_txt"]:
            mismatch_pairs[(c["c_taisho"], c["gt_txt"])] += 1

    results = {
        "n_hsr50_pages": len(hsr_stems),
        "n_taisho_aligned_damaged": n_dmg,
        "baseline_exact_unicode": {"hit": base_exact, "acc": round(base_exact / max(1, n_dmg), 5)},
        "baseline_trad_eq": {"hit": base_trad, "acc": round(base_trad / max(1, n_dmg), 5)},
        "top20_taisho_vs_gt_mismatches": [
            {"taisho": a, "gt": b, "count": n, "trad_eq": bool(_trad_eq(a, b))}
            for (a, b), n in mismatch_pairs.most_common(20)
        ],
        "policies": {},
    }

    for name, scope, min_obs, min_ratio, req_teq in configs:
        if scope == "global":
            gmap = build_variant_map([page_cells[s] for s in hsr_stems], min_obs, min_ratio, req_teq)
        elif scope == "vol":
            vmaps = {
                vol: build_variant_map([page_cells[s] for s in sts], min_obs, min_ratio, req_teq)
                for vol, sts in by_vol.items()
            }
        else:
            pmaps = {s: build_variant_map([page_cells[s]], min_obs, min_ratio, req_teq) for s in hsr_stems}

        n_changed = 0
        n_fixed_exact = 0
        n_broken_exact = 0
        n_fixed_trad = 0
        n_broken_trad = 0
        fixed_examples = Counter()
        broken_examples = Counter()

        for st, c in dmg_aligned:
            vol = "_".join(st.split("_")[:2])
            mp = gmap if scope == "global" else (vmaps[vol] if scope == "vol" else pmaps[st])
            ct = c["c_taisho"]
            new_c = mp.get(ct, ct)
            if new_c != ct:
                n_changed += 1
                was_ex = ct == c["gt_txt"]
                now_ex = new_c == c["gt_txt"]
                if not was_ex and now_ex:
                    n_fixed_exact += 1
                    fixed_examples[(ct, new_c)] += 1
                elif was_ex and not now_ex:
                    n_broken_exact += 1
                    broken_examples[(ct, new_c, c["gt_txt"])] += 1

                was_tr = _trad_eq(ct, c["gt_txt"])
                now_tr = _trad_eq(new_c, c["gt_txt"])
                if not was_tr and now_tr:
                    n_fixed_trad += 1
                elif was_tr and not now_tr:
                    n_broken_trad += 1

        new_exact = base_exact + n_fixed_exact - n_broken_exact
        new_trad = base_trad + n_fixed_trad - n_broken_trad
        results["policies"][name] = {
            "n_changed": n_changed,
            "fixed_exact": n_fixed_exact,
            "broken_exact": n_broken_exact,
            "net_exact": n_fixed_exact - n_broken_exact,
            "precision_exact": round(n_fixed_exact / max(1, n_changed), 4),
            "new_exact_acc": round(new_exact / max(1, n_dmg), 5),
            "net_trad_eq": n_fixed_trad - n_broken_trad,
            "new_trad_eq_acc": round(new_trad / max(1, n_dmg), 5),
            "top_fixed": [{"from": a, "to": b, "n": n} for (a, b), n in fixed_examples.most_common(10)],
            "top_broken": [{"from": a, "to": b, "gt": g, "n": n} for (a, b, g), n in broken_examples.most_common(5)],
        }
    return results


def _fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 400, lr: float = 0.2) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Simple zero-dependency L2 logistic regression on standardized features."""
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-6)
    Xn = (X - mu) / sd
    w = np.zeros(Xn.shape[1], dtype=np.float64)
    b = 0.0
    n = len(y)
    for _ in range(steps):
        z = np.clip(Xn @ w + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        diff = p - y
        gw = (Xn.T @ diff) / n + (l2 / n) * w
        gb = float(diff.mean())
        w -= lr * gw
        b -= lr * gb
    return w, b, mu, sd


def _pred_logreg(X: np.ndarray, params) -> np.ndarray:
    w, b, mu, sd = params
    z = np.clip(((X - mu) / sd) @ w + b, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def _roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Mann-Whitney U
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def _aurc_and_operating_points(ok: np.ndarray, score: np.ndarray) -> dict:
    """Compute AURC (Area Under Risk-Coverage Curve, lower is better) and selective accuracy."""
    order = np.argsort(-score)
    ok_s = ok[order]
    n = len(ok_s)
    cum_ok = np.cumsum(ok_s)
    ks = np.arange(1, n + 1)
    risks = 1.0 - cum_ok / ks
    aurc = float(risks.mean())
    auc_ok = _roc_auc(ok, score)

    ops = {}
    for cov in (0.90, 0.80, 0.75, 0.70, 0.60, 0.50):
        k = max(1, int(round(n * cov)))
        sel_acc = float(ok_s[:k].mean())
        abstained = ok_s[k:]
        abs_n = len(abstained)
        # Abstain precision = fraction of abstained items that would actually be WRONG if guessed!
        abs_prec = float((1.0 - abstained).mean()) if abs_n > 0 else 0.0
        ops[f"cov_{int(cov*100)}"] = {
            "n_commit": k,
            "n_abstain": abs_n,
            "selective_acc": round(sel_acc, 4),
            "abstain_precision": round(abs_prec, 4),
            "hallucinations_prevented": int((1 - abstained).sum()),
        }
    return {"aurc": round(aurc, 5), "roc_auc_correctness": round(auc_ok, 4), "operating_points": ops}


def run_part_b_non_corpus_abstain() -> dict:
    """Three-State Physical Output Contract (PRESERVE / RECOVERABLE / ABSTAIN) on manifest_read_300."""
    manifest = json.loads((DIRB_DIR / "manifest_read_300.json").read_text(encoding="utf-8"))
    r2 = json.loads((DIRB_DIR / "dirB_round2_rows.json").read_text(encoding="utf-8"))
    b8_by_id = {x["id"]: x for x in r2["B8_full_agent"]}
    b7_by_id = {x["id"]: x for x in r2["B7_stele_vol_mem"]}

    # Cache yd_full npz per pid
    yd_cache = {}
    rows = []
    for item in manifest:
        pid = item["pid"]
        if pid not in yd_cache:
            with np.load(DIRB_DIR / "yd_full" / f"{pid}.npz") as z:
                yd_cache[pid] = {
                    "d": z["d_full"].astype(np.float32),
                    "prv": z["prv_full"].astype(np.float32) / 255.0,
                    "r": z["r_full"].astype(np.float32) / 255.0,
                }
        yd = yd_cache[pid]
        H, W = yd["d"].shape
        x0, y0, x1, y1 = [int(round(v)) for v in item["bbox"]]
        x0, y0 = max(0, min(W - 2, x0)), max(0, min(H - 2, y0))
        x1, y1 = max(x0 + 1, min(W, x1)), max(y0 + 1, min(H, y1))

        d_box = np.clip(yd["d"][y0:y1, x0:x1], 0.0, 3.0)
        prv_box = yd["prv"][y0:y1, x0:x1]
        r_box = yd["r"][y0:y1, x0:x1]

        d_mean = float(d_box.mean())
        d_p90 = float(np.percentile(d_box, 90))
        prv_mean = float(prv_box.mean())
        prv_p90 = float(np.percentile(prv_box, 90))
        r_mean = float(r_box.mean())

        b8 = b8_by_id[item["id"]]
        b7 = b7_by_id[item["id"]]
        probs10 = item.get("probs10", [0.0])
        top10 = item.get("top10", [])
        p1 = float(probs10[0]) if probs10 else 0.0
        p_sum = max(1e-9, sum(probs10))
        ent = -sum((p / p_sum) * math.log(max(1e-9, p / p_sum)) for p in probs10 if p > 0)
        pred_b8 = b8.get("pred", "")
        vlm_in_top1 = 1.0 if (top10 and pred_b8 == top10[0]) else 0.0
        vlm_in_top5 = 1.0 if (pred_b8 in top10[:5]) else 0.0
        b7_b8_agree = 1.0 if (pred_b8 and pred_b8 == b7.get("pred", "")) else 0.0
        vlm_conf = float(b8.get("conf", 0.0) or 0.0)
        ok = int(b8["ok"])

        rows.append({
            "id": item["id"],
            "bucket": item["bucket"],
            "grade": item["grade"],
            "ok": ok,
            "vlm_conf": vlm_conf,
            "p1": p1,
            "ent": ent,
            "vlm_in_top1": vlm_in_top1,
            "vlm_in_top5": vlm_in_top5,
            "b7_b8_agree": b7_b8_agree,
            "d_mean": d_mean,
            "d_p90": d_p90,
            "prv_mean": prv_mean,
            "prv_p90": prv_p90,
            "r_mean": r_mean,
        })

    ok_arr = np.asarray([r["ok"] for r in rows], dtype=np.float64)
    n = len(rows)

    # 5-fold stratified CV (deterministic split by index mod 5 within each ok class)
    folds = np.zeros(n, dtype=np.int64)
    for cls in (0, 1):
        idx = np.where(ok_arr == cls)[0]
        for j, i in enumerate(idx):
            folds[i] = j % 5

    feature_sets = {
        "P1_vlm_conf": ["vlm_conf"],
        "P2_ocr_p1": ["p1", "ent"],
        "P3_yd_phys": ["d_mean", "d_p90", "prv_mean", "prv_p90", "r_mean"],
        "P4_ocr_plus_vlm": ["vlm_conf", "p1", "ent", "vlm_in_top1", "vlm_in_top5", "b7_b8_agree"],
        "P5_joint_yd_ocr_vlm": [
            "vlm_conf", "p1", "ent", "vlm_in_top1", "vlm_in_top5", "b7_b8_agree",
            "d_mean", "d_p90", "prv_mean", "prv_p90", "r_mean",
        ],
    }

    cv_results = {}
    oof_scores = {}
    for pname, cols in feature_sets.items():
        X = np.asarray([[r[c] for c in cols] for r in rows], dtype=np.float64)
        oof = np.zeros(n, dtype=np.float64)
        for f in range(5):
            tr = folds != f
            te = folds == f
            if len(cols) == 1 and pname == "P1_vlm_conf":
                # Raw monotonic VLM confidence (no fitting needed, breaks ties smoothly)
                oof[te] = X[te, 0]
            else:
                params = _fit_logreg(X[tr], ok_arr[tr], l2=2.0)
                oof[te] = _pred_logreg(X[te], params)
        oof_scores[pname] = oof
        cv_results[pname] = _aurc_and_operating_points(ok_arr, oof)

    # Explicit Three-State Physical Epigraphic Contract using OOF P5 probability + YD physical preserve
    p5_oof = oof_scores["P5_joint_yd_ocr_vlm"]
    states = {"PRESERVE_HIGH": [], "RECOVERABLE_CAUTION": [], "ABSTAIN_OBLITERATED": []}
    for i, r in enumerate(rows):
        sc = float(p5_oof[i])
        if sc >= 0.78:
            states["PRESERVE_HIGH"].append(r["ok"])
        elif sc >= 0.48:
            states["RECOVERABLE_CAUTION"].append(r["ok"])
        else:
            states["ABSTAIN_OBLITERATED"].append(r["ok"])

    contract_summary = {}
    for st_name, vals in states.items():
        arr = np.asarray(vals, dtype=np.float64)
        contract_summary[st_name] = {
            "count": len(vals),
            "fraction": round(len(vals) / n, 4),
            "reading_acc": round(float(arr.mean()), 4) if len(vals) else 0.0,
            "error_rate_if_guessed": round(float(1.0 - arr.mean()), 4) if len(vals) else 0.0,
        }

    # Bucket breakdown of committed vs abstained at P5 >= 0.48
    by_bucket = defaultdict(lambda: {"tot": 0, "commit": 0, "commit_ok": 0, "abstain": 0, "abstain_err": 0})
    for i, r in enumerate(rows):
        b = by_bucket[r["bucket"]]
        b["tot"] += 1
        if p5_oof[i] >= 0.48:
            b["commit"] += 1
            b["commit_ok"] += r["ok"]
        else:
            b["abstain"] += 1
            b["abstain_err"] += (1 - r["ok"])
    bucket_report = {
        k: {
            **v,
            "commit_acc": round(v["commit_ok"] / max(1, v["commit"]), 4),
            "abstain_prec": round(v["abstain_err"] / max(1, v["abstain"]), 4),
        }
        for k, v in by_bucket.items()
    }

    return {
        "n_chars": n,
        "baseline_no_abstain": {
            "coverage": 1.0,
            "acc": round(float(ok_arr.mean()), 4),
            "n_errors_hallucinations": int((1 - ok_arr).sum()),
        },
        "cv5_policies": cv_results,
        "three_state_contract_oof": contract_summary,
        "bucket_breakdown_p5_048": bucket_report,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    part_a = run_part_a_same_stele_variant()
    part_b = run_part_b_non_corpus_abstain()
    out = {"part_a_same_stele_variant_hsr50": part_a, "part_b_non_corpus_abstain_300": part_b}
    (OUT_DIR / "epigraphy_ethics_v4_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
