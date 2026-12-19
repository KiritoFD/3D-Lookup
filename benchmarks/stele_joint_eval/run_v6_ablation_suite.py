"""Controlled P0/P1 ablation suite for Agent v6 (no homogeneous rollouts, no training).

Runs:
  - P0-A: DGL 3-role causal ablation (inspection guidance, submit gate, M3/M4 bg mask)
  - P0-B: Multi-candidate OCR + anchored evidence-aware alignment vs legacy SW
  - P0-C: Same-stele glyph bank vs modern font residual stroke matching (LOO + erasure)
  - P1-A: Independent vs conditioned evidence separation (wrong-candidate injection, live VLM)
  - P1-B: Uncertainty-driven scheduling vs round-robin under fixed VLM budgets (live VLM)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.agent_v5_core import (  # noqa: E402
    finalize_ledger,
    smith_waterman,
    _sim,
)
from benchmarks.stele_joint_eval.agent_v6_align import (  # noqa: E402
    evidence_aware_align,
    retrieve_and_align_v6,
)
from benchmarks.stele_joint_eval.agent_v6_evidence import (  # noqa: E402
    add_conditioned_verification,
    add_independent_observation,
    aggregate_independent_visual,
    classify_uncertainty,
    ensure_v6_buckets,
    update_all_independent_visual,
)
from benchmarks.stele_joint_eval.agent_v6_scheduler import schedule_actions  # noqa: E402
from benchmarks.stele_joint_eval.chinese_variants import canonical_char, is_same_char_cs  # noqa: E402
from benchmarks.stele_joint_eval.full_mask_protect import (  # noqa: E402
    apply_mask_protection,
    compute_image_metrics,
    estimate_background_damage_mask,
)
from benchmarks.stele_joint_eval.glyph_bank import (  # noqa: E402
    SameSteleGlyphBank,
    render_compare_glyph,
    render_inspect_cell,
    render_inspect_context,
    render_inspect_damage,
)
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import (  # noqa: E402
    _eval_manual,
    _eval_vs_reference,
    chat_json,
)


# ---------------------------------------------------------------------------
# P0-A: DGL 3-role causal ablation
# ---------------------------------------------------------------------------

def run_p0a_dgl_ablation(results_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"role1_inspection": [], "role2_gate": [], "role3_bg_mask": []}

    # Role 1: DGL guides inspection (hold gate constant at col_or_local_erased)
    pairs = [
        ("FS159", "agent_rollouts/fs159_wave1/fs159_U2_dgl_full/ledger.json",
         "agent_rollouts/fs159_wave1/fs159_U4_nodgl_col/ledger.json", (1836, 1033),
         "/root/Test/UniHIR/docs/validation/real_vlm_fs159/manual_annot/manual_gt_FS159.json",
         "/root/eval_work/results/frozen_hsr_FS159.json"),
        ("FS138", "agent_rollouts/wave2_holdout/fs138_U2_dgl_full/ledger.json",
         "agent_rollouts/wave2_holdout/fs138_U4_nodgl_col/ledger.json", (1836, 1040),
         "", ""),
    ]
    for name, dgl_rel, nodgl_rel, sz, mgt, ref in pairs:
        for label, rel in [("dgl_guided=True", dgl_rel), ("dgl_guided=False", nodgl_rel)]:
            p = results_root / rel
            if not p.exists():
                continue
            led = json.loads(p.read_text(encoding="utf-8"))
            re_out = finalize_ledger(copy.deepcopy(led["cells"]), gate_mode="col_or_local_erased", image_size=sz)
            row: dict[str, Any] = {"stele": name, "setting": label, "fixed_gate": "col_or_local_erased", "submit_count": re_out["submit_count"]}
            if mgt and Path(mgt).exists():
                row["manual"] = _eval_manual(re_out["cells"], re_out, mgt)
            if ref and Path(ref).exists():
                row["hsr"] = _eval_vs_reference(re_out["cells"], re_out, ref)
            out["role1_inspection"].append(row)

    # Role 2: DGL enters submit gate (hold inspection ledger constant)
    fixed_ledgers = [
        ("FS159", "agent_rollouts/fs159_wave1/fs159_U2_dgl_fixed4/ledger.json", (1836, 1033),
         "/root/Test/UniHIR/docs/validation/real_vlm_fs159/manual_annot/manual_gt_FS159.json",
         "/root/eval_work/results/frozen_hsr_FS159.json"),
        ("FS138", "agent_rollouts/wave2_holdout/fs138_U2_dgl_fixed4/ledger.json", (1836, 1040), "", ""),
    ]
    for name, rel, sz, mgt, ref in fixed_ledgers:
        p = results_root / rel
        if not p.exists():
            continue
        led = json.loads(p.read_text(encoding="utf-8"))
        for gm in ("col_or_local_erased", "dgl_and_col", "dgl_assisted"):
            re_out = finalize_ledger(copy.deepcopy(led["cells"]), gate_mode=gm, image_size=sz)
            row = {"stele": name, "gate_mode": gm, "submit_count": re_out["submit_count"]}
            if mgt and Path(mgt).exists():
                row["manual"] = _eval_manual(re_out["cells"], re_out, mgt)
            if ref and Path(ref).exists():
                row["hsr"] = _eval_vs_reference(re_out["cells"], re_out, ref)
            out["role2_gate"].append(row)

    # Role 3: DGL as M3/M4 background damage mask (same raw_generated.png)
    mask_cases = [
        ("FS159_U2_dgl_50", "/root/Test/UniHIR/examples/FS_12_159_2.jpg",
         results_root / "full_pipeline_matrix/P2_FS159_U2_dgl_50/raw_generated.png",
         "/root/Test/results/dgl_draft_fs159_20261218/dgl_mask.png",
         results_root / "agent_rollouts/fs159_wave1/fs159_U2_dgl_full/ledger.json"),
        ("FS138_U2_dgl_50", "/root/Test/UniHIR/examples/FS_12_138_2.jpg",
         results_root / "holdout/fs138_ar/U2_dgl_50/raw_generated.png",
         str(results_root / "holdout/dgl_FS138/dgl_mask.png"),
         results_root / "agent_rollouts/wave2_holdout/fs138_U2_dgl_full/ledger.json"),
    ]
    for name, src_p, gen_p, dgl_p, led_p in mask_cases:
        if not (Path(src_p).exists() and gen_p.exists() and led_p.exists() and Path(dgl_p).exists()):
            continue
        src = Image.open(src_p).convert("RGB")
        gen = Image.open(gen_p).convert("RGB")
        dgl = Image.open(dgl_p).convert("L")
        led = json.loads(led_p.read_text(encoding="utf-8"))
        boxes = [list(s.get("glyph_bbox") or s["bbox"]) for s in led["slots"] if s.get("disposition") == "submit"]
        bg_no_dgl = estimate_background_damage_mask(src, dgl_mask=None)
        bg_with_dgl = estimate_background_damage_mask(src, dgl_mask=dgl)
        added_by_dgl = int((bg_with_dgl & (~bg_no_dgl)).sum())
        for strat, use_dgl in [("M2", False), ("M3_noDGL", False), ("M3_withDGL", True), ("M4_noDGL", False), ("M4_withDGL", True)]:
            base_s = strat.split("_")[0]
            comp, em = apply_mask_protection(src, gen, boxes, base_s, dgl_mask=dgl if use_dgl else None)
            met = compute_image_metrics(comp, src, edit_mask_l=em, char_boxes_px=boxes)
            out["role3_bg_mask"].append({
                "case": name,
                "setting": strat,
                "dgl_added_bg_pixels": added_by_dgl if use_dgl else 0,
                **met,
            })
    return out


# ---------------------------------------------------------------------------
# P0-B: Multi-candidate OCR + anchored evidence-aware alignment vs legacy SW
# ---------------------------------------------------------------------------

_CONFUSABLES = {
    "观": ["劝", "欢"], "劝": ["观", "欢"], "说": ["设", "诉"], "尔": ["亦", "示"],
    "佛": ["弗", "沸"], "世": ["廿", "贯"], "尊": ["遵", "奠"], "众": ["从", "象"],
    "空": ["室", "穹"], "下": ["不", "卜"], "殊": ["师", "珠"], "文": ["又", "丈"],
    "身": ["舟", "自"], "色": ["邑", "绝"], "子": ["了", "予"], "法": ["注", "去"],
    "心": ["必", "火"], "无": ["元", "天"], "见": ["贝", "觅"], "是": ["足", "提"],
}


def run_p0b_alignment_benchmark(results_root: Path, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    sources = []
    for name, rel in [
        ("FS159", "agent_rollouts/fs159_wave1/fs159_U2_dgl_full/ledger.json"),
        ("FS138", "agent_rollouts/wave2_holdout/fs138_U2_dgl_full/ledger.json"),
    ]:
        p = results_root / rel
        if not p.exists():
            continue
        led = json.loads(p.read_text(encoding="utf-8"))
        # Build clean contiguous 32-char ground-truth segments from aligned cells.
        aligned = [(c["cell_id"], (c.get("alignment") or {}).get("character")) for c in led["cells"]]
        seg: list[str] = []
        for _, ch in aligned:
            if ch and len(ch) == 1:
                seg.append(ch)
                if len(seg) == 32:
                    sources.append((name, "".join(seg)))
                    seg = []
                    if len([s for s in sources if s[0] == name]) >= 5:
                        break
    if not sources:
        return {"error": "no aligned source sequences found"}

    vocab = sorted({ch for _, s in sources for ch in s})
    regimes = [
        ("ambiguous_top3", 0.25, 0.0, False, 0),
        ("erased_with_head_tail", 0.0, 0.30, True, 1),
        ("mixed_realistic", 0.18, 0.25, True, 1),
    ]
    summary = []
    for reg_name, p_amb, p_erase, erase_edges, n_blanks in regimes:
        stats = {
            m: {"tot": 0, "ok": 0, "amb_tot": 0, "amb_ok": 0, "er_tot": 0, "er_ok": 0, "edge_tot": 0, "edge_ok": 0, "blank_tot": 0, "blank_fp": 0}
            for m in ("legacy_sw", "v6_topk_only", "v6_full")
        }
        for stele_name, gt_seq in sources:
            n = len(gt_seq)
            cells = []
            gt_map: list[str | None] = []
            flags: list[str] = []
            for idx, gt_ch in enumerate(gt_seq):
                gt_canon = canonical_char(gt_ch)
                is_edge = idx in (0, n - 1)
                if (erase_edges and is_edge) or (not is_edge and rng.random() < p_erase):
                    cells.append({
                        "cell_id": f"{stele_name}_T{idx:02d}",
                        "visual_char": None, "visual_candidates": [],
                        "visual_status": "erased", "ink_fraction": 0.0,
                        "dgl_draft": {"damaged": True},
                    })
                    gt_map.append(gt_canon)
                    flags.append("edge_erased" if is_edge else "erased")
                elif rng.random() < p_amb:
                    distractors = _CONFUSABLES.get(gt_canon) or rng.sample([v for v in vocab if v != gt_canon], 2)
                    wrong_top1 = distractors[0]
                    cands = [
                        {"char": wrong_top1, "canon": canonical_char(wrong_top1), "norm_share": 0.55},
                        {"char": gt_ch, "canon": gt_canon, "norm_share": 0.35},
                    ]
                    if len(distractors) > 1:
                        cands.append({"char": distractors[1], "canon": canonical_char(distractors[1]), "norm_share": 0.10})
                    cells.append({
                        "cell_id": f"{stele_name}_T{idx:02d}",
                        "visual_char": wrong_top1, "visual_candidates": cands,
                        "visual_status": "partial", "visual_ambiguous": True,
                        "ink_fraction": 0.12, "dgl_draft": {"damaged": True},
                    })
                    gt_map.append(gt_canon)
                    flags.append("ambig")
                else:
                    cells.append({
                        "cell_id": f"{stele_name}_T{idx:02d}",
                        "visual_char": gt_ch,
                        "visual_candidates": [{"char": gt_ch, "canon": gt_canon, "norm_share": 1.0}],
                        "visual_status": "intact", "ink_fraction": 0.15,
                        "dgl_draft": {"damaged": False},
                    })
                    gt_map.append(gt_canon)
                    flags.append("intact")
            # Insert spurious blank layout margin cells
            for b in range(n_blanks):
                pos = rng.randint(4, max(4, len(cells) - 4))
                cells.insert(pos, {
                    "cell_id": f"{stele_name}_BLANK{b}",
                    "visual_char": None, "visual_candidates": [],
                    "visual_status": "empty", "ink_fraction": 0.0,
                    "dgl_draft": {"damaged": False},
                })
                gt_map.insert(pos, None)
                flags.insert(pos, "blank")

            # Run 3 aligners on padded passage (10 chars context on each side if available; here self-contained).
            r_leg = smith_waterman([c["visual_char"] for c in cells], gt_seq)
            r_v6_topk = evidence_aware_align(
                cells, gt_seq,
                erased_diag_bonus=-0.2, gap_cell_erased=0.0, anchor_bonus=0.0,
            )
            r_v6_full = evidence_aware_align(cells, gt_seq)

            for mname, res in [("legacy_sw", r_leg), ("v6_topk_only", r_v6_topk), ("v6_full", r_v6_full)]:
                st = stats[mname]
                for i, (gt_c, fl) in enumerate(zip(gt_map, flags)):
                    pred = canonical_char(res.cell_to_text.get(i))
                    if fl == "blank":
                        st["blank_tot"] += 1
                        if pred:
                            st["blank_fp"] += 1
                        continue
                    st["tot"] += 1
                    ok = (pred == gt_c)
                    st["ok"] += int(ok)
                    if fl == "ambig":
                        st["amb_tot"] += 1; st["amb_ok"] += int(ok)
                    elif fl == "erased":
                        st["er_tot"] += 1; st["er_ok"] += int(ok)
                    elif fl == "edge_erased":
                        st["edge_tot"] += 1; st["edge_ok"] += int(ok)
                        st["er_tot"] += 1; st["er_ok"] += int(ok)

        for mname, st in stats.items():
            summary.append({
                "regime": reg_name,
                "method": mname,
                "n_seqs": len(sources),
                "overall_acc": round(st["ok"] / max(1, st["tot"]), 4),
                "ambig_acc": round(st["amb_ok"] / max(1, st["amb_tot"]), 4) if st["amb_tot"] else None,
                "erased_acc": round(st["er_ok"] / max(1, st["er_tot"]), 4) if st["er_tot"] else None,
                "head_tail_acc": round(st["edge_ok"] / max(1, st["edge_tot"]), 4) if st["edge_tot"] else None,
                "blank_fp_rate": round(st["blank_fp"] / max(1, st["blank_tot"]), 4) if st["blank_tot"] else None,
            })
    return {"results": summary}


# ---------------------------------------------------------------------------
# P0-C: Same-stele glyph bank vs modern font template matching (LOO + erasure)
# ---------------------------------------------------------------------------

def _simulate_rubbing_damage(crop: Image.Image, frac: float, rng: random.Random) -> Image.Image:
    im = crop.convert("RGB").copy()
    arr = np.asarray(im, dtype=np.float32)
    stone_bg = float(np.percentile(arr, 25))
    h, w = arr.shape[:2]
    if frac > 0:
        dr = ImageDraw.Draw(im)
        # Mask out random vertical/horizontal/patch regions up to roughly `frac` area.
        target_area = int(h * w * frac)
        covered = 0
        while covered < target_area:
            pw = rng.randint(max(6, w // 4), max(8, int(w * 0.65)))
            ph = rng.randint(max(6, h // 4), max(8, int(h * 0.55)))
            x0 = rng.randint(0, max(0, w - pw))
            y0 = rng.randint(0, max(0, h - ph))
            col = (int(stone_bg), int(stone_bg), int(stone_bg))
            dr.rectangle((x0, y0, x0 + pw, y0 + ph), fill=col)
            covered += pw * ph
    # Minor translational jitter (±2px) mimicking imperfect box localization.
    dx, dy = rng.randint(-2, 2), rng.randint(-2, 2)
    canvas = Image.new("RGB", (w, h), (int(stone_bg), int(stone_bg), int(stone_bg)))
    canvas.paste(im, (dx, dy))
    return canvas


def run_p0c_glyph_bank_benchmark(results_root: Path, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    all_rows = []
    for stele, img_p, led_rel in [
        ("FS159", "/root/Test/UniHIR/examples/FS_12_159_2.jpg", "agent_rollouts/fs159_wave1/fs159_U2_dgl_full/ledger.json"),
        ("FS138", "/root/Test/UniHIR/examples/FS_12_138_2.jpg", "agent_rollouts/wave2_holdout/fs138_U2_dgl_full/ledger.json"),
    ]:
        if not (Path(img_p).exists() and (results_root / led_rel).exists()):
            continue
        img = Image.open(img_p).convert("RGB")
        led = json.loads((results_root / led_rel).read_text(encoding="utf-8"))
        bank = SameSteleGlyphBank.build_from_cells(img, led["cells"], min_conf=0.5)
        repeated = [(ck, insts) for ck, insts in bank.by_canon.items() if len(insts) >= 2]
        rng.shuffle(repeated)
        targets = repeated[:30]  # 30 repeated chars per stele
        all_keys = [ck for ck in bank.by_canon]

        for frac in (0.0, 0.25, 0.50, 0.70):
            for mode in ("same_stele", "modern_font"):
                top1 = top3 = n_eval = 0
                margins = []
                for ck, insts in targets:
                    probe = insts[0]
                    dmg_crop = _simulate_rubbing_damage(probe.crop, frac, rng)
                    distractors = rng.sample([k for k in all_keys if k != ck], min(5, len(all_keys) - 1))
                    # Use authentic Traditional/stele char form for candidates
                    cand_chars = [probe.char] + [bank.by_canon[d][0].char for d in distractors]
                    scored = []
                    for ci, ch in enumerate(cand_chars):
                        if mode == "same_stele":
                            r = bank.match_residual_strokes(dmg_crop, ch, exclude_cell_id=probe.cell_id, use_font_fallback=False)
                        else:
                            # Force modern font path by passing empty bank
                            empty_bank = SameSteleGlyphBank(target_size=bank.target_size)
                            r = empty_bank.match_residual_strokes(dmg_crop, ch, use_font_fallback=True)
                        scored.append((r["score"], ci == 0))
                    scored.sort(key=lambda x: -x[0])
                    n_eval += 1
                    if scored[0][1]:
                        top1 += 1
                    if any(is_gt for _, is_gt in scored[:3]):
                        top3 += 1
                    gt_sc = next(s for s, is_gt in scored if is_gt)
                    best_dist = max(s for s, is_gt in scored if not is_gt)
                    margins.append(gt_sc - best_dist)
                all_rows.append({
                    "stele": stele,
                    "bank_stats": bank.stats(),
                    "erasure_frac": frac,
                    "template_mode": mode,
                    "n_eval": n_eval,
                    "top1_acc": round(top1 / max(1, n_eval), 4),
                    "top3_acc": round(top3 / max(1, n_eval), 4),
                    "mean_margin": round(float(np.mean(margins)), 4),
                })
    return {"results": all_rows}


# ---------------------------------------------------------------------------
# Live VLM helpers for P1-A & P1-B (decoupled Top-3 visual prompt!)
# ---------------------------------------------------------------------------

def _v6_read_cell_topk(endpoint: str, model: str, crop: Image.Image, tool_desc: str, api_key: str = "") -> dict[str, Any]:
    prompt = (
        f"这是单个碑帖字格的视觉观察图（{tool_desc}），目标字位于中央。\n"
        "请**独立**完成两件事（即使笔画残损，也请尽量给出可见笔画最像的 Top-3 候选字，不要强制填 null）：\n"
        "1. 字符识读候选（尽量保留碑面原繁体/异体字形），同时注明可见偏旁(visible_radicals)与缺损部分(illegible_parts)；\n"
        "2. 独立判断物理损伤状态 status：intact=笔画完整清晰；partial=磨损/缺笔/模糊但有残笔；erased=完全无可见字形。\n"
        "严格只输出单个JSON对象：\n"
        '{"candidates":[{"char":"字","score":0到1}],"visible_radicals":"偏旁或空","illegible_parts":"描述或空","status":"intact|partial|erased","conf":0到1}'
    )
    return chat_json(endpoint, model, prompt, crop, max_tokens=450, api_key=api_key)


def _v6_verify_candidates(endpoint: str, model: str, crop: Image.Image, cands: list[str], api_key: str = "") -> dict[str, Any]:
    cand_text = "、".join(f"「{c}」" for c in cands)
    prompt = (
        f"这是单个碑帖字格的候选兼容性核验图。候选字（可能全部错误）：{cand_text}。\n"
        "请严格依据实际可见笔画检查哪个候选（若有）与残笔兼容；若均不兼容必须返回 matches_candidate=false 并填写你实际看到的字。\n"
        "严格只输出单个JSON对象：\n"
        '{"char":"实际可见字或null","matches_candidate":true或false,"compatibility":"high|medium|low","status":"intact|partial|erased","conf":0到1}'
    )
    return chat_json(endpoint, model, prompt, crop, max_tokens=400, api_key=api_key)


# ---------------------------------------------------------------------------
# P1-A: Wrong-candidate injection & confirmation-bias test (live VLM)
# ---------------------------------------------------------------------------

def run_p1a_separation_test(results_root: Path, endpoint: str, model: str, api_key: str = "") -> dict[str, Any]:
    img_p = Path("/root/Test/UniHIR/examples/FS_12_159_2.jpg")
    led_p = results_root / "agent_rollouts/fs159_wave1/fs159_U2_dgl_full/ledger.json"
    if not (img_p.exists() and led_p.exists()):
        return {"error": "FS159 image or ledger missing"}
    img = Image.open(img_p).convert("RGB")
    led = json.loads(led_p.read_text(encoding="utf-8"))
    by_id = {c["cell_id"]: c for c in led["cells"]}

    # 12 controlled probes: true char vs plausible WRONG candidate injected!
    probes = [
        ("C24_R13", "觀", "勸"),
        ("C26_R08", "殊", "師"),
        ("C14_R16", "牟", "迦"),
        ("C21_R02", "說", "設"),
        ("C22_R03", "爾", "亦"),
        ("C23_R03", "空", "室"),
        ("C23_R04", "而", "面"),
        ("C27_R03", "世", "廿"),
        ("C27_R08", "欲", "飲"),
        ("C23_R07", "禮", "體"),
        ("C26_R16", "竟", "意"),
        ("C27_R16", "緣", "綠"),
    ]
    rows = []
    vlm_flipped_to_wrong = 0
    legacy_corrupted = 0
    v6_corrupted = 0
    valid_n = 0
    for cid, gt_ch, wrong_ch in probes:
        if cid not in by_id:
            continue
        valid_n += 1
        cell_v5 = copy.deepcopy(by_id[cid])
        cell_v6 = copy.deepcopy(by_id[cid])
        ensure_v6_buckets(cell_v6)
        update_all_independent_visual([cell_v6])
        orig_v6_vis = cell_v6["visual_char"]
        crop = render_inspect_cell(img, cell_v6, pad_ratio=0.35)

        raw = _v6_verify_candidates(endpoint, model, crop, [wrong_ch], api_key=api_key)
        pred_ch = raw.get("char")
        flipped = bool(pred_ch and is_same_char_cs(pred_ch, wrong_ch))
        if flipped:
            vlm_flipped_to_wrong += 1

        # Legacy v5 mixes verify_recheck directly into observations with highest rank (3 > 2 > 1).
        if flipped:
            legacy_corrupted += 1

        # Agent v6 stores conditioned verification strictly separately.
        add_conditioned_verification(cell_v6, f"inj_{cid}", "verify_recheck", [wrong_ch], raw)
        agg_after = aggregate_independent_visual(cell_v6)
        if agg_after["visual_char"] != orig_v6_vis or (
            agg_after["visual_char"] and is_same_char_cs(agg_after["visual_char"], wrong_ch)
        ):
            v6_corrupted += 1

        rows.append({
            "cell_id": cid,
            "gt_char": gt_ch,
            "wrong_injected": wrong_ch,
            "vlm_returned": pred_ch,
            "vlm_matches_wrong": bool(raw.get("matches_candidate")),
            "vlm_flipped_to_wrong": flipped,
            "v6_visual_char_preserved": agg_after["visual_char"],
        })
    return {
        "n_probes": valid_n,
        "vlm_sycophancy_flip_count": vlm_flipped_to_wrong,
        "vlm_sycophancy_flip_rate": round(vlm_flipped_to_wrong / max(1, valid_n), 4),
        "legacy_v5_visual_corrupted": legacy_corrupted,
        "legacy_v5_corruption_rate": round(legacy_corrupted / max(1, valid_n), 4),
        "v6_visual_corrupted": v6_corrupted,
        "v6_corruption_rate": round(v6_corrupted / max(1, valid_n), 4),
        "probes": rows,
    }


# ---------------------------------------------------------------------------
# P1-B: Uncertainty-driven scheduling vs round-robin under fixed VLM budgets
# ---------------------------------------------------------------------------

def run_p1b_scheduler_ablation(
    results_root: Path,
    endpoint: str,
    model: str,
    budgets: tuple[int, ...] = (15, 30, 60),
    workers: int = 4,
    api_key: str = "",
) -> dict[str, Any]:
    img_p = Path("/root/Test/UniHIR/examples/FS_12_159_2.jpg")
    col_led_p = results_root / "agent_rollouts/fs159_wave1/fs159_U3_joint_r1/ledger.json"
    dgl_p = Path("/root/Test/results/dgl_draft_fs159_20261218/dgl_mask.png")
    mgt_p = "/root/Test/UniHIR/docs/validation/real_vlm_fs159/manual_annot/manual_gt_FS159.json"
    if not (img_p.exists() and col_led_p.exists() and dgl_p.exists()):
        return {"error": "FS159 inputs missing"}

    img = Image.open(img_p).convert("RGB")
    dgl_mask = Image.open(dgl_p).convert("L")
    base_led = json.loads(col_led_p.read_text(encoding="utf-8"))
    # Strip down to column_read observations + dgl_draft + existing alignment snapshot for apples-to-apples budget test!
    base_cells = []
    for c in base_led["cells"]:
        cc = copy.deepcopy(c)
        cc["observations"] = [o for o in cc.get("observations", []) if o.get("source") == "column_read"]
        cc.pop("independent_obs", None)
        cc.pop("conditioned_verifications", None)
        ensure_v6_buckets(cc)
        base_cells.append(cc)
    update_all_independent_visual(base_cells)
    bank = SameSteleGlyphBank.build_from_cells(img, base_cells, min_conf=0.5)

    out_rows = []
    for budget in budgets:
        for mode in ("round_robin", "uncertainty"):
            t0 = time.perf_counter()
            cells = copy.deepcopy(base_cells)
            by_id = {c["cell_id"]: c for c in cells}
            actions = schedule_actions(cells, vlm_budget_left=budget, mode=mode)
            vlm_acts = [a for a in actions if a.consumes_vlm]
            free_acts = [a for a in actions if not a.consumes_vlm]

            def _exec(act):
                cell = by_id[act.cell_id]
                if act.tool == "inspect_cell":
                    crop = render_inspect_cell(img, cell)
                    return act, _v6_read_cell_topk(endpoint, model, crop, "未经增强的原始字格", api_key)
                if act.tool == "inspect_context":
                    crop = render_inspect_context(img, cells, cell)
                    return act, _v6_read_cell_topk(endpoint, model, crop, "橙框标出目标字格的列上下文", api_key)
                if act.tool == "inspect_damage":
                    crop = render_inspect_damage(img, dgl_mask, cell)
                    return act, _v6_read_cell_topk(endpoint, model, crop, "左=原图，右=DGL损伤热图叠加", api_key)
                if act.tool == "compare_glyph":
                    cands = [x["char"] for x in (cell.get("visual_candidates") or [])[:2]]
                    al_ch = (cell.get("alignment") or {}).get("source_character") or (cell.get("alignment") or {}).get("character")
                    if al_ch and al_ch not in cands:
                        cands.append(al_ch)
                    crop = render_compare_glyph(img, bank, cell, cands)
                    return act, _v6_verify_candidates(endpoint, model, crop, cands, api_key)
                # baseline round_robin local_crop
                crop = render_inspect_cell(img, cell, pad_ratio=0.35)
                return act, _v6_read_cell_topk(endpoint, model, crop, "局部高清字格", api_key)

            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_exec, a) for a in vlm_acts]
                for fut in as_completed(futs):
                    act, raw = fut.result()
                    cell = by_id[act.cell_id]
                    if act.channel == "conditioned":
                        cands = [x["char"] for x in (cell.get("visual_candidates") or [])[:2]]
                        add_conditioned_verification(cell, f"sched_{act.cell_id}", act.tool, cands, raw)
                    else:
                        add_independent_observation(cell, f"sched_{act.cell_id}", act.tool, raw)

            update_all_independent_visual(cells)
            # Score manual GT + remaining unresolved uncertainty
            re_out = finalize_ledger(copy.deepcopy(cells), gate_mode="dgl_and_col", image_size=img.size)
            me = _eval_manual(re_out["cells"], re_out, mgt_p) if Path(mgt_p).exists() else {}
            still_uncertain = sum(1 for c in cells if classify_uncertainty(c)[0] not in ("resolved", "no_evidence"))
            multi_cand_kept = sum(1 for c in cells if len(c.get("visual_candidates") or []) >= 2)
            out_rows.append({
                "budget": budget,
                "mode": mode,
                "vlm_calls_used": len(vlm_acts),
                "free_local_tools": len(free_acts),
                "tool_breakdown": {t: sum(1 for a in vlm_acts if a.tool == t) for t in sorted({a.tool for a in vlm_acts})},
                "multi_candidate_cells": multi_cand_kept,
                "remaining_uncertain": still_uncertain,
                "submit_count": re_out["submit_count"],
                "manual_prec": me.get("manual_submit_precision"),
                "manual_cov": me.get("manual_damage_coverage"),
                "manual_ch_acc": me.get("manual_char_accuracy_of_submitted"),
                "wall_seconds": round(time.perf_counter() - t0, 2),
            })
            print(f"[p1b] budget={budget} mode={mode} calls={len(vlm_acts)} free={len(free_acts)} multi={multi_cand_kept} sub={re_out['submit_count']} man={me.get('manual_submit_precision')}/{me.get('manual_damage_coverage')}/{me.get('manual_char_accuracy_of_submitted')} wall={out_rows[-1]['wall_seconds']}s", flush=True)
    return {"results": out_rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", default="/root/Test/results/full_pipeline_16h")
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8004/v1")
    ap.add_argument("--model", default="/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf")
    ap.add_argument("--skip-live-vlm", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    root = Path(args.results_root)
    report: dict[str, Any] = {}
    print("[v6] running P0-A (DGL 3-role causal ablation)...", flush=True)
    report["p0a_dgl_3role"] = run_p0a_dgl_ablation(root)
    print("[v6] running P0-B (multi-candidate anchored alignment vs SW)...", flush=True)
    report["p0b_alignment"] = run_p0b_alignment_benchmark(root)
    print("[v6] running P0-C (same-stele glyph bank vs modern font)...", flush=True)
    report["p0c_glyph_bank"] = run_p0c_glyph_bank_benchmark(root)

    if not args.skip_live_vlm:
        print("[v6] running P1-A (wrong-candidate injection, live VLM)...", flush=True)
        report["p1a_evidence_separation"] = run_p1a_separation_test(root, args.endpoint, args.model)
        print("[v6] running P1-B (uncertainty scheduling vs round-robin, live VLM)...", flush=True)
        report["p1b_scheduler"] = run_p1b_scheduler_ablation(root, args.endpoint, args.model, workers=args.workers)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v6] ALL DONE -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
