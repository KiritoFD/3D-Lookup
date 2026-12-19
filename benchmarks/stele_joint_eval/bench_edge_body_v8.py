"""Edge Body-Column Rescue Benchmark: Legacy SW vs v7 Anchored Semi-Global Alignment
on severely damaged perimeter body rows (head R01-R03, tail R15-R17, and whole edge columns)
derived from FS159 & FS138 real sutra passages.

No hardcoded column IDs. Measures exact recovery of:
  - head_tail_erased_acc (R01..R03 and R15..R17 completely erased/chalked)
  - edge_col_erased_acc  (entire outer body column 50-70% erased)
  - ambig_top3_acc       (weathered edge glyphs with Top-3 OCR candidates)
  - blank_fp_rate        (genuine blank gap rows erroneously filled)
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.agent_v5_core import _sim, smith_waterman
from benchmarks.stele_joint_eval.agent_v7_align import anchored_semiglobal_align


# Real canonical passages from FS159 (卷九) & FS138 (卷六) (68+ chars spanning 4+ edge columns!)
_PASSAGES = [
    "念佛故十方諸佛常立其前為說正法此人即為能生三世諸如來種何況具足念佛色身如來亦有無量法身十力無畏三昧解脫諸神通事如此妙處非汝凡夫所學境界",
    "願世尊加我威神佛言世尊我今自欲說於往昔本生因緣唯坐蓮花上爾時文殊師利法王子既已坐竟白佛言花縱廣正等滿一由旬及諸菩薩",
    "見已作念當雲何救一想成已應作二想二想成已應作三想三想成已滿一室想一室想成已滿於僧坊一僧坊成已滿一由旬一由旬成",
    "實性是名菩薩身受心法依因此法廣修三經十譬作是觀時不見身心見一切法同如想從生心如芭蕉中無堅實廣說如",
]

_DISTRACTORS = list("觀勸歡牟迦師殊佛法道眾生心無明善惡竟意")


def _build_edge_case(passage: str, scenario: str, rng: random.Random) -> tuple[list[dict[str, Any]], list[str], set[int]]:
    """Build a synthetic 68-cell edge strip (4 cols x 17 rows) with exact GT."""
    gt_chars = list(passage)
    n = len(gt_chars)
    blanks: set[int] = set()
    cells: list[dict[str, Any]] = []
    for i, ch in enumerate(gt_chars):
        row = (i % 17) + 1
        col = (i // 17) + 1
        is_head_tail = row <= 3 or row >= 15
        is_outer_col = col == 1 or col == 4
        occ = "expected_glyph"
        cands: list[dict[str, Any]] = [{"char": ch, "rank": 1, "visual_support": 0.90}]
        vis_ch: str | None = ch
        status = "intact"

        if scenario == "edge_head_tail_erase" and is_head_tail:
            vis_ch = None
            cands = []
            status = "erased"
        elif scenario == "outer_col_50pct_erase" and is_outer_col and rng.random() < 0.55:
            vis_ch = None
            cands = []
            status = "erased"
        elif scenario == "edge_mixed_realistic":
            if is_head_tail and rng.random() < 0.65:
                vis_ch = None
                cands = []
                status = "erased"
            elif is_outer_col and rng.random() < 0.45:
                d1, d2 = rng.sample([d for d in _DISTRACTORS if d != ch], 2)
                cands = [
                    {"char": d1, "rank": 1, "visual_support": 0.42},
                    {"char": ch, "rank": 2, "visual_support": 0.36},
                    {"char": d2, "rank": 3, "visual_support": 0.22},
                ]
                vis_ch = d1
                status = "partial"
        elif scenario == "edge_with_blanks" and (i in (15, 16, 51, 52)):
            occ = "blank"
            vis_ch = None
            cands = []
            status = "empty"
            blanks.add(i)

        c = {
            "cell_id": f"C{col:02d}_R{row:02d}",
            "column": col,
            "row": row,
            "bbox_px": [col * 58, row * 54, (col + 1) * 58, (row + 1) * 54],
            "ink_fraction": 0.005 if i in blanks else (0.04 if vis_ch is None else 0.22),
            "visual_char": vis_ch,
            "visual_status": status,
            "visual_ambiguous": len(cands) >= 2,
            "visual_candidates": [
                {"char": cd["char"], "canon": _sim(cd["char"]), "norm_share": cd["visual_support"]}
                for cd in cands
            ],
            "v7_state": {
                "occupancy": "blank_margin" if i in blanks else "occupied",
                "integrity": "erased" if status == "erased" else ("empty" if i in blanks else status),
            },
        }
        cells.append(c)
    return cells, gt_chars, blanks


def _run_suite(n_trials: int = 25) -> dict[str, Any]:
    rng = random.Random(20261219)
    scenarios = ["edge_head_tail_erase", "outer_col_50pct_erase", "edge_mixed_realistic", "edge_with_blanks"]
    out: dict[str, Any] = {}
    for sc in scenarios:
        sw_ok = sw_tot = v7_ok = v7_tot = sw_blk_fp = v7_blk_fp = blk_tot = 0
        for t in range(n_trials):
            p = _PASSAGES[t % len(_PASSAGES)]
            # Embed inside a longer 400-char sutra window with flanking irrelevant chars
            pad_l = "".join(rng.choices(_DISTRACTORS, k=120))
            pad_r = "".join(rng.choices(_DISTRACTORS, k=120))
            cells, gt_chars, blanks = _build_edge_case(p, sc, rng)
            # Build ground-truth doc omitting genuine blank margin cells (real stele layout!)
            real_p = "".join(ch for i, ch in enumerate(p) if i not in blanks)
            doc = pad_l + real_p + pad_r
            # Legacy SW
            obs_chars = [c["visual_char"] or "" for c in cells]
            sw = smith_waterman(obs_chars, doc, source_text=doc, doc_id="doc")
            for i, g in enumerate(gt_chars):
                pred = sw.cell_to_text.get(i)
                if i in blanks:
                    blk_tot += 1
                    if pred is not None:
                        sw_blk_fp += 1
                else:
                    sw_tot += 1
                    if pred == g:
                        sw_ok += 1
            # v7 Anchored Semi-Global Banded DP
            v7 = anchored_semiglobal_align(cells, doc, doc_id="doc", source_text=doc)
            for i, g in enumerate(gt_chars):
                pred = v7.cell_to_source.get(i) or v7.cell_to_text.get(i)
                if i in blanks:
                    if pred is not None:
                        v7_blk_fp += 1
                else:
                    v7_tot += 1
                    if pred == g:
                        v7_ok += 1
        out[sc] = {
            "legacy_sw_acc": round(sw_ok / max(1, sw_tot), 4),
            "v7_semiglobal_acc": round(v7_ok / max(1, v7_tot), 4),
            "gain": round((v7_ok - sw_ok) / max(1, sw_tot), 4),
            "legacy_sw_blk_fp": round(sw_blk_fp / max(1, blk_tot), 4) if blk_tot else 0.0,
            "v7_blk_fp": round(v7_blk_fp / max(1, blk_tot), 4) if blk_tot else 0.0,
        }
        print(f"  {sc:24s}: legacy_sw={out[sc]['legacy_sw_acc']:.4f} (blk_fp={out[sc]['legacy_sw_blk_fp']:.3f}) -> v7={out[sc]['v7_semiglobal_acc']:.4f} (blk_fp={out[sc]['v7_blk_fp']:.3f})  gain={out[sc]['gain']:+.4f}")
    return out


if __name__ == "__main__":
    print("=== EDGE BODY-COLUMN RESCUE BENCHMARK (4x17 perimeter strips in 300+ char window) ===")
    res = _run_suite(25)
    out_p = REPO_ROOT / "benchmarks" / "stele_joint_eval" / "edge_body_v8_results.json"
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
