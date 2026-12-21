"""Edge Agent v9: Visually-verified structural edge recovery & alignment modules (CPU-only).

Every component addresses a concrete visual defect uncovered by inspecting high-res ORIG | COND | M4_STELE
triptychs and raw agent trajectories on FS159 & FS138:
  1. `enforce_non_overlapping_cols()`: guarantees 0 horizontal px overlap between adjacent columns per row
     (fixes FS159 C28 <-> C27 9-19px tilt overlap slicing '言' off '說/於/往/昔').
  2. `bridge_anchored_gaps_v9()`: restores single-char OCR misread SW-hijacks inside fixed-grid columns
     whenever `delta_cells == delta_sutra` between two visually confirmed anchors
     (fixes FS159 C27 R10 '生->於' and recovers all 6 missed weathered chars '往昔本生因緣').
  3. `find_terminal_extrapolations_v9()` & `filter_terminal_extrapolation_v9()`: prevents boundary
     extrapolation from hallucinating sutra chars past the real carved end of a stele column onto blank stone
     (eliminates fake '佛告' on FS159 C28_R08..R09 while keeping real damaged trailing chars intact).
  4. `place_title_dp_v9()`: anchors title/juan/leaf characters directly onto real carved-ink vertical peaks
     instead of uniform row-snapping (eliminates FS138 C01 '二' ~25px offset / double-'二' ghost).
  5. `enforce_colophon_collinearity_v9()`: snaps outlier colophon glyphs onto a robust linear phrase axis
     (fixes FS159 C29 '別' +7px drift, FS138 C29 '駕' -5px & '元' +6px).
  6. `clamp_uniform_glyph_boxes_v9()`: clamps stretched row glyph boxes (e.g. FS138 R10 63px -> ~56px).
  7. `extract_json_tolerant()`: repairs common VLM truncated JSON strings (fixes C28 'Unterminated string').
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Callable

import numpy as np
from PIL import Image

from benchmarks.stele_joint_eval.agent_v5_core import _sim
from benchmarks.stele_joint_eval.chinese_variants import prefer_traditional_glyph
from benchmarks.stele_joint_eval.edge_agent_v8 import align_chars_to_peaks_dp


def char_match_score(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b or _sim(a) == _sim(b):
        return 1.0
    return 0.0


# ---------------------------------------------------------------------------
# 1. Non-Overlapping Elastic Column Boundaries
# ---------------------------------------------------------------------------

def enforce_non_overlapping_cols(
    cells: list[dict[str, Any]],
    *,
    image_width: int | None = None,
    min_width: int = 12,
) -> int:
    """Split any horizontally overlapping adjacent cell bboxes per row at their midpoint.

    Returns the number of overlap pairs fixed.
    """
    by_row: dict[int, list[dict[str, Any]]] = {}
    for c in cells:
        by_row.setdefault(int(c["row"]), []).append(c)
    fixed = 0
    for r_cells in by_row.values():
        r_cells.sort(key=lambda c: 0.5 * (c["bbox_px"][0] + c["bbox_px"][2]))
        for k in range(len(r_cells) - 1):
            lc, rc = r_cells[k], r_cells[k + 1]
            lx0, ly0, lx1, ly1 = [int(v) for v in lc["bbox_px"]]
            rx0, ry0, rx1, ry1 = [int(v) for v in rc["bbox_px"]]
            if lx1 > rx0:
                mid = max(lx0 + min_width, min(rx1 - min_width, (lx1 + rx0) // 2))
                if image_width is not None:
                    mid = max(0, min(int(image_width), mid))
                lc["bbox_px"] = [lx0, ly0, mid, ly1]
                rc["bbox_px"] = [mid, ry0, rx1, ry1]
                fixed += 1
    return fixed


# ---------------------------------------------------------------------------
# 2. Anchored Gap-Bridge Realignment (Fixes SW-Hijack on Damaged Edge Columns)
# ---------------------------------------------------------------------------

def _is_anchor_cell(c: dict[str, Any], min_sim: float = 0.85) -> bool:
    al = c.get("alignment") or {}
    ach = str(al.get("character") or "").strip()
    vch = str(c.get("visual_char") or "").strip()
    if len(ach) != 1 or len(vch) != 1 or vch in ("□", "?", "口"):
        return False
    if al.get("alignment_method") == "boundary_extrapolate":
        return False
    return char_match_score(vch, ach) >= min_sim


def _resolve_doc_pos(al: dict[str, Any]) -> int | None:
    if al.get("char_offset") is not None:
        return int(al["char_offset"])
    if al.get("text_offset") is not None:
        return int(al["text_offset"])
    return None


def _build_clean_sutra_map(raw_text: str) -> tuple[str, list[int]]:
    """Strip punctuation/whitespace from sutra text and return (clean_chars, raw_offsets)."""
    keep = []
    offs = []
    for idx, ch in enumerate(raw_text):
        if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf":
            keep.append(ch)
            offs.append(idx)
    return "".join(keep), offs


def bridge_anchored_gaps_v9(
    cells: list[dict[str, Any]],
    doc_text: str,
    *,
    doc_id: str | None = None,
    max_gap: int = 12,
    same_col_only: bool = True,
) -> list[dict[str, Any]]:
    """Bridge interior unaligned/hijacked spans between two visually confirmed anchors.

    Physical invariant: in a carved regular-grid stele, between two high-confidence anchors
    `cells[i]` and `cells[j]` mapped to sutra positions `p_i` and `p_j`, if
    `clean_gap == cell_gap` (`p_j - p_i - 1 == j - i - 1`), every interior slot `k in (i, j)`
    maps uniquely 1-to-1 to the canonical sutra character!

    Fixes FS159 C27 where a single misread (`於` -> `生`) hijacked SW to jump +4 chars ahead,
    leaving `往昔本生因緣` unaligned (`no_alignment` / `non_unique_alignment`).
    """
    if not cells or not doc_text:
        return []
    ordered = sorted(cells, key=lambda c: (int(c["column"]), int(c["row"])))
    clean_s, _raw_offs = _build_clean_sutra_map(doc_text)
    if not clean_s:
        return []

    # Locate anchor positions inside clean_s using their exact surrounding anchor string when possible.
    # Supports both explicit `clean_index` / `sutra_index` OR exact matching via unique local substring!
    def _find_anchor_clean_idx(pos: int, ch: str, prev_ci: int | None = None, prev_pos: int | None = None) -> int | None:
        # First check explicit offset from alignment metadata if present
        al = ordered[pos].get("alignment") or {}
        raw_p = _resolve_doc_pos(al)
        if raw_p is not None and 0 <= raw_p < len(doc_text):
            if char_match_score(doc_text[raw_p], ch) >= 0.85:
                ci = sum(1 for k in range(raw_p) if "\u4e00" <= doc_text[k] <= "\u9fff" or "\u3400" <= doc_text[k] <= "\u4dbf")
                if 0 <= ci < len(clean_s) and char_match_score(clean_s[ci], ch) >= 0.85:
                    return ci
        # Fallback: locate via local context + monotonic reading-order consistency bonus
        lo = max(0, pos - 4)
        hi = min(len(ordered), pos + 5)
        ctx_chars = []
        rel_idx = pos - lo
        for k in range(lo, hi):
            ck = str(ordered[k].get("visual_char") or (ordered[k].get("alignment") or {}).get("character") or "")
            ctx_chars.append(ck if len(ck) == 1 else "?")
        best_c = None
        best_sc = -1.0
        exact_hits = []
        for ci in range(len(clean_s)):
            if char_match_score(clean_s[ci], ch) < 0.85:
                continue
            exact_hits.append(ci)
            sc = 0.0
            for d in range(-4, 5):
                if d == 0:
                    continue
                qi = rel_idx + d
                si = ci + d
                if 0 <= qi < len(ctx_chars) and 0 <= si < len(clean_s) and ctx_chars[qi] != "?":
                    if char_match_score(clean_s[si], ctx_chars[qi]) >= 0.85:
                        sc += 1.0
            # Tie-break repeated Buddhist chars ('佛', '念', '如') toward exact reading-order stride!
            if prev_ci is not None and prev_pos is not None:
                if (ci - prev_ci) == (pos - prev_pos):
                    sc += 1.5
                elif ci > prev_ci and (ci - prev_ci) <= (pos - prev_pos) + 4:
                    sc += 0.4
            if sc > best_sc:
                best_sc = sc
                best_c = ci
        if best_sc >= 1.0:
            return best_c
        return exact_hits[0] if len(exact_hits) == 1 else None

    # Build anchors list using context-only scoring first (no wrong anchor cascading!),
    # then snap any ambiguous repeated-char anchor onto the column's majority offset `median(ci - pos)`.
    from collections import Counter
    anchors: list[tuple[int, int, dict[str, Any]]] = []
    for i, c in enumerate(ordered):
        if not _is_anchor_cell(c):
            continue
        ach = str((c.get("alignment") or {}).get("character") or "")
        ci = _find_anchor_clean_idx(i, ach, prev_ci=None, prev_pos=None)
        if ci is not None:
            anchors.append((i, ci, c))

    # Snap ambiguous/skipped repeated-char anchor cells onto the column's majority offset `mode(ci - pos)`
    if len(anchors) >= 2:
        by_col_a: dict[int, list[int]] = {}
        for ii, cii, cc in anchors:
            by_col_a.setdefault(int(cc["column"]), []).append(cii - ii)
        col_mode = {cid: Counter(vals).most_common(1)[0][0] for cid, vals in by_col_a.items() if vals}
        seen_idx = {ii for ii, _, _ in anchors}
        for idx_a, (ii, cii, cc) in enumerate(anchors):
            mode_off = col_mode.get(int(cc["column"]))
            if mode_off is None or (cii - ii) == mode_off:
                continue
            exp_ci = ii + mode_off
            ach = str((cc.get("alignment") or {}).get("character") or "")
            if 0 <= exp_ci < len(clean_s) and char_match_score(clean_s[exp_ci], ach) >= 0.85:
                anchors[idx_a] = (ii, exp_ci, cc)
        # Recover any isolated anchor cell skipped earlier because it occurred >=2 times in clean_s
        for i, c in enumerate(ordered):
            if i in seen_idx or not _is_anchor_cell(c):
                continue
            mode_off = col_mode.get(int(c["column"]))
            if mode_off is None:
                continue
            exp_ci = i + mode_off
            ach = str((c.get("alignment") or {}).get("character") or "")
            if 0 <= exp_ci < len(clean_s) and char_match_score(clean_s[exp_ci], ach) >= 0.85:
                anchors.append((i, exp_ci, c))
        anchors.sort(key=lambda t: t[0])

    # Walk anchor pairs (allowing up to 2 isolated hijacked interior anchors to be bridged over!)
    # Classic real-world bug: on FS159 C27, misread '於'->'生' became a FALSE anchor 'R10 生',
    # splitting (R09 說, R17 唯) into two impossible sub-gaps!
    bridged: list[dict[str, Any]] = []
    a_idx = 0
    while a_idx < len(anchors) - 1:
        i, ci, ci_cell = anchors[a_idx]
        matched_b = None
        for b_idx in range(a_idx + 1, min(len(anchors), a_idx + 5)):
            j, cj, cj_cell = anchors[b_idx]
            if same_col_only and int(ci_cell["column"]) != int(cj_cell["column"]):
                break
            cell_gap = j - i - 1
            sutra_gap = cj - ci - 1
            if cell_gap > max_gap:
                break
            if cell_gap >= 1 and cell_gap == sutra_gap:
                # Reject jumping over a solid multi-char agreeing anchor run (>=2 consistent anchors)
                inter_anchors = anchors[a_idx + 1:b_idx]
                consistent_inter = sum(1 for ii, cii, _ in inter_anchors if (cii - ci) == (ii - i))
                if consistent_inter < len(inter_anchors) or len(inter_anchors) == 0:
                    matched_b = (b_idx, j, cj, cj_cell)
                    break
        if matched_b is None:
            a_idx += 1
            continue
        b_idx, j, cj, cj_cell = matched_b
        interior = ordered[i + 1:j]
        has_break = any(
            not (c.get("alignment") or {}).get("character")
            or c.get("evidence_type") == "non_unique_alignment"
            or (
                (c.get("alignment") or {}).get("character")
                and char_match_score(str((c.get("alignment") or {}).get("character")), clean_s[ci + 1 + off]) < 0.85
            )
            for off, c in enumerate(interior)
        )
        if not has_break:
            a_idx = b_idx
            continue
        # Safety Law 1 (zero corruption on repeated Buddhist text!):
        # Require at least ONE genuinely unaligned/non-unique cell inside the gap OR a matching
        # multi-char anchor pair verified with >= 2 surrounding chars on BOTH ends — AND NEVER
        # overwrite any cell whose visual_char already agrees with its existing alignment!
        has_real_missing = any(
            not (c.get("alignment") or {}).get("character")
            or c.get("evidence_type") == "non_unique_alignment"
            or (c.get("alignment") or {}).get("unique") is False
            for c in interior
        )
        if not has_real_missing:
            a_idx = b_idx
            continue
        # Reject if >=2 interior cells already agree visually with existing alignment (or majority in short spans),
        # while still allowing a SINGLE SW-hijacked cell inside a >=3-cell broken span (like FS159 C27 R10 '生'->'於')!
        vis_agree_cnt = sum(
            1 for c in interior
            if c.get("visual_char")
            and (c.get("alignment") or {}).get("character")
            and char_match_score(str(c["visual_char"]), str(c["alignment"]["character"])) >= 0.85
        )
        missing_cnt = sum(
            1 for c in interior
            if not (c.get("alignment") or {}).get("character")
            or c.get("evidence_type") == "non_unique_alignment"
            or (c.get("alignment") or {}).get("unique") is False
        )
        if vis_agree_cnt >= 2 or (vis_agree_cnt >= 1 and missing_cnt < 2):
            a_idx = b_idx
            continue
        # Reject if candidate sutra span disagrees with readable interior visual chars (wrong repeated offset!)
        vis_contradict_existing = sum(
            1 for off, c in enumerate(interior)
            if c.get("visual_char")
            and (c.get("alignment") or {}).get("character")
            and char_match_score(str(c["visual_char"]), str(c["alignment"]["character"])) >= 0.85
            and char_match_score(str(c["visual_char"]), clean_s[ci + 1 + off]) < 0.85
        )
        if vis_contradict_existing >= 2 or (vis_contradict_existing >= 1 and missing_cnt < 2):
            a_idx = b_idx
            continue
        for off, c in enumerate(interior):
            s_ch = clean_s[ci + 1 + off]
            old_ch = (c.get("alignment") or {}).get("character")
            vis_ch = str(c.get("visual_char") or "").strip()
            was_non_unique = (c.get("evidence_type") == "non_unique_alignment") or (
                (c.get("alignment") or {}).get("unique") is False
            )
            # Protect cells whose visual_char matches existing alignment UNLESS it's a proven single SW-hijack
            is_single_hijack = (vis_contradict_existing == 1 and missing_cnt >= 2)
            if old_ch and vis_ch and char_match_score(vis_ch, str(old_ch)) >= 0.85 and not was_non_unique and not is_single_hijack:
                continue
            if old_ch and char_match_score(str(old_ch), s_ch) >= 0.85 and not was_non_unique:
                continue
            trad_ch = prefer_traditional_glyph([s_ch], allow_unambiguous_s2t=True) or s_ch
            c["alignment"] = {
                **(c.get("alignment") or {}),
                "character": trad_ch,
                "trad_character": trad_ch,
                "doc_id": doc_id or (ci_cell.get("alignment") or {}).get("doc_id"),
                "alignment_method": "anchored_gap_bridge_v9",
                "bridge_anchors": [ci_cell["cell_id"], cj_cell["cell_id"]],
                "unique": True,
                "score": 1.0,
            }
            if was_non_unique:
                c["evidence_type"] = None
            c["text_hypotheses"] = [{"character": trad_ch, "score": 1.0, "source": "anchored_gap_bridge_v9"}]
            bridged.append({
                "cell_id": c["cell_id"],
                "old_aln": old_ch,
                "new_aln": trad_ch,
                "vis": c.get("visual_char"),
                "anchors": [ci_cell["cell_id"], cj_cell["cell_id"]],
            })
        a_idx = b_idx
    return bridged


def bridge_cross_col_tails_v9(
    cells: list[dict[str, Any]],
    doc_text: str,
    *,
    doc_id: str | None = None,
    max_gap: int = 10,
) -> list[dict[str, Any]]:
    """Recover unaligned tail runs right after an aligned anchor inside a column when the next
    column's aligned head OR raw visual head locks a UNIQUE canonical span (`pre_ctx` + gap + `post_ctx`).

    Handles TWO real bottom-chalk failure modes (strictly unique match `len(hits) == 1` only!):
      1. `C27` bottom chalk broken, `C28` already aligned (`願世尊...`).
      2. `C27` bottom chalk broken AND `C28` completely unaligned because of `>=6` chalk cells
         breaking SW continuity (FS159 `d08a6d3d82`: `C28` vis = `願世孽加我威神` -> matches canonical
         `願世尊加我威神` uniquely, recovering BOTH `C27 R12..R17 昔本生因緣唯` AND `C28 R01..R07`!).
    """
    if not cells or not doc_text:
        return []
    clean_s, _ = _build_clean_sutra_map(doc_text)
    if not clean_s:
        return []
    by_col: dict[int, list[dict[str, Any]]] = {}
    for c in cells:
        by_col.setdefault(int(c["column"]), []).append(c)
    col_ids = sorted(by_col)
    filled: list[dict[str, Any]] = []

    def _fill_cell(gc: dict[str, Any], ch_fill: str, method: str) -> None:
        trad_fill = prefer_traditional_glyph([ch_fill], allow_unambiguous_s2t=True) or ch_fill
        gc["alignment"] = {
            "character": trad_fill,
            "source_character": trad_fill,
            "doc_id": doc_id,
            "alignment_method": method,
            "unique": True,
            "score": 1.0,
        }
        gc["evidence_type"] = None
        gc["text_hypotheses"] = [{"character": trad_fill, "source_character": trad_fill, "score": 1.0, "source": method}]
        filled.append({"cell_id": gc["cell_id"], "ch": trad_fill, "vis": gc.get("visual_char")})

    for ci_idx, col_id in enumerate(col_ids):
        if ci_idx + 1 >= len(col_ids):
            continue
        cur_col = sorted(by_col[col_id], key=lambda x: int(x["row"]))
        nxt_col = sorted(by_col[col_ids[ci_idx + 1]], key=lambda x: int(x["row"]))
        last_aln_i = max((k for k, c in enumerate(cur_col) if (c.get("alignment") or {}).get("character")), default=-1)
        if last_aln_i < 0 or last_aln_i >= len(cur_col) - 1:
            continue
        gap_cells = cur_col[last_aln_i + 1:]
        if len(gap_cells) > max_gap:
            continue
        pre_ctx = "".join(
            str((cur_col[k].get("alignment") or {}).get("source_character") or (cur_col[k].get("alignment") or {}).get("character") or "")
            for k in range(max(0, last_aln_i - 2), last_aln_i + 1)
        )
        if len(pre_ctx) < 2:
            continue

        # Also handle Case 0: last_aln_i is separated from clean_s by an unaligned cell right before it,
        # OR pre_ctx's chars match clean_s under variant normalization (_sim / char_match_score).
        def _find_ctx(ctx: str, start: int = 0) -> int:
            # Prefer exact find, fall back to char_match_score variant-insensitive scan
            p_ex = clean_s.find(ctx, start)
            if p_ex >= 0:
                return p_ex
            m = len(ctx)
            for p_i in range(start, len(clean_s) - m + 1):
                if all(char_match_score(clean_s[p_i + d], ctx[d]) >= 0.85 for d in range(m)):
                    return p_i
            return -1

        # Case 1: Next column has aligned anchor near its head
        anchor_next = next((c for c in nxt_col[:3] if (c.get("alignment") or {}).get("character")), None)
        if anchor_next is not None:
            nxt_pos = nxt_col.index(anchor_next)
            post_ctx = "".join(
                str((nxt_col[k].get("alignment") or {}).get("source_character") or (nxt_col[k].get("alignment") or {}).get("character") or "")
                for k in range(nxt_pos, min(len(nxt_col), nxt_pos + 3))
            )
            if len(post_ctx) >= 2:
                n_total_gap = len(gap_cells) + nxt_pos
                hits: list[int] = []
                pos_s = 0
                while True:
                    idx_p = _find_ctx(pre_ctx, pos_s)
                    if idx_p < 0:
                        break
                    idx_n = idx_p + len(pre_ctx) + n_total_gap
                    if idx_n + len(post_ctx) <= len(clean_s) and all(
                        char_match_score(clean_s[idx_n + d], post_ctx[d]) >= 0.85 for d in range(len(post_ctx))
                    ):
                        hits.append(idx_p + len(pre_ctx))
                    pos_s = idx_p + 1
                if len(hits) == 1:
                    st_ci = hits[0]
                    for off, gc in enumerate(gap_cells):
                        _fill_cell(gc, clean_s[st_ci + off], "cross_col_tail_bridge_v94")
            continue

        # Case 2: Next column is unaligned (e.g. broken off by >=6 chalk cells in cur_col!),
        # but starts with >=4 readable visual chars matching the canonical continuation with >=70% accuracy!
        if any((c.get("alignment") or {}).get("character") for c in nxt_col):
            continue
        vis_head: list[tuple[int, str]] = []
        for k, c in enumerate(nxt_col):
            vc = str(c.get("visual_char") or "").strip()
            if vc and vc not in ("□", "?", "口", "·"):
                vis_head.append((k, vc))
            elif vis_head:
                break
        if len(vis_head) < 4:
            continue
        hits_v: list[int] = []
        pos_s = 0
        while True:
            idx_p = _find_ctx(pre_ctx, pos_s)
            if idx_p < 0:
                break
            st_ci = idx_p + len(pre_ctx)
            nxt_st = st_ci + len(gap_cells)
            if nxt_st + vis_head[-1][0] + 1 <= len(clean_s):
                ok = sum(1 for rk, vc in vis_head if char_match_score(clean_s[nxt_st + rk], vc) >= 0.85)
                if ok >= max(4, int(math.ceil(len(vis_head) * 0.70))):
                    hits_v.append(st_ci)
            pos_s = idx_p + 1
        if len(hits_v) == 1:
            st_ci = hits_v[0]
            for off, gc in enumerate(gap_cells):
                _fill_cell(gc, clean_s[st_ci + off], "cross_col_unaligned_head_bridge_v94")
            nxt_st = st_ci + len(gap_cells)
            for rk, _ in vis_head:
                _fill_cell(nxt_col[rk], clean_s[nxt_st + rk], "cross_col_unaligned_head_bridge_v94")
    return filled


# ---------------------------------------------------------------------------
# 3. End-of-Inscription Extrapolation Gate (Stops Fake '佛告' on Blank Stone!)
# ---------------------------------------------------------------------------

def find_terminal_extrapolations_v9(
    cells: list[dict[str, Any]],
    ext_idxs: list[int],
) -> list[int]:
    """Identify extrapolated cell indices that extend PAST the last visually-read glyph
    of the terminal aligned body column (e.g. FS159 C28_R08 '佛', C28_R09 '告'!).

    Interior or leading extrapolations that sit BETWEEN visually read characters (e.g.
    FS159 C27_R03 '世', C27_R08 '欲') or in a column followed by more body text are NOT terminal!
    """
    if not ext_idxs:
        return []
    ext_set = set(ext_idxs)
    # Find the max column ID among cells that have a NON-extrapolated alignment
    aligned_cols = [
        int(cells[i]["column"])
        for i, c in enumerate(cells)
        if i not in ext_set and (c.get("alignment") or {}).get("character")
    ]
    if not aligned_cols:
        return []
    term_col = max(aligned_cols)
    # Find the last row in `term_col` that has a REAL visual character read by OCR
    vis_rows = [
        int(cells[i]["row"])
        for i, c in enumerate(cells)
        if int(c["column"]) == term_col
        and i not in ext_set
        and str(c.get("visual_char") or "").strip() not in ("", "□", "?", "口")
    ]
    if not vis_rows:
        return []
    last_vis_row = max(vis_rows)
    return [
        i for i in ext_idxs
        if int(cells[i]["column"]) == term_col and int(cells[i]["row"]) > last_vis_row
    ]


def filter_terminal_extrapolation_v9(
    cells: list[dict[str, Any]],
    ext_idxs: list[int],
    img: Image.Image,
    mats: dict[str, np.ndarray],
    stats: dict[str, float],
    *,
    vlm_has_char_fn: Callable[[Image.Image, list[int], str], bool] | None = None,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Verify every terminal extrapolated slot actually contains carved strokes before committing.

    Walks top-to-bottom down the terminal column's extrapolated tail; as soon as a slot is
    confirmed blank/mottled (no carved glyph), clears it AND all subsequent trailing slots!
    """
    term_idxs = sorted(
        find_terminal_extrapolations_v9(cells, ext_idxs),
        key=lambda i: int(cells[i]["row"]),
    )
    if not term_idxs:
        return list(ext_idxs), []

    gray = np.asarray(img.convert("L"), dtype=np.float32)
    dropped_idxs: set[int] = set()
    dropped_log: list[dict[str, Any]] = []
    stop_rest = False

    for i in term_idxs:
        c = cells[i]
        bb = [int(v) for v in c["bbox_px"]]
        aln_ch = str((c.get("alignment") or {}).get("character") or "")
        if stop_rest:
            c["alignment"] = None
            dropped_idxs.add(i)
            dropped_log.append({"cell_id": c["cell_id"], "ch": aln_ch, "reason": "after_terminal_end"})
            continue

        pg = gray[bb[1]:max(bb[1] + 1, bb[3]), bb[0]:max(bb[0] + 1, bb[2])]
        p_paper = float(mats["outer_paper"][bb[1]:bb[3], bb[0]:bb[2]].mean())
        p_stroke = float(mats["carved_ink"][bb[1]:bb[3], bb[0]:bb[2]].mean())
        p_dark = float((pg <= stats["dark_thr"]).mean())
        keep = True
        reason = "kept"

        # Pure CV fast veto for obvious blank outer paper / pitch-black empty stone
        if p_paper > 0.45:
            keep, reason = False, "outer_paper"
        elif p_dark > 0.80 and p_stroke < 0.04:
            keep, reason = False, "empty_dark_stone"
        elif vlm_has_char_fn is not None:
            # Independent blind existence check (zero sutra hint!)
            if not vlm_has_char_fn(img, bb, c["cell_id"]):
                keep, reason = False, "vlm_blank_terminal"

        if not keep:
            c["alignment"] = None
            dropped_idxs.add(i)
            dropped_log.append({"cell_id": c["cell_id"], "ch": aln_ch, "reason": reason})
            stop_rest = True

    kept_idxs = [i for i in ext_idxs if i not in dropped_idxs]
    return kept_idxs, dropped_log


# ---------------------------------------------------------------------------
# 4. Title Column Carved-Ink Peak Anchoring (Fixes FS138 C01 '二' ~25px Shift)
# ---------------------------------------------------------------------------

def snap_title_boxes_to_ink_v9(
    placed: list[dict[str, Any]],
    gray: np.ndarray,
    mats: dict[str, np.ndarray],
    stats: dict[str, float],
    *,
    max_shift_y: int = 38,
    max_shift_x: int = 10,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Refine isolated title/leaf-number glyph boxes onto their real carved-ink vertical peak.

    Why? Multi-group title columns like FS138 C01 ('觀佛三昧海經六' + gap + '二') often have
    a non-grid-aligned leaf number ('二') sitting ~25px off the uniform cell center, producing
    a ghostly double-'二' in Full AR! Snapping strictly isolated glyphs (`gap >= 0.40 * pitch_y`
    to neighbor!) to the local 1D carved-ink peak — WITH an explicit dark-stone-vs-chalk penalty
    so wide horizontal glyphs like '二' lock onto real dark-backed strokes instead of bright
    spalled chalk directly below (e.g. FS138 C01_R12 y=692 -> NOT y=724 chalk!) — aligns '二'
    dead-center without disturbing tight contiguous phrases.
    """
    if not placed:
        return placed, []
    h, w = gray.shape
    py = float(stats["pitch_y"])
    ink = mats["carved_ink"].astype(np.float32)
    chalk = mats["chalk_damage"].astype(np.float32) if "chalk_damage" in mats else np.zeros_like(ink)
    dark_mask = (gray <= float(stats["dark_thr"])).astype(np.float32)
    ordered = sorted(placed, key=lambda p: 0.5 * (p["bbox_px"][1] + p["bbox_px"][3]))
    adjustments: list[dict[str, Any]] = []

    for i, p in enumerate(ordered):
        # Never detach the first character of a contiguous phrase (e.g. FS159 C01 '觀' above '佛')!
        if i == 0 and len(ordered) >= 2:
            continue
        bb = [int(v) for v in p["bbox_px"]]
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        cy = 0.5 * (bb[1] + bb[3])
        gap_prev = (bb[1] - ordered[i - 1]["bbox_px"][3]) if i > 0 else py * 2.0
        gap_next = (ordered[i + 1]["bbox_px"][1] - bb[3]) if i + 1 < len(ordered) else py * 2.0
        # Only refine isolated glyph boxes (separated by a real blank gap from adjacent char)
        if gap_prev < py * 0.40 and gap_next < py * 0.40:
            continue
        # Bound search so glyph never collides with previous/next placed box
        lim_y0 = max(0, (ordered[i - 1]["bbox_px"][3] + 2) if i > 0 else 0)
        lim_y1 = min(h - bh, (ordered[i + 1]["bbox_px"][1] - bh - 2) if i + 1 < len(ordered) else h - bh)
        sy0 = max(lim_y0, bb[1] - max_shift_y)
        sy1 = min(lim_y1, bb[1] + max_shift_y)
        if sy1 <= sy0:
            continue

        # Smooth 1D energy profile within column x-band:
        # Boost |gy| for horizontal glyphs like '二', AND strictly exclude chalk-damage regions
        # so the box never slides downward off a real glyph into adjacent bright chalk spall!
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        valid_fg = ((gray >= float(stats["ink_thr"])) & (chalk < 0.5)).astype(np.float32)
        edge_map = ink * 0.55 + ((gy > float(stats["gx_thr"])).astype(np.float32) * valid_fg) * 0.45

        def _score_y(ty0: int, tx0: int) -> float:
            patch = edge_map[ty0:ty0 + bh, tx0:tx0 + bw]
            c0, c1 = int(bh * 0.14), max(int(bh * 0.14) + 1, int(bh * 0.86))
            inner = float(patch[c0:c1, :].mean())
            total = float(patch.mean())
            # Reward real dark-stone background framing strokes; penalize bright flat chalk intrusion!
            chk_f = float(chalk[ty0:ty0 + bh, tx0:tx0 + bw].mean())
            dk_f = float(dark_mask[ty0:ty0 + bh, tx0:tx0 + bw].mean())
            # Balance penalty: strong vertical stroke peaks framed by >=0.25 dark stone win over chalk.
            chalk_pen = 0.28 * max(0.0, chk_f - 0.18)
            no_dark_pen = 0.20 * max(0.0, 0.28 - dk_f)
            # Stronger vertical centering penalty on |gy| stroke centroid so '二' doesn't sit near bottom edge!
            row_e = patch.mean(axis=1)
            e_sum = float(row_e.sum())
            if e_sum > 1e-4:
                ys = np.arange(bh, dtype=np.float32)
                y_cent = float((ys * row_e).sum() / e_sum)
                cent_pen = 0.004 * abs(y_cent - 0.5 * (bh - 1))
            else:
                cent_pen = 0.0
            dist_pen = 0.0018 * abs((ty0 + 0.5 * bh) - cy)
            return inner + 0.30 * total - chalk_pen - no_dark_pen - cent_pen - dist_pen

        # Bound horizontal drift so snapped title glyphs stay collinear with the rest of the column
        col_max_dx = 6 if abs(max_shift_x) > 6 else max_shift_x
        orig_s = _score_y(bb[1], bb[0])
        best_y, best_x, best_s = bb[1], bb[0], orig_s
        for ty0 in range(sy0, sy1 + 1, 2):
            for dx in range(-col_max_dx, col_max_dx + 1, 2):
                tx0 = max(0, min(w - bw, bb[0] + dx))
                sc = _score_y(ty0, tx0)
                if sc > best_s:
                    best_s = sc
                    best_y = ty0
                    best_x = tx0
        if (best_y != bb[1] or best_x != bb[0]) and best_s > orig_s * 1.06:
            dy = best_y - bb[1]
            dx = best_x - bb[0]
            p["bbox_px"] = [best_x, best_y, best_x + bw, best_y + bh]
            adjustments.append({"ch": p["ch"], "cell_id": p.get("cell_id"), "dx": dx, "dy": dy, "s0": round(orig_s, 3), "s1": round(best_s, 3)})
    return ordered, adjustments


# ---------------------------------------------------------------------------
# 5. Colophon Phrase Collinearity Smoothing (Fixes 別 +7px, 駕 -5px, 元 +6px)
# ---------------------------------------------------------------------------

def enforce_colophon_collinearity_v9(
    placed: list[dict[str, Any]],
    *,
    pitch_y: float = 54.0,
    image_width: int | None = None,
    max_dev_px: float = 2.0,
) -> list[dict[str, Any]]:
    """Snap outlier glyphs inside each contiguous colophon phrase onto a robust linear axis."""
    if len(placed) < 3:
        return placed
    ordered = sorted(placed, key=lambda p: 0.5 * (p["bbox_px"][1] + p["bbox_px"][3]))
    # Split into contiguous vertical phrases
    phrases: list[list[dict[str, Any]]] = [[ordered[0]]]
    for p in ordered[1:]:
        gap = p["bbox_px"][1] - phrases[-1][-1]["bbox_px"][3]
        if gap > pitch_y * 0.72:
            phrases.append([p])
        else:
            phrases[-1].append(p)

    for grp in phrases:
        if len(grp) < 3:
            continue
        cxs = np.array([0.5 * (p["bbox_px"][0] + p["bbox_px"][2]) for p in grp], dtype=np.float64)
        cys = np.array([0.5 * (p["bbox_px"][1] + p["bbox_px"][3]) for p in grp], dtype=np.float64)
        med_cx = float(np.median(cxs))
        if len(grp) >= 5:
            # Robust Tukey-like reweighted linear fit: strongly downweight >3.5px outliers
            # so a single drifted glyph (e.g. FS159 C29 '別' +7px) cannot tilt the whole axis!
            devs0 = np.abs(cxs - med_cx)
            w = np.where(devs0 <= 2.5, 1.0, np.where(devs0 <= 4.0, 0.35, 0.05))
            y_m = float(np.sum(w * cys) / np.sum(w))
            x_m = float(np.sum(w * cxs) / np.sum(w))
            denom = float(np.sum(w * (cys - y_m) ** 2))
            slope = float(np.sum(w * (cys - y_m) * (cxs - x_m)) / denom) if denom > 1e-3 else 0.0
            # Cap tilt to realistic carving slant (<= 0.025 px/px ≈ 1.4°)
            slope = max(-0.025, min(0.025, slope))
            fit_fn = lambda y: x_m + slope * (y - y_m)
        else:
            fit_fn = lambda _y: med_cx

        for p, cx, cy in zip(grp, cxs, cys):
            target_cx = float(fit_fn(cy))
            dev = cx - target_cx
            if abs(dev) > max_dev_px:
                bb = [int(v) for v in p["bbox_px"]]
                bw = bb[2] - bb[0]
                clamped_cx = target_cx + math.copysign(min(max_dev_px, abs(dev)), dev) * 0.25
                nx0 = int(round(clamped_cx - 0.5 * bw))
                if image_width is not None:
                    nx0 = max(0, min(int(image_width) - bw, nx0))
                p["bbox_px"] = [nx0, bb[1], nx0 + bw, bb[3]]
                p["collinear_dx"] = round(nx0 - bb[0], 1)
    return ordered


def enforce_non_overlapping_vertical_boxes_v9(
    placed: list[dict[str, Any]],
) -> int:
    """Split any vertically overlapping adjacent boxes in a single edge column at their midpoint."""
    if len(placed) < 2:
        return 0
    ordered = sorted(placed, key=lambda p: (int(p["bbox_px"][1]), int(p["bbox_px"][3])))
    fixed = 0
    for i in range(len(ordered) - 1):
        b1 = ordered[i]["bbox_px"]
        b2 = ordered[i + 1]["bbox_px"]
        # Only split when boxes also overlap horizontally
        if min(b1[2], b2[2]) <= max(b1[0], b2[0]):
            continue
        if b1[3] > b2[1]:
            mid = (int(b1[3]) + int(b2[1])) // 2
            if mid > b1[1] and b2[3] > mid:
                b1[3] = mid
                b2[1] = mid
                fixed += 1
    return fixed


# ---------------------------------------------------------------------------
# 5b. Bottom-Row Misaligned Character Re-anchor (Fixes FS159 C16_R16 '釋'!)
# ---------------------------------------------------------------------------

def reanchor_shifted_tail_alignment_v9(
    cells: list[dict[str, Any]],
    img: Image.Image,
    mats: dict[str, np.ndarray],
    stats: dict[str, float],
    *,
    vlm_swap_pick_fn: Callable[[Image.Image, list[int], list[int], str], str],
    max_col_end_gap: int = 1,
) -> list[dict[str, Any]]:
    """Detect & fix bottom-of-column 1-row alignment shifts onto blank/chalk stone.

    Pattern caught on FS159 C16:
      - `C16_R16` has `alignment=None` (misread '理', sitting over the REAL carved '釋'!)
      - `C16_R17` has `alignment='釋'` (sitting over blank chalky damage below '釋'!)
    When `c_prev` is unaligned right above a last-row aligned cell `c_last` whose `visual_char`
    is empty/missing (pure reconstruction), ask a **swap-invariant L/R VLM judge** which box
    actually holds `ch`. Only move `ch` up to `c_prev` when BOTH L/R orders agree!
    """
    by_col: dict[int, list[dict[str, Any]]] = {}
    for c in cells:
        by_col.setdefault(int(c["column"]), []).append(c)
    moved: list[dict[str, Any]] = []
    gray = np.asarray(img.convert("L"), dtype=np.float32)

    for col_id in sorted(by_col):
        col = sorted(by_col[col_id], key=lambda c: int(c["row"]))
        if len(col) < 2:
            continue
        last_idx = len(col) - 1
        c_last = col[last_idx]
        c_prev = col[last_idx - 1]
        if (int(c_last["row"]) - int(c_prev["row"])) > max_col_end_gap:
            continue
        last_al = c_last.get("alignment") or {}
        last_ch = str(last_al.get("source_character") or last_al.get("character") or "").strip()
        if not last_ch:
            continue
        if (c_prev.get("alignment") or {}).get("character"):
            continue
        last_vis = str(c_last.get("visual_char") or "").strip()
        # Only inspect when the bottom slot has NO real visual confirmation (blind read empty/placeholder)
        if last_vis not in ("", "□", "?", "口"):
            continue
        bb_prev = [int(v) for v in c_prev["bbox_px"]]
        bb_last = [int(v) for v in c_last["bbox_px"]]
        # Skip if prev slot is pure white outer paper or pitch-black empty stone
        if float(mats["outer_paper"][bb_prev[1]:bb_prev[3], bb_prev[0]:bb_prev[2]].mean()) > 0.45:
            continue
        pg_prev = gray[bb_prev[1]:max(bb_prev[1] + 1, bb_prev[3]), bb_prev[0]:max(bb_prev[0] + 1, bb_prev[2])]
        if float((pg_prev <= stats["dark_thr"]).mean()) > 0.85 and float(mats["carved_ink"][bb_prev[1]:bb_prev[3], bb_prev[0]:bb_prev[2]].mean()) < 0.04:
            continue
        # Swap-invariant L/R judgment: "A" = c_prev wins both orders, "B" = c_last wins both orders
        verdict = vlm_swap_pick_fn(img, bb_prev, bb_last, last_ch)
        if verdict == "A":
            new_al = dict(last_al)
            new_al["alignment_method"] = "reanchor_shifted_tail_v9"
            new_al["shifted_from"] = c_last["cell_id"]
            c_prev["alignment"] = new_al
            c_prev["text_hypotheses"] = list(c_last.get("text_hypotheses") or [])
            c_prev["evidence_type"] = None
            c_last["alignment"] = None
            c_last["text_hypotheses"] = []
            c_last["evidence_type"] = "no_alignment"
            moved.append({
                "from": c_last["cell_id"],
                "to": c_prev["cell_id"],
                "ch": last_ch,
                "prev_vis": c_prev.get("visual_char"),
            })
    return moved


# ---------------------------------------------------------------------------
# 6. Uniform Glyph Box Aspect Clamp (Fixes Stretched 63px R10 Boxes!)
# ---------------------------------------------------------------------------

def clamp_uniform_glyph_boxes_v9(
    slots: list[dict[str, Any]],
    pitch_y: float,
    image_size: tuple[int, int],
    *,
    max_h_ratio: float = 1.04,
) -> int:
    """Clamp excessively tall body glyph boxes (e.g. FS138 R10 63px) centered vertically."""
    max_h = max(24, int(round(float(pitch_y) * max_h_ratio)))
    _, h_img = int(image_size[0]), int(image_size[1])
    clamped = 0
    for s in slots:
        if "ooc" in str(s.get("evidence_type") or ""):
            continue
        for key in ("bbox", "cell_bbox", "glyph_bbox"):
            bb = s.get(key)
            if not bb or len(bb) != 4:
                continue
            x0, y0, x1, y1 = [int(v) for v in bb]
            bh = y1 - y0
            if bh > max_h:
                cy = 0.5 * (y0 + y1)
                ny0 = max(0, min(h_img - max_h, int(round(cy - 0.5 * max_h))))
                s[key] = [x0, ny0, x1, ny0 + max_h]
                if key == "bbox":
                    clamped += 1
    return clamped


# ---------------------------------------------------------------------------
# 7. Tolerant JSON Extraction (Fixes Truncated OOC JSON 'Unterminated string')
# ---------------------------------------------------------------------------

def extract_json_tolerant(raw_text: str) -> dict[str, Any] | None:
    """Best-effort repair for slightly truncated JSON objects returned by VLMs."""
    s = (raw_text or "").strip()
    if not s:
        return None
    # Strip markdown fences
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
    start = s.find("{")
    if start < 0:
        return None
    s = s[start:]
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    # Attempt closing balanced braces/brackets after last complete quote/comma
    s_trim = re.sub(r",\s*$", "", s.rstrip())
    # Drop dangling incomplete string key/value at the tail
    s_trim = re.sub(r',\s*"[^"]*":\s*"[^"]*$', "", s_trim)
    s_trim = re.sub(r',\s*"[^"]*$', "", s_trim)
    # Close unclosed quotes, then unwind the exact open bracket stack in LIFO order
    if s_trim.count('"') % 2 == 1:
        s_trim += '"'
    stack: list[str] = []
    in_str = False
    esc = False
    for ch in s_trim:
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in ("}", "]") and stack and stack[-1] == ch:
            stack.pop()
    s_fixed = s_trim + "".join(reversed(stack))
    try:
        obj = json.loads(s_fixed)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 8. Character Grounding: anchor-centric spatial identity (Route B)
# ---------------------------------------------------------------------------

def build_character_grounding(
    cells: list[dict[str, Any]],
    mats: dict[str, np.ndarray],
    stats: dict[str, float],
    *,
    fuse_w: float = 0.5,
    expand: float = 1.1,
    min_frac: float = 0.8,
    max_shift_ratio: float = 0.3,
    image_size: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Build per-character grounding records from lattice cells + local ink evidence.

    Philosophy change (Character Grounding phase): the lattice no longer *cuts* the page;
    it proposes candidate centres. Each character keeps a stable spatial identity
    (`cell_id` + `anchor_xy`) even when its ink is mostly destroyed — the glyph box
    must cover the character's *expected* region (neighbourhood scale), not shrink
    onto the surviving 20% of strokes. Adjacent glyph boxes may overlap; generation
    regions are controlled separately by `damage_frac`/`damage_bbox`.

    Weights: anchor = (1-fuse_w)*lattice_centre + fuse_w*ink_centroid (clamped to
    max_shift_ratio * pitch from lattice centre); size = fuse(ink-tight size,
    neighbourhood median size) floored at min_frac * neighbourhood median, * expand.
    geometry_conf combines ink support and centre drift.
    """
    if not cells:
        return []
    px = float(stats.get("pitch_x") or 56.0)
    py = float(stats.get("pitch_y") or 56.0)
    ink = mats["carved_ink"]
    chalk = mats.get("chalk_damage")

    # neighbourhood median tight sizes per column (robust to weathered outliers)
    per_cell: dict[str, dict[str, Any]] = {}
    col_tight: dict[int, list[tuple[float, float]]] = {}
    for c in cells:
        x0, y0, x1, y1 = [int(v) for v in c["bbox_px"]]
        sub = ink[y0:y1, x0:x1]
        ys, xs = np.where(sub)
        if len(xs) >= 8:
            tx0, tx1 = float(x0 + np.percentile(xs, 2)), float(x0 + np.percentile(xs, 98))
            ty0, ty1 = float(y0 + np.percentile(ys, 2)), float(y0 + np.percentile(ys, 98))
            icx = float(x0 + xs.mean()); icy = float(y0 + ys.mean())
            tw, th = max(6.0, tx1 - tx0), max(6.0, ty1 - ty0)
        else:
            tx0 = ty0 = tx1 = ty1 = None
            icx = icy = None
            tw = th = None
        per_cell[c["cell_id"]] = {
            "cell": c, "ink_c": (icx, icy), "tight": (tx0, ty0, tx1, ty1), "tight_wh": (tw, th),
            "stroke_frac": float(sub.mean()) if sub.size else 0.0,
        }
        if tw is not None:
            col_tight.setdefault(int(c["column"]), []).append((tw, th))
    col_med = {
        col: (float(np.median([w for w, _ in v])), float(np.median([h for _, h in v])))
        for col, v in col_tight.items() if v
    }
    glob_med = (
        float(np.median([w for v in col_tight.values() for w, _ in v])) if col_tight else px,
        float(np.median([h for v in col_tight.values() for _, h in v])) if col_tight else py,
    )
    W = int(image_size[0]) if image_size else ink.shape[1]
    H = int(image_size[1]) if image_size else ink.shape[0]

    out: list[dict[str, Any]] = []
    for c in cells:
        x0, y0, x1, y1 = [int(v) for v in c["bbox_px"]]
        lcx, lcy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        info = per_cell[c["cell_id"]]
        med_w, med_h = col_med.get(int(c["column"]), glob_med)
        if info["ink_c"] is not None and info["ink_c"][0] is not None:
            icx, icy = info["ink_c"]
            dx = max(-max_shift_ratio * px, min(max_shift_ratio * px, icx - lcx))
            dy = max(-max_shift_ratio * py, min(max_shift_ratio * py, icy - lcy))
            ax, ay = lcx + fuse_w * dx, lcy + fuse_w * dy
            tw, th = info["tight_wh"]
            fw = (1.0 - fuse_w) * med_w + fuse_w * tw
            fh = (1.0 - fuse_w) * med_h + fuse_w * th
        else:
            ax, ay = lcx, lcy
            fw, fh = med_w, med_h
        gw = max(min_frac * med_w, fw * expand)
        gh = max(min_frac * med_h, fh * expand)
        glyph = [max(0, int(round(ax - gw / 2))), max(0, int(round(ay - gh / 2))),
                 min(W, int(round(ax + gw / 2))), min(H, int(round(ay + gh / 2)))]
        # context box: glyph box expanded by 0.6 pitch on each side (reading context, may cover neighbours)
        ctx = [max(0, glyph[0] - int(round(px * 0.6))), max(0, glyph[1] - int(round(py * 0.6))),
               min(W, glyph[2] + int(round(px * 0.6))), min(H, glyph[3] + int(round(py * 0.6)))]
        # damage evidence inside the glyph box (chalk-damage fraction + bbox)
        gx0, gy0, gx1, gy1 = glyph
        if chalk is not None and gx1 > gx0 and gy1 > gy0:
            sub_ch = chalk[gy0:gy1, gx0:gx1]
            damage_frac = float(sub_ch.mean()) if sub_ch.size else 0.0
            dys, dxs = np.where(sub_ch)
            damage_bbox = None
            if len(dxs) >= 8 and damage_frac > 0.03:
                damage_bbox = [int(gx0 + np.percentile(dxs, 3)), int(gy0 + np.percentile(dys, 3)),
                               int(gx0 + np.percentile(dxs, 97)), int(gy0 + np.percentile(dys, 97))]
        else:
            damage_frac, damage_bbox = 0.0, None
        drift = float(np.hypot(ax - lcx, ay - lcy))
        support = min(1.0, info["stroke_frac"] * 3.0)
        conf = float(max(0.05, min(0.98, 0.30 + 0.65 * support - 0.5 * (drift / max(1.0, 0.3 * px)))))
        out.append({
            "cell_id": c["cell_id"],
            "column": int(c["column"]),
            "row": int(c["row"]),
            "anchor_xy": [round(float(ax), 2), round(float(ay), 2)],
            "lattice_xy": [round(float(lcx), 2), round(float(lcy), 2)],
            "glyph_bbox": glyph,
            "context_bbox": ctx,
            "cell_bbox": [x0, y0, x1, y1],
            "damage_frac": round(damage_frac, 4),
            "damage_bbox": damage_bbox,
            "geometry_conf": round(conf, 3),
        })
    return out
