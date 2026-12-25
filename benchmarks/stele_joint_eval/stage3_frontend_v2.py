"""Stage3-v2 Frontend Fusion Module (3D-Lookup, 2026-12-25).

Integrates the three empirically validated, pure-positive-gain frontend upgrades:
  1) Cross-volume calibrated damage detection (CharDmgNet C4_convnext_t_y_yd):
     grade-reweighted or cross-stele (test21) threshold locking with zero test leakage.
  2) Generic Full-Taisho (T01-T32) 2-stage literature alignment:
     4-gram IDF inverted index + banded Smith-Waterman + zero-leak column-locked weak extension.
  3) Minimal, pure-positive-gain Direction B forensic reading agent (B8):
     triggered ONLY on unaligned/edge submitted cells (~2.8% of page chars), combining:
       - 5-char vertical strip + unmasked +-40-char cross-column context
       - AutoHDR top-5 soft visual candidates
       - Same-stele intact glyph comparison (fallback 1:1 YD tangent normal RGB)
       - Same-volume internal edge/title memory
       - Zero-truncation structured JSON clause completion (enable_thinking=False)
"""
from __future__ import annotations

import array
import json
import math
import pickle
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

CJK_SINGLE_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002ebef]")

# Transparent Fangshan stele rare-Unicode variant mapping (secondary diagnostic metric ONLY!)
STELE_VARIANT_MAP: dict[str, str] = {
    "𬼘": "此", "𦘕": "画", "𭐴": "多", "舎": "舍", "麁": "麤", "報": "报", "𨢄": "丑",
    "𢿙": "数", "従": "从", "徔": "从", "丗": "世", "囯": "国", "囙": "国", "熈": "熙",
    "寳": "宝", "衆": "众", "乗": "乘", "玊": "王", "呪": "咒", "刼": "劫", "𭰏": "纸",
}


def normalize_stele_variant(text: str, base_norm: Callable[[str], str] = lambda s: s.strip()) -> str:
    s = base_norm(text)
    return "".join(base_norm(STELE_VARIANT_MAP.get(ch, ch)) for ch in s)


def calibrate_threshold_grade_reweighted(
    probs: np.ndarray,
    grades: np.ndarray,
    target_grade_props: np.ndarray,
    grid_lo: float = 0.15,
    grid_hi: float = 0.90,
    n_grid: int = 151,
) -> tuple[float, float]:
    """Select F1-optimal probability threshold on a labeled calibration split reweighted
    to match target_grade_props [intact, light, medium, severe] (zero target-domain leakage)."""
    p = np.asarray(probs, dtype=np.float64)
    g = np.asarray(grades, dtype=np.int32)
    y = (g >= 1).astype(np.int32)
    tprop = np.asarray(target_grade_props, dtype=np.float64)
    tprop = tprop / max(1e-12, float(tprop.sum()))

    cnt = np.array([(g == k).sum() for k in range(4)], dtype=np.float64)
    cprop = np.maximum(cnt / max(1.0, float(cnt.sum())), 1e-12)
    w = (tprop / cprop)[g]

    best_f1, best_thr = 0.0, 0.5
    for thr in np.linspace(grid_lo, grid_hi, n_grid):
        pr = p >= thr
        tp = float(w[pr & (y == 1)].sum())
        fp = float(w[pr & (y == 0)].sum())
        fn = float(w[(~pr) & (y == 1)].sum())
        f1 = 2.0 * tp / max(1e-12, 2.0 * tp + fp + fn)
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    return round(best_thr, 4), round(best_f1, 4)


def banded_smith_waterman(
    cell_chars: list[str | None],
    text: str,
    *,
    band: int = 65,
    match: float = 2.0,
    mismatch: float = -2.0,
    gap_cell: float = -1.2,
    gap_text: float = -1.2,
    unknown_diag: float = -0.2,
    unknown_gap: float = 0.0,
) -> tuple[float, list[tuple[int, int]]]:
    """Fast local Smith-Waterman restricted to a diagonal band centered via exact 3-gram voting."""
    n, m = len(cell_chars), len(text)
    if n == 0 or m == 0:
        return 0.0, []

    pos_map: dict[str, list[int]] = {}
    for j in range(m - 2):
        pos_map.setdefault(text[j : j + 3], []).append(j)
    diag_votes: Counter[int] = Counter()
    for i in range(n - 2):
        c0, c1, c2 = cell_chars[i], cell_chars[i + 1], cell_chars[i + 2]
        if c0 and c1 and c2:
            hits = pos_map.get(c0 + c1 + c2)
            if hits and len(hits) <= 8:
                for j in hits:
                    diag_votes[(j - i) // 4] += 1

    if diag_votes:
        center_d = diag_votes.most_common(1)[0][0] * 4
    else:
        center_d = max(0, (m - n) // 2)
        band = max(band, m // 2)

    score: list[dict[int, float]] = [{} for _ in range(n + 1)]
    back: list[dict[int, int]] = [{} for _ in range(n + 1)]
    best_val, best_i, best_j = 0.0, 0, 0

    for i in range(1, n + 1):
        ci = cell_chars[i - 1]
        lo = max(1, i + center_d - band)
        hi = min(m, i + center_d + band)
        prow = score[i - 1]
        srow = score[i]
        brow = back[i]
        for j in range(lo, hi + 1):
            tj = text[j - 1]
            p_diag = prow.get(j - 1, 0.0)
            p_up = prow.get(j, 0.0)
            p_left = srow.get(j - 1, 0.0)
            if ci:
                d_v = p_diag + (match if ci == tj else mismatch)
                u_v = p_up + gap_cell
            else:
                d_v = p_diag + unknown_diag
                u_v = p_up + unknown_gap
            l_v = p_left + gap_text
            val, dr = d_v, 1
            if u_v > val:
                val, dr = u_v, 2
            if l_v > val:
                val, dr = l_v, 3
            if val > 0.0:
                srow[j] = val
                brow[j] = dr
                if val > best_val:
                    best_val, best_i, best_j = val, i, j

    pairs: list[tuple[int, int]] = []
    i, j = best_i, best_j
    while i > 0 and j > 0:
        dr = back[i].get(j, 0)
        if dr == 0:
            break
        if dr == 1:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif dr == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return best_val, pairs


def column_locked_weak_extend(
    cells: list[dict[str, Any]],
    pairs: list[tuple[int, int]],
    doc_text: str,
    text_offset: int,
    norm_fn: Callable[[str], str],
    *,
    max_col_len: int = 30,
    min_hits: int = 2,
    min_rate: float = 0.20,
    last_col_min_rate: float = 0.45,
) -> dict[str, str]:
    """Zero-leak 1:1 linear extension into heavily damaged prefix/suffix body columns
    when OCR/top-5 weakly tracks the matched sutra (skips C01 titles, merged cols >30,
    and donor colophons where match rate is ~0%)."""
    mp: dict[str, str] = {
        cells[ci]["cell_id"]: doc_text[text_offset + tj]
        for ci, tj in pairs
        if 0 <= text_offset + tj < len(doc_text)
    }
    if len(pairs) < 80:
        return mp

    cols_all = sorted({c.get("column") for c in cells})
    col_sizes = Counter(c.get("column") for c in cells)

    def _cell_matches(c: dict[str, Any], target_ch: str) -> bool:
        t = norm_fn(target_ch)
        if not t:
            return False
        if norm_fn(c.get("visual_char") or "") == t:
            return True
        return any(norm_fn(tc) == t for tc in (c.get("top10_chars") or [])[:5])

    ps = sorted(pairs)
    # Backward extension
    i0, j0 = ps[0]
    cur = text_offset + j0
    by_col_b: dict[Any, list[tuple[int, int]]] = {}
    for ci in range(i0 - 1, -1, -1):
        tj = cur - (i0 - ci)
        if tj < 0:
            break
        by_col_b.setdefault(cells[ci].get("column"), []).append((ci, tj))
    for col in sorted(by_col_b.keys(), reverse=True):
        if col == cols_all[0] or col_sizes[col] > max_col_len:
            continue
        items = by_col_b[col]
        hits = sum(1 for ci, tj in items if _cell_matches(cells[ci], doc_text[tj]))
        n_vis = sum(1 for ci, _ in items if cells[ci].get("visual_char"))
        if hits >= min_hits or (n_vis >= 3 and hits / n_vis >= min_rate):
            for ci, tj in items:
                mp.setdefault(cells[ci]["cell_id"], doc_text[tj])
        elif n_vis >= 6:
            break

    # Forward extension
    iL, jL = ps[-1]
    end = text_offset + jL
    by_col_f: dict[Any, list[tuple[int, int]]] = {}
    for ci in range(iL + 1, len(cells)):
        tj = end + (ci - iL)
        if tj >= len(doc_text):
            break
        by_col_f.setdefault(cells[ci].get("column"), []).append((ci, tj))
    for col in sorted(by_col_f.keys()):
        if col_sizes[col] > max_col_len:
            continue
        items = by_col_f[col]
        hits = sum(1 for ci, tj in items if _cell_matches(cells[ci], doc_text[tj]))
        n_vis = sum(1 for ci, _ in items if cells[ci].get("visual_char"))
        if col == cols_all[-1] and not (n_vis >= 4 and hits / n_vis >= last_col_min_rate):
            continue
        if hits >= min_hits or (n_vis >= 3 and hits / n_vis >= min_rate):
            for ci, tj in items:
                mp.setdefault(cells[ci]["cell_id"], doc_text[tj])
        elif n_vis >= 6:
            break

    return mp


@dataclass
class AlignmentOutcome:
    doc_id: str | None
    score: float
    raw_map: dict[str, str]
    ext_map: dict[str, str]


class FastTaishoRetriever:
    """2-stage 4-gram inverted index over generic CBETA Taisho corpus (T01-T32)."""

    def __init__(self, docs: list[tuple[str, str]], win_meta: list[tuple[int, int]], postings: dict[str, array.array]):
        self.docs = docs
        self.win_meta = win_meta
        self.postings = postings

    @classmethod
    def from_pickle(cls, pkl_path: str | Path) -> "FastTaishoRetriever":
        with Path(pkl_path).open("rb") as fh:
            obj = pickle.load(fh)
        return cls(obj["docs"], obj["win_meta"], obj["postings"])

    @classmethod
    def from_docs(cls, docs: list[tuple[str, str]], win_len: int = 512, stride: int = 320, max_df: int = 600) -> "FastTaishoRetriever":
        win_meta: list[tuple[int, int]] = []
        postings: dict[str, array.array] = {}
        pruned: set[str] = set()
        for di, (_, txt) in enumerate(docs):
            for st in range(0, len(txt), stride):
                seg = txt[st : st + win_len]
                if len(seg) < 40 and st > 0:
                    continue
                wid = len(win_meta)
                win_meta.append((di, st))
                seen: set[str] = set()
                for k in range(0, len(seg) - 3, 2):
                    g = seg[k : k + 4]
                    if g in seen or g in pruned:
                        continue
                    seen.add(g)
                    arr = postings.get(g)
                    if arr is None:
                        postings[g] = array.array("I", [wid])
                    elif len(arr) >= max_df:
                        pruned.add(g)
                        del postings[g]
                    else:
                        arr.append(wid)
        return cls(docs, win_meta, postings)

    def align_cells(
        self,
        cells: list[dict[str, Any]],
        norm_fn: Callable[[str], str],
        *,
        top_cands: int = 4,
        min_pairs: int = 100,
        min_score: float = 50.0,
        band: int = 65,
    ) -> AlignmentOutcome:
        cchars: list[str | None] = []
        for c in cells:
            raw = c.get("visual_char") or ((c.get("top10_chars") or [""])[0])
            nc = norm_fn(raw) if raw else ""
            cchars.append(nc if len(nc) == 1 else None)

        win_votes: Counter[int] = Counter()
        q_str = "".join(c if c else " " for c in cchars)
        seen_q: set[str] = set()
        for k in range(len(q_str) - 3):
            g = q_str[k : k + 4]
            if " " in g or g in seen_q:
                continue
            seen_q.add(g)
            arr = self.postings.get(g)
            if arr is not None:
                w = 3 if len(arr) <= 5 else (2 if len(arr) <= 30 else 1)
                for wid in arr:
                    win_votes[wid] += w
        if not win_votes:
            return AlignmentOutcome(None, 0.0, {}, {})

        cands: list[tuple[int, int]] = []
        for wid, _ in win_votes.most_common(40):
            di, st = self.win_meta[wid]
            if any(udi == di and abs(ust - st) < 600 for udi, ust in cands):
                continue
            cands.append((di, st))
            if len(cands) >= top_cands:
                break

        best_sc, best_pairs, best_di, best_off = 0.0, [], -1, 0
        for di, st in cands:
            dtxt = self.docs[di][1]
            w0 = max(0, st - 650)
            w1 = min(len(dtxt), st + 512 + 650)
            sc, pairs = banded_smith_waterman(cchars, dtxt[w0:w1], band=band)
            if sc > best_sc:
                best_sc, best_pairs, best_di, best_off = sc, pairs, di, w0

        if best_di < 0 or len(best_pairs) < min_pairs or best_sc < min_score:
            return AlignmentOutcome(None, best_sc, {}, {})

        doc_id, dtxt = self.docs[best_di]
        raw_map = {
            cells[ci]["cell_id"]: dtxt[best_off + tj]
            for ci, tj in best_pairs
            if 0 <= best_off + tj < len(dtxt)
        }
        ext_map = column_locked_weak_extend(cells, best_pairs, dtxt, best_off, norm_fn)
        return AlignmentOutcome(doc_id, best_sc, raw_map, ext_map)


def parse_b8_json_reply(reply: str) -> tuple[str, float, str]:
    """Parse zero-truncation B8 JSON reply: {"clause":"...", "char":"字", "conf":0.85}."""
    txt = (reply or "").strip()
    ch, conf, clause = "", 0.5, ""
    mc = re.search(r'"clause"\s*:\s*"([^"]*)"', txt)
    if mc:
        clause = mc.group(1)
    m = re.search(r'"char"\s*:\s*"([^"]+)"', txt)
    if m:
        hit = CJK_SINGLE_RE.search(m.group(1))
        if hit:
            ch = hit.group(0)
    if not ch:
        hit = CJK_SINGLE_RE.search(txt)
        if hit:
            ch = hit.group(0)
    mp = re.search(r'"conf"\s*:\s*([0-9]*\.?[0-9]+)', txt)
    if mp:
        try:
            conf = max(0.0, min(1.0, float(mp.group(1))))
        except ValueError:
            pass
    return ch, conf, clause


def fuse_stage3_v2_cells(
    cells: list[dict[str, Any]],
    c4_probs: dict[str, tuple[float, str]],
    aligned_map: dict[str, str],
    b8_overrides: dict[str, str],
    *,
    thr: float = 0.55,
) -> list[dict[str, Any]]:
    """Produce drop-in stage4-compatible ledger cells fusing C4 + Taisho alignment + selective B8."""
    out: list[dict[str, Any]] = []
    for c in cells:
        cid = c["cell_id"]
        prob, dbin = c4_probs.get(cid, (0.0, "light"))
        is_sub = prob >= thr
        oc = c.get("recovered_character") or c.get("visual_char") or ""
        if is_sub:
            if cid in aligned_map:
                rc, src = aligned_map[cid], "taisho_aligned"
            elif cid in b8_overrides and b8_overrides[cid]:
                rc, src = b8_overrides[cid], "b8_forensic_agent"
            else:
                rc, src = oc, "fallback_ocr"
        else:
            rc, src = oc, "hold_intact"
        nc = dict(c)
        nc["disposition"] = "submit" if is_sub else "hold"
        nc["damage_prob_c4"] = round(float(prob), 4)
        nc["damage_bin"] = dbin if is_sub else "intact"
        nc["recovered_character"] = rc
        nc["evidence_type"] = src
        out.append(nc)
    return out
