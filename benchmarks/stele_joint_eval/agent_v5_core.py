"""Agent v5 core: physical cells, immutable observations, SW DP alignment, submit gate."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks.stele_joint_eval.chinese_variants import (
    STELE_VARIANTS,
    canonical_char,
    is_ambiguous_s2t,
    is_same_char_cs,
    is_simplified_only,
    prefer_traditional_glyph,
    s2t_candidates,
)
from benchmarks.text_recovery.corpus_builder import to_simplified
from stele3d.retrieval import compact


def _smooth(profile: np.ndarray, width: int = 5) -> np.ndarray:
    return np.convolve(profile.astype(np.float64), np.ones(width) / width, mode="same")


def _peaks(profile: np.ndarray, distance: int, height: float) -> list[int]:
    sm = _smooth(profile)
    cand = [i for i in range(1, len(sm) - 1) if sm[i] >= sm[i - 1] and sm[i] > sm[i + 1] and sm[i] >= height]
    cand.sort(key=lambda i: -sm[i])
    kept: list[int] = []
    for i in cand:
        if all(abs(i - k) >= distance for k in kept):
            kept.append(i)
    return sorted(kept)


def _fit_axis(
    profile: np.ndarray,
    trim: int = 70,
    min_pitch: float = 46.0,
    max_pitch: float = 68.0,
    min_distance: int = 38,
    pitch_step: float = 0.05,
) -> tuple[list[float], float]:
    """Fit a regular lattice to the ink projection. Returns centers, pitch."""
    prof = profile.astype(np.float64).copy()
    eff_trim = min(trim, max(0, len(prof) // 10))
    if eff_trim > 0:
        prof[:eff_trim] = 0
        prof[-eff_trim:] = 0
    sm = _smooth(prof)
    max_val = float(sm.max())
    if max_val <= 0:
        raise ValueError("empty ink projection")
    peaks = _peaks(prof, distance=min_distance, height=0.12 * max_val)
    peaks = np.array([p for p in peaks if eff_trim <= p <= len(prof) - eff_trim], dtype=np.float64)
    if len(peaks) < 3:
        raise ValueError("too few projection peaks")
    best = None
    for pitch in np.arange(min_pitch, max_pitch + 1e-6, pitch_step):
        phases = np.unique(np.round(peaks % pitch, 2))
        for phase in phases:
            err = np.abs((peaks - phase + pitch / 2) % pitch - pitch / 2)
            err = np.sort(err)
            k = max(3, int(len(err) * 0.9))
            robust = float(err[:k].mean() + 0.2 * err.mean())
            if best is None or robust < best[0]:
                best = (robust, float(pitch), float(phase))
    if best is None:
        raise ValueError("lattice fit failed")
    _, pitch, phase = best
    k0 = int(round((peaks[0] - phase) / pitch))
    k1 = int(round((peaks[-1] - phase) / pitch))
    centers = [round(phase + k * pitch, 2) for k in range(k0, k1 + 1)]
    return centers, pitch


def _elastic_snap_x_centers(
    arr: np.ndarray,
    x_centers: list[float],
    pitch_x: float,
    *,
    lam: float = 0.0005,
    max_shift_ratio: float = 0.62,
) -> list[float]:
    """1D Viterbi DP snapping uniform x_centers onto real vertical stroke peaks and dark gutters.

    Fixes progressive perspective/carving drift on real rubbings (e.g. FS159 C26-C29 where the
    rigid uniform lattice sits 20-27 px too far right), while staying strictly monotone so
    neighbor columns never collapse onto the same peak.
    """
    n = len(x_centers)
    if n < 6 or pitch_x <= 10.0:
        return list(x_centers)
    h, w = arr.shape
    med = float(np.median(arr))
    bright = float(np.percentile(arr, 99.5))
    fg = (arr >= med + 0.45 * max(1.0, bright - med)).astype(np.float32)
    yp = fg.sum(axis=1)
    ay = np.where(yp > 0.05 * w)[0]
    y0 = int(ay[0]) if len(ay) else int(h * 0.06)
    y1 = int(ay[-1]) if len(ay) else int(h * 0.94)
    if y1 - y0 < 40:
        return list(x_centers)
    col_luma = arr[y0:y1, :].mean(axis=0)
    gx = np.abs(np.diff(arr[y0:y1, :], axis=1, prepend=arr[y0:y1, :1]))
    xp = (fg[y0:y1, :] * (gx > 18.0)).sum(axis=0)
    xp = np.where(col_luma < 185.0, xp, 0.0)
    kw = max(9, int(round(pitch_x * 0.28)) | 1)
    win = np.hanning(kw + 2)[1:-1]
    win /= max(1e-6, win.sum())
    xsm = np.convolve(xp, win, mode="same")
    bw = max(21, int(round(pitch_x * 1.1)) | 1)
    bwin = np.ones(bw, dtype=np.float32) / bw
    base = np.convolve(xsm, bwin, mode="same")
    rel = xsm - 0.75 * base
    valid = col_luma < 185.0
    if not np.any(valid):
        return list(x_centers)
    scale = float(np.percentile(np.abs(rel[valid]), 95))
    if scale <= 1e-6:
        return list(x_centers)
    score = np.clip(rel / scale, -1.0, 1.5)

    max_shift = int(round(max_shift_ratio * pitch_x))
    min_gap = max(12, int(round(0.75 * pitch_x)))
    max_gap = int(round(1.32 * pitch_x))
    step = 2
    cands = [
        list(range(max(4, int(round(c - max_shift))), min(w - 5, int(round(c + max_shift))) + 1, step))
        for c in x_centers
    ]
    dp = [np.full(len(cands[i]), -1e18, dtype=np.float64) for i in range(n)]
    ptr = [np.full(len(cands[i]), -1, dtype=np.int32) for i in range(n)]
    anchor = 0.00025
    for j, x in enumerate(cands[0]):
        dp[0][j] = float(score[x]) - anchor * ((x - x_centers[0]) ** 2)
    for i in range(1, n):
        ci, cp = cands[i], cands[i - 1]
        for j, x in enumerate(ci):
            u = float(score[x]) - anchor * ((x - x_centers[i]) ** 2)
            best_v, best_k = -1e18, -1
            for k, xp_ in enumerate(cp):
                gap = x - xp_
                if gap < min_gap or gap > max_gap:
                    continue
                mid = (x + xp_) // 2
                dg = gap - pitch_x
                v = dp[i - 1][k] - lam * (dg * dg) - 0.65 * float(score[mid])
                if v > best_v:
                    best_v, best_k = v, k
            if best_k >= 0:
                dp[i][j] = best_v + u
                ptr[i][j] = best_k
    if float(np.max(dp[-1])) < -1e17:
        return list(x_centers)
    cur = int(np.argmax(dp[-1]))
    out = [0.0] * n
    for i in range(n - 1, -1, -1):
        out[i] = round(float(cands[i][cur]), 2)
        cur = int(ptr[i][cur])
    return out


def locate_grid(
    image_path: str | Path,
    *,
    auto_fallback: bool = True,
    elastic_snap: bool = False,
) -> dict:
    """CV physical grid: 29 columns x 17 rows on FS159, with auto-pitch fallback and optional elastic snapping."""
    img = Image.open(image_path).convert("L")
    arr = np.asarray(img, dtype=np.float32)
    h, w = arr.shape
    med = float(np.median(arr))
    bright = float(np.percentile(arr, 99.5))
    fg = (arr >= med + 0.45 * max(1.0, bright - med)).astype(np.float32)
    # Try default FS159 range first for exact reproducibility.
    try:
        x_centers, pitch_x = _fit_axis(fg.sum(axis=0))
        y_centers, pitch_y = _fit_axis(fg.sum(axis=1))
        if auto_fallback and (len(x_centers) < 3 or len(y_centers) < 3 or abs(pitch_x - pitch_y) / max(pitch_x, pitch_y) > 0.35):
            raise ValueError("implausible default lattice fit")
    except ValueError:
        if not auto_fallback:
            raise
        # Wider search for arbitrary resolutions / synthetic steles / other rubbings.
        # Estimate rough pitch from median peak gap on the image.
        x_prof = fg.sum(axis=0)
        y_prof = fg.sum(axis=1)
        x_min, x_max = max(20.0, w / 60.0), max(80.0, min(260.0, w / 4.0))
        y_min, y_max = max(20.0, h / 45.0), max(80.0, min(260.0, h / 3.0))
        x_centers, pitch_x = _fit_axis(
            x_prof, trim=min(40, w // 25), min_pitch=x_min, max_pitch=x_max,
            min_distance=max(16, int(x_min * 0.7)), pitch_step=0.25,
        )
        y_centers, pitch_y = _fit_axis(
            y_prof, trim=min(40, h // 25), min_pitch=y_min, max_pitch=y_max,
            min_distance=max(16, int(y_min * 0.7)), pitch_step=0.25,
        )
    uniform_x_centers = list(x_centers)
    col_shifts_px: dict[int, float] = {}
    if elastic_snap:
        x_centers = _elastic_snap_x_centers(arr, x_centers, pitch_x)
        n_cols_tmp = len(x_centers)
        for ltr_idx, (old_x, new_x) in enumerate(zip(uniform_x_centers, x_centers)):
            col_rtl = n_cols_tmp - ltr_idx
            dx = round(new_x - old_x, 1)
            if abs(dx) >= 4.0:
                col_shifts_px[col_rtl] = dx

    cols = len(x_centers)
    rows = len(y_centers)
    # Build non-overlapping column x-bounds from snapped neighbor midpoints.
    x_bounds: list[tuple[int, int]] = []
    for i, cx in enumerate(x_centers):
        if elastic_snap and cols >= 2:
            left = int(round((x_centers[i - 1] + cx) / 2)) if i > 0 else int(round(cx - min(pitch_x, x_centers[1] - cx) / 2))
            right = int(round((cx + x_centers[i + 1]) / 2)) if i < cols - 1 else int(round(cx + min(pitch_x, cx - x_centers[-2]) / 2))
            x_bounds.append((max(0, left), min(w, right)))
        else:
            x_bounds.append((int(round(max(0, cx - pitch_x / 2))), int(round(min(w, cx + pitch_x / 2)))))

    cells = []
    # Reading order: RTL columns, top-to-bottom rows; stable physical IDs.
    for col_rtl, (x0, x1) in enumerate(reversed(x_bounds), start=1):
        for row, cy in enumerate(y_centers, start=1):
            y0 = int(round(max(0, cy - pitch_y / 2)))
            y1 = int(round(min(h, cy + pitch_y / 2)))
            cells.append({
                "cell_id": f"C{col_rtl:02d}_R{row:02d}",
                "column": col_rtl,
                "row": row,
                "bbox_px": [x0, y0, x1, y1],
                "geometry_version": 2 if col_rtl in col_shifts_px else 1,
                "occupancy": "expected_glyph",
                "observations": [],
                "text_hypotheses": [],
                "alignment": None,
                "disposition": "unresolved",
            })
    meta = {
        "image_size": [w, h],
        "x_centers": x_centers,
        "uniform_x_centers": uniform_x_centers,
        "y_centers": y_centers,
        "pitch_x": round(pitch_x, 2),
        "pitch_y": round(pitch_y, 2),
        "n_columns": cols,
        "n_rows": rows,
        "elastic_snap": elastic_snap,
        "col_shifts_px": col_shifts_px,
        "reading_order": "columns RTL, rows top-to-bottom",
        "grid_hash": hashlib.sha256(json.dumps([c["bbox_px"] for c in cells]).encode()).hexdigest(),
    }
    return {"meta": meta, "cells": cells}


def _sim(ch: str | None) -> str:
    if not ch:
        return ""
    return canonical_char(compact(ch))


def attach_dgl_draft(
    cells: list[dict],
    draft_img_or_mask: Image.Image,
    *,
    source_internal_img: Image.Image | None = None,
    image_size: tuple[int, int] | None = None,
    blue_threshold: float = 18.0,
    min_overlap: float = 0.06,
    min_mean_blue: float = 4.0,
    use_tight_glyph_bbox: bool = True,
) -> dict:
    """Attach UniHIR Stage-1 DGL Draft damage scores onto physical grid cells."""
    import sys

    unihir_dir = str(Path(__file__).resolve().parents[2] / "UniHIR")
    if unihir_dir not in sys.path:
        sys.path.insert(0, unihir_dir)
    from dgl_draft import score_cells_with_dgl_draft

    summary = score_cells_with_dgl_draft(
        cells,
        draft_img_or_mask,
        source_internal_img=source_internal_img,
        image_size=image_size,
        blue_threshold=blue_threshold,
        min_overlap=min_overlap,
        min_mean_blue=min_mean_blue,
    )
    if use_tight_glyph_bbox:
        for cell in cells:
            dgl = cell.get("dgl_draft") or {}
            tight = dgl.get("tight_bbox_px")
            if dgl.get("damaged") and _bbox_valid(tight, tuple(summary["image_size"])):
                cx0, cy0, cx1, cy1 = cell["bbox_px"]
                tx0, ty0, tx1, ty1 = tight
                if cx0 <= tx0 and cy0 <= ty0 and tx1 <= cx1 and ty1 <= cy1:
                    cell["glyph_bbox_px"] = list(tight)
    return summary


@dataclass
class AlignResult:
    score: float
    pairs: list[tuple[int, int]]
    text_offset: int
    doc_id: str
    chunk_ids: list[str] = field(default_factory=list)
    cell_to_text: dict[int, str] = field(default_factory=dict)
    cell_to_source: dict[int, str] = field(default_factory=dict)


def smith_waterman(
    cell_chars: list[str | None],
    text: str,
    *,
    match: float = 2.0,
    mismatch: float = -2.0,
    gap_cell: float = -1.2,
    gap_text: float = -1.2,
    unknown_diag: float = -0.2,
    unknown_gap: float = 0.0,
    text_offset: int = 0,
    doc_id: str = "",
    chunk_ids: list[str] | None = None,
    source_text: str | None = None,
) -> AlignResult:
    """Semi-global / local DP alignment allowing extra cells and missing cells.

    Cell chars are visual observations only; text is a passage. Unknown cells
    can be either skipped (free, layout blank) or matched (0), letting the
    surrounding matches decide whether an erased cell belongs to the text.
    """
    text_norm = to_simplified(compact(text))
    n, m = len(cell_chars), len(text_norm)
    source_chars = None
    if source_text is not None and len(source_text) == m:
        source_chars = source_text
    csim = [_sim(c) for c in cell_chars]
    cols = list(text_norm)
    if n == 0 or m == 0:
        return AlignResult(0.0, [], text_offset, doc_id, chunk_ids or [])
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    # backpointers: 1 diag, 2 cell gap (skip cell), 3 text gap (skip text)
    back = [[0] * (m + 1) for _ in range(n + 1)]
    best_val, best_i, best_j = 0.0, 0, 0
    for i in range(1, n + 1):
        ci = csim[i - 1]
        srow = score[i]
        prow = score[i - 1]
        brow = back[i]
        for j in range(1, m + 1):
            tj = cols[j - 1]
            if ci:
                diag = prow[j - 1] + (match if ci == tj else mismatch)
                cgap = prow[j] + gap_cell
            else:
                diag = prow[j - 1] + unknown_diag
                cgap = prow[j] + unknown_gap
            tgap = srow[j - 1] + gap_text
            val, direction = diag, 1
            if cgap > val:
                val, direction = cgap, 2
            if tgap > val:
                val, direction = tgap, 3
            if val < 0.0:
                val, direction = 0.0, 0
            srow[j] = val
            brow[j] = direction
            if val > best_val:
                best_val, best_i, best_j = val, i, j
    pairs: list[tuple[int, int]] = []
    mapping: dict[int, str] = {}
    mapping_source: dict[int, str] = {}
    i, j = best_i, best_j
    while i > 0 and j > 0 and back[i][j] != 0:
        direction = back[i][j]
        if direction == 1:
            pairs.append((i - 1, j - 1))
            mapping[i - 1] = cols[j - 1]
            if source_chars is not None:
                mapping_source[i - 1] = source_chars[j - 1]
            i -= 1
            j -= 1
        elif direction == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return AlignResult(best_val, pairs, text_offset, doc_id, chunk_ids or [], mapping, mapping_source)


def reconstruct_documents(retriever, top_hits: list[dict], max_docs: int = 4) -> list[dict]:
    """Group top-hit chunks by doc and reconstruct/stitch norm_text passages."""
    from collections import OrderedDict

    by_doc: "OrderedDict[str, list[dict]]" = OrderedDict()
    for h in top_hits:
        by_doc.setdefault(h["doc_id"], [])
    chunk_by_id = {d["chunk_id"]: d for d in retriever.docs}
    for doc_id in list(by_doc)[:max_docs]:
        chunks = [d for d in retriever.docs if d["doc_id"] == doc_id]
        # chunks are indexed in reading order when the corpus builder emits them
        def _idx(d):
            cid = d["chunk_id"]
            return int(cid.rsplit("_c", 1)[1]) if "_c" in cid else 0
        chunks.sort(key=_idx)
        raw = ""
        for d in chunks:
            piece = d.get("text") or ""
            if not piece:
                continue
            if not raw:
                raw = piece
                continue
            max_ov = min(len(raw), len(piece), 400)
            ov = 0
            for k in range(max_ov, 19, -1):
                if raw[-k:] == piece[:k]:
                    ov = k
                    break
            raw += piece[ov:]
        raw_compact = compact(raw)
        norm = to_simplified(raw_compact)
        source_text = raw_compact if len(raw_compact) == len(norm) else ""
        span = None
        hit_chunks = [h for h in top_hits if h["doc_id"] == doc_id]
        for h in hit_chunks[:8]:
            d = chunk_by_id.get(h["chunk_id"])
            if not d:
                continue
            snip = d.get("norm_text") or ""
            pos = norm.find(snip[:80]) if snip else -1
            if pos >= 0:
                span = (max(0, pos - 500), min(len(norm), pos + len(snip) + 500))
                break
        by_doc[doc_id] = {
            "doc_id": doc_id,
            "title": hit_chunks[0].get("title", doc_id) if hit_chunks else doc_id,
            "norm_text": norm,
            "source_text": source_text,
            "span": span,
            "hit_chunk_ids": [h["chunk_id"] for h in hit_chunks],
        }
    return [v for v in by_doc.values() if v]


def matched_body_span(cells: list[dict]) -> tuple[int, int] | None:
    """Return inclusive (start_idx, end_idx) of corpus-aligned body cells, or None."""
    idxs = [
        i for i, c in enumerate(cells)
        if (c.get("alignment") or {}).get("character")
    ]
    if not idxs:
        return None
    return idxs[0], idxs[-1]


def extrapolate_alignment_boundaries(
    cells: list[dict],
    best: AlignResult,
    text: str,
    *,
    source_text: str | None = None,
    max_steps: int = 2,
) -> list[int]:
    """Extend a local SW alignment into immediately adjacent damaged head/tail cells.

    Safety rules:
    - Never crosses into a different column (prevents bleeding into title/colophon columns).
    - Only extrapolates onto cells that are damaged (DGL or visual partial/erased/obscured)
      or whose visual char matches the continuation char.
    - Marks extrapolated cells with source='boundary_extrapolation'.
    """
    if not best.pairs or not text:
        return []
    text_norm = to_simplified(compact(text))
    src_chars = source_text if (source_text is not None and len(source_text) == len(text_norm)) else None
    n = len(cells)
    extrapolated: list[int] = []

    def _can_extend(cell: dict, cont_char: str) -> bool:
        vis = cell.get("visual_char")
        if vis and _sim(vis) == cont_char:
            return True
        if bool((cell.get("dgl_draft") or {}).get("damaged")):
            return True
        st = cell.get("visual_status")
        if st in ("partial", "erased", "obscured"):
            return True
        obs = cell.get("observations") or []
        return any(o.get("status") in ("partial", "erased", "obscured") for o in obs)

    def _assign(ci: int, tj: int) -> None:
        ch = text_norm[tj]
        sch = src_chars[tj] if src_chars is not None else ch
        align_id = f"align_best_{best.doc_id}_{best.text_offset}"
        cells[ci]["alignment"] = {
            "character": ch,
            "source_character": sch,
            "document_id": best.doc_id,
            "alignment_id": align_id,
            "alignment_score": round(best.score, 3),
            "source": "boundary_extrapolation",
        }
        cells[ci].setdefault("text_hypotheses", []).append({
            "character": ch,
            "source_character": sch,
            "document_id": best.doc_id,
            "document_offset": best.text_offset + tj,
            "alignment_id": align_id,
            "score": round(best.score, 3),
            "rank": 0,
            "source": "boundary_extrapolation",
        })
        extrapolated.append(ci)

    # Head extrapolation (backwards in same column)
    first_ci, first_tj = best.pairs[0]
    first_col = cells[first_ci].get("column")
    for k in range(1, max_steps + 1):
        ci, tj = first_ci - k, first_tj - k
        if ci < 0 or tj < 0:
            break
        if cells[ci].get("column") != first_col:
            break
        if (cells[ci].get("alignment") or {}).get("character"):
            break
        if not _can_extend(cells[ci], text_norm[tj]):
            break
        _assign(ci, tj)

    # Tail extrapolation (forwards in same column)
    last_ci, last_tj = best.pairs[-1]
    last_col = cells[last_ci].get("column")
    for k in range(1, max_steps + 1):
        ci, tj = last_ci + k, last_tj + k
        if ci >= n or tj >= len(text_norm):
            break
        if cells[ci].get("column") != last_col:
            break
        if (cells[ci].get("alignment") or {}).get("character"):
            break
        if not _can_extend(cells[ci], text_norm[tj]):
            break
        _assign(ci, tj)

    return extrapolated


def retrieve_and_align(
    cells: list[dict],
    retriever,
    top_k: int = 12,
    *,
    extrapolate_boundaries: bool = False,
) -> dict:
    """BM25 search on visual sequence, DP-align to candidate passages, store hypotheses."""
    # Search with confirmed visible characters only (no □ wildcard). Mixing
    # placeholders into a long query triggers wildcard parsing on the first
    # gap, which is not the intended multi-gap search.
    anchors = "".join(
        c["visual_char"] for c in cells
        if c.get("visual_char")
    )
    if len(anchors) < 8:
        anchors = "".join(c.get("visual_char") or "" for c in cells)
    hits = retriever.search_text(anchors, top_k=top_k * 2)
    docs = reconstruct_documents(retriever, hits, max_docs=4)
    cell_chars = [c.get("visual_char") for c in cells]
    results: list[AlignResult] = []
    for doc in docs:
        text = doc["norm_text"]
        span = doc["span"]
        # candidate passages: full doc window from top hit plus windows around
        # first 30 chars of each top hit chunk if reconstructable.
        windows: list[tuple[int, int]] = []
        if span:
            windows.append(span)
            mid = (span[0] + span[1]) // 2
            windows.append((max(0, span[0] - 600), min(len(text), span[1] + 600)))
        else:
            windows.append((0, min(len(text), 2500)))
        # add windows around chunk hits present verbatim in reconstructed text
        chunk_by_id = {d["chunk_id"]: d for d in retriever.docs}
        for h in hits:
            if h["doc_id"] != doc["doc_id"]:
                continue
            d = chunk_by_id.get(h["chunk_id"])
            if not d:
                continue
            snip = (d.get("norm_text") or "")[:50]
            p = text.find(snip) if snip else -1
            if p >= 0:
                windows.append((max(0, p - 250), min(len(text), p + 700)))
        seen_windows = set()
        for w0, w1 in windows:
            key = (w0, w1)
            if key in seen_windows:
                continue
            seen_windows.add(key)
            if w1 - w0 < 80:
                continue
            source_text = doc.get("source_text") or ""
            source_slice = source_text[w0:w1] if len(source_text) == len(text) else None
            res = smith_waterman(cell_chars, text[w0:w1], text_offset=w0, doc_id=doc["doc_id"],
                                 chunk_ids=doc["hit_chunk_ids"], source_text=source_slice)
            results.append(res)
    if not results:
        return {"hits": hits, "docs": docs, "best": None, "alignments": []}
    results.sort(key=lambda r: -r.score)
    best = results[0]
    # store top alignment slice and alternative char support (within best docs/windows)
    for c in cells:
        c["text_hypotheses"] = []
    for rank, res in enumerate(results[:6]):
        if res.score < max(1e-6, best.score * 0.55) and rank > 0:
            continue
        res_align_id = f"align_{rank:02d}_{res.doc_id}_{res.text_offset}"
        for ci, ch in res.cell_to_text.items():
            cell = cells[ci]
            cell["text_hypotheses"].append({
                "character": ch,
                "source_character": res.cell_to_source.get(ci, ch),
                "document_id": res.doc_id,
                "document_offset": res.text_offset + next((jj for ii, jj in res.pairs if ii == ci), -1),
                "alignment_id": res_align_id,
                "score": round(res.score, 3),
                "rank": rank,
            })
    for ci, ch in best.cell_to_text.items():
        cells[ci]["alignment"] = {
            "character": ch,
            "source_character": best.cell_to_source.get(ci, ch),
            "document_id": best.doc_id,
            "alignment_id": f"align_best_{best.doc_id}_{best.text_offset}",
            "alignment_score": round(best.score, 3),
        }
    extrapolated: list[int] = []
    if extrapolate_boundaries and best.pairs:
        doc_map = {d["doc_id"]: d for d in docs}
        best_doc = doc_map.get(best.doc_id)
        if best_doc:
            extrapolated = extrapolate_alignment_boundaries(
                cells,
                best,
                best_doc["norm_text"][best.text_offset:],
                source_text=(
                    best_doc["source_text"][best.text_offset:]
                    if len(best_doc.get("source_text") or "") == len(best_doc["norm_text"])
                    else None
                ),
            )
    return {
        "hits": hits,
        "docs": docs,
        "best": best,
        "alignments": results[:6],
        "extrapolated": extrapolated,
    }


def update_visual_consensus(cells: list[dict]) -> None:
    """Combine immutable observations with deterministic ink and DGL evidence.

    - A local crop returning erased/null does not erase a confirmed column
      reading when the cell clearly contains ink: the status becomes
      'conflict' (hold) rather than a synthetic text reconstruction.
    - When multiple views read the same canonical character in different
      scripts (e.g. column='說' vs local='说'), preserve the Traditional/stele
      glyph rather than downgrading to Simplified.
    - ink_fraction < 0.02 means a blank layout cell ('empty'), not damage.
    """
    source_rank = {"verify_recheck": 3, "local_crop": 2, "column_read": 1}
    for c in cells:
        obs = c.get("observations") or []
        char_obs = [o for o in obs if o.get("observed_character")]
        ink = float(c.get("ink_fraction", 1.0))
        if char_obs:
            best = max(
                char_obs,
                key=lambda o: (
                    source_rank.get(o.get("source"), 0),
                    float(o.get("conf", 0) or 0),
                ),
            )
            same_canon_chars = [
                o["observed_character"]
                for o in char_obs
                if is_same_char_cs(o.get("observed_character"), best["observed_character"])
            ]
            # Keep stele/Traditional form among same-character readings; allow unambiguous s2t only when not ambiguous.
            chosen = prefer_traditional_glyph(
                [best["observed_character"], *same_canon_chars],
                allow_unambiguous_s2t=False,
            )
            c["visual_char"] = chosen or best["observed_character"]
            c["visual_conf"] = float(best.get("conf", 0) or 0)
            c["visual_source"] = best.get("source")
        else:
            c["visual_char"] = None
            c["visual_conf"] = max((float(o.get("conf", 0) or 0) for o in obs), default=0.0)
            c["visual_source"] = obs[-1].get("source") if obs else None
        statuses = [o.get("status") for o in obs]
        verify_obs = [o for o in obs if o.get("source") == "verify_recheck"]
        vis = c["visual_char"]
        if not obs:
            status = "unknown"
        elif ink < 0.02 and not vis:
            status = "empty"
        elif verify_obs and verify_obs[-1].get("status") == "erased" and not verify_obs[-1].get("observed_character"):
            status = "erased" if ink < 0.05 else "obscured"
        elif verify_obs and verify_obs[-1].get("status") == "intact" and vis is not None:
            status = "intact"
        elif vis is None and any(o.get("status") == "erased" for o in obs):
            status = "erased" if ink < 0.05 else "obscured"
        elif vis is not None and any(o.get("status") == "erased" and not o.get("observed_character") for o in obs):
            status = "conflict"
        elif any(s == "partial" for s in statuses):
            status = "partial"
        elif any(s in ("erased", "obscured") for s in statuses):
            status = "partial" if vis else "obscured"
        elif vis is not None:
            status = "intact"
        else:
            status = "erased" if ink < 0.05 else "obscured"
        c["visual_status"] = status


def _needs_s2t_verification(cell: dict) -> bool:
    """Return True if a damaged/disputed cell has an unresolved 1-to-many Simplified form (e.g. 于/后/台/复)."""
    vis = cell.get("visual_char")
    align = cell.get("alignment") or {}
    src = align.get("source_character") or align.get("character")
    status = cell.get("visual_status", "unknown")
    dgl_damaged = bool((cell.get("dgl_draft") or {}).get("damaged"))
    if status == "intact" and not dgl_damaged and vis is not None and src is not None and is_same_char_cs(vis, src):
        # Only verify intact cells if the character itself is strictly Simplified-only (e.g. 于/后/台/复).
        if not (is_simplified_only(vis) or is_simplified_only(src)):
            return False
    if any(o.get("source") == "verify_recheck" for o in (cell.get("observations") or [])):
        return False
    for ch in (vis, src):
        if ch and is_ambiguous_s2t(ch) and is_simplified_only(ch):
            other = src if ch == vis else vis
            if not (other and to_simplified(other) != other and is_same_char_cs(other, ch)):
                return True
    return False


def select_disputed(cells: list[dict], observed_local: set[str], max_crops: int, allow_recheck: bool = False, force_all: bool = False) -> list[dict]:
    """Rank cells for blind local confirmation / recheck: DGL damaged, conflict, script ambiguity, low conf."""
    cand = []
    for c in cells:
        local_obs = [o for o in c.get("observations", []) if o.get("source") in ("local_crop", "verify_recheck")]
        if force_all and c["cell_id"] not in observed_local:
            priority = 0 if c.get("visual_status") in ("partial", "erased", "obscured", "conflict", "unknown") else 1
            cand.append((priority, float(c.get("visual_conf", 0)), c))
            continue
        if c["cell_id"] in observed_local:
            if not allow_recheck or len(local_obs) >= 2:
                continue
        vis = c.get("visual_char")
        hyp = (c.get("alignment") or {}).get("character")
        st = c.get("visual_status")
        conf = float(c.get("visual_conf", 0))
        dgl_damaged = bool((c.get("dgl_draft") or {}).get("damaged"))
        s2t_ambig = _needs_s2t_verification(c)
        conflict = (vis is not None and hyp is not None and _sim(vis) != _sim(hyp))
        if c["cell_id"] in observed_local:
            # Recheck genuinely conflicted/unresolved evidence, DGL-flagged uncertain cells, or 1-to-many S2T ambiguity.
            if not (
                conflict
                or s2t_ambig
                or st in ("conflict", "obscured", "erased")
                or (dgl_damaged and (vis is None or st in ("partial", "intact") and conf < 0.85))
                or (vis is None and float(c.get("ink_fraction", 1.0)) >= 0.05)
            ):
                continue
            pri = 0 if (conflict or dgl_damaged) else 1
        elif dgl_damaged and (vis is None or st != "intact" or conf < 0.85):
            pri = 0
        elif vis is None or st in ("partial", "erased", "obscured", "conflict", "unknown") or conf < 0.65:
            pri = 0 if (vis is None or st in ("erased", "obscured", "conflict") or dgl_damaged) else 1
        elif conflict or s2t_ambig or dgl_damaged:
            pri = 1
        else:
            continue
        cand.append((pri, conf, c))
    cand.sort(key=lambda x: (x[0], x[1]))
    return [c for _, _, c in cand[:max_crops]]


GATE_MODES = (
    "balanced",
    "visual_only",
    "broad",
    "col_primary",
    "col_or_local_erased",
    "col_and_local",
    "all_views_damaged",
    "local_only",
    "dgl_or_col",
    "dgl_and_col",
    "dgl_assisted",
)
POLICY_GATE_MODES = GATE_MODES[3:]


def _valid_char(value) -> bool:
    return isinstance(value, str) and len(value.strip()) == 1 and value.strip() != "□"


def _bbox_valid(bbox, image_size: tuple[int, int] | None = None) -> bool:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False
    try:
        x1, y1, x2, y2 = (int(v) for v in bbox)
    except (TypeError, ValueError):
        return False
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        return False
    if image_size is not None:
        width, height = max(1, int(image_size[0])), max(1, int(image_size[1]))
        if x2 > width or y2 > height:
            return False
    return True


def _policy_damaged(cell: dict, gate_mode: str) -> bool:
    obs = cell.get("observations") or []
    col = next((o for o in obs if o.get("source") == "column_read"), {})
    locs = [o for o in obs if o.get("source") in ("local_crop", "verify_recheck")]
    verify = [o for o in obs if o.get("source") == "verify_recheck"]
    col_status = col.get("status")
    local_statuses = [o.get("status") for o in locs]
    dgl_damaged = bool((cell.get("dgl_draft") or {}).get("damaged"))
    if gate_mode == "col_primary":
        return col_status in ("partial", "erased")
    if gate_mode == "col_or_local_erased":
        return col_status in ("partial", "erased") or any(s == "erased" for s in local_statuses)
    if gate_mode == "col_and_local":
        return col_status in ("partial", "erased") and (
            not local_statuses or any(s in ("partial", "erased") for s in local_statuses)
        )
    if gate_mode == "all_views_damaged":
        return (
            col_status in ("partial", "erased")
            and bool(local_statuses)
            and all(s in ("partial", "erased") for s in local_statuses)
        )
    if gate_mode == "local_only":
        return any(s in ("partial", "erased") for s in local_statuses)
    if gate_mode == "dgl_or_col":
        if verify and verify[-1].get("status") == "intact" and not dgl_damaged:
            return False
        return dgl_damaged or col_status in ("partial", "erased")
    if gate_mode == "dgl_and_col":
        return dgl_damaged and (
            col_status in ("partial", "erased")
            or any(s in ("partial", "erased") for s in local_statuses)
        )
    if gate_mode == "dgl_assisted":
        if verify and verify[-1].get("status") == "intact" and col_status == "intact" and not dgl_damaged:
            return False
        return dgl_damaged or col_status in ("partial", "erased") or any(s == "erased" for s in local_statuses)
    return False


def _render_glyph(observed, source, hypothesis, *, visual_agree: bool = False) -> str | None:
    """Pick the historical glyph: prefer Traditional/stele-variant form matching the target character."""
    obs_clean = observed.strip() if _valid_char(observed) else None
    src_clean = source.strip() if _valid_char(source) else None
    hyp_clean = hypothesis.strip() if _valid_char(hypothesis) else None
    anchor = (obs_clean or src_clean or hyp_clean) if visual_agree else (src_clean or hyp_clean or obs_clean)
    if not anchor:
        return None
    # Preserve authentic carved stele variant (e.g. 尒/丗/𫝹/遶/帀) when it matches the anchor canonically.
    if obs_clean and obs_clean in STELE_VARIANTS and is_same_char_cs(obs_clean, anchor):
        return obs_clean
    if visual_agree:
        ordered = (src_clean, obs_clean, hyp_clean)
    else:
        ordered = (src_clean, hyp_clean, obs_clean)
    same_char = [ch for ch in ordered if ch and is_same_char_cs(ch, anchor)]
    return prefer_traditional_glyph(same_char or [anchor], allow_unambiguous_s2t=True)


def _slot(cell: dict, *, damage_type: str) -> dict:
    bbox = cell["bbox_px"]
    return {
        "cell_id": cell["cell_id"],
        "bbox": bbox,
        "cell_bbox": cell.get("cell_bbox_px") or bbox,
        "glyph_bbox": cell.get("glyph_bbox_px") or bbox,
        "damage_mask": cell.get("damage_mask"),
        "damage_type": damage_type,
        "observed_character": cell.get("visual_char"),
        "recovered_character": cell.get("recovered_character"),
        "disposition": cell["disposition"],
        "evidence_type": cell.get("evidence_type", "visual"),
        "confidence": float(cell.get("visual_conf", 0)),
        "document_id": (cell.get("alignment") or {}).get("document_id"),
        "alignment_id": (cell.get("alignment") or {}).get("alignment_id"),
        "observations": cell.get("observations") or [],
    }


def _select_ooc_visual_candidate(
    cell: dict,
    *,
    min_conf: float = 0.72,
    min_ink: float = 0.03,
) -> tuple[str | None, float, str]:
    """Return (traditional_char, conf, reason) for an outside-span visual-only cell.

    Uses strictly dedicated outside-corpus observations ('ooc_cell_read' preferred over
    'ooc_column_read'), refusing blank stone, empty cells, or low-confidence guesses.
    """
    obs = cell.get("observations") or []
    ooc_cell = [o for o in obs if o.get("source") == "ooc_cell_read"]
    ooc_col = [o for o in obs if o.get("source") == "ooc_column_read"]
    # Check column-vs-cell consistency before returning early on missing cell char.
    if ooc_col and ooc_cell:
        col_ch = ooc_col[-1].get("observed_character")
        cell_ch = ooc_cell[-1].get("observed_character")
        col_conf = float(ooc_col[-1].get("conf", 0) or 0)
        cell_conf = float(ooc_cell[-1].get("conf", 0) or 0)
        col_blank = ooc_col[-1].get("is_blank") is True or ooc_col[-1].get("status") == "blank"
        cell_blank = ooc_cell[-1].get("is_blank") is True or ooc_cell[-1].get("status") == "blank"
        if _valid_char(col_ch) and _valid_char(cell_ch):
            if is_same_char_cs(col_ch, cell_ch):
                best_ch = prefer_traditional_glyph([col_ch, cell_ch], allow_unambiguous_s2t=True)
                best_conf = max(cell_conf, col_conf)
                if best_conf >= max(0.55, min_conf - 0.10):
                    return best_ch, best_conf, "ooc_col_cell_agree"
                return None, best_conf, "ooc_low_conf"
            # Disagreement between column and close-up cell: only override if column is strictly stronger.
            if (not col_blank) and col_conf >= max(min_conf, 0.90) and col_conf > cell_conf:
                best_ch = prefer_traditional_glyph([col_ch], allow_unambiguous_s2t=True)
                return best_ch, col_conf, "ooc_col_context_override"
            return None, max(cell_conf, col_conf), "ooc_col_cell_conflict"
        if _valid_char(col_ch) and not _valid_char(cell_ch):
            if cell_blank or col_blank:
                return None, col_conf, "ooc_cell_blank"
            # Require high confidence when the close-up crop saw no clear char (erased/faded).
            if col_conf >= max(min_conf, 0.90):
                best_ch = prefer_traditional_glyph([col_ch], allow_unambiguous_s2t=True)
                return best_ch, col_conf, "ooc_col_context_only"
            return None, col_conf, "ooc_col_low_conf"
    picked = ooc_cell[-1] if ooc_cell else (ooc_col[-1] if ooc_col else None)
    if picked is None:
        return None, 0.0, "no_ooc_obs"
    if picked.get("is_blank") is True or picked.get("status") == "blank":
        return None, float(picked.get("conf", 0) or 0), "ooc_blank"
    ch = picked.get("observed_character")
    if not _valid_char(ch):
        return None, float(picked.get("conf", 0) or 0), "ooc_no_char"
    ink = float(cell.get("ink_fraction", 1.0))
    if ink < min_ink and picked.get("status") in ("erased", "blank"):
        return None, float(picked.get("conf", 0) or 0), "ooc_low_ink"
    conf = float(picked.get("conf", 0) or 0)
    if conf < min_conf:
        return None, conf, "ooc_low_conf"
    best_ch = prefer_traditional_glyph([ch], allow_unambiguous_s2t=True)
    return best_ch, conf, f"ooc_{picked.get('source')}"


def finalize_ledger(
    cells: list[dict],
    gate_mode: str = "balanced",
    image_size: tuple[int, int] | None = None,
    *,
    allow_ooc_visual: bool = False,
    ooc_min_conf: float = 0.72,
) -> dict:
    """Deterministic three-state gate. Only submit cells are drawable downstream.

    gate_mode:
      balanced / visual_only / broad - consensus-based gates.
      col_primary - submit when column reading marks the cell partial/erased and
                    the aligned character is unique.
      col_or_local_erased - column says damaged, or a local crop says erased.
      col_and_local / all_views_damaged / local_only - diagnostic variants.
    allow_ooc_visual:
      When True, cells strictly outside the matched corpus body span (before first
      or after last aligned body cell, e.g. title/colophon columns) may be submitted
      from dedicated visual-only OOC observations ('ooc_column_read' / 'ooc_cell_read')
      with provenance 'submit_ooc_visual_only'. Body cells inside the matched span
      still strictly require unique corpus alignment.
    """
    if gate_mode not in GATE_MODES:
        raise ValueError(f"unknown gate_mode {gate_mode!r}; expected one of {GATE_MODES}")
    policy_mode = gate_mode in POLICY_GATE_MODES
    body_span = matched_body_span(cells) if allow_ooc_visual else None
    slots = []
    for idx, c in enumerate(cells):
        outside_body_span = (
            body_span is not None and (idx < body_span[0] or idx > body_span[1])
        )
        vis = c.get("visual_char")
        status = c.get("visual_status", "unknown")
        conf = float(c.get("visual_conf", 0))
        alignment = c.get("alignment") or {}
        hyp = alignment.get("character")
        source_char = alignment.get("source_character")
        hyps = c.get("text_hypotheses") or []
        bbox = c.get("bbox_px")
        bbox_ok = _bbox_valid(bbox, image_size)
        glyph_bbox = c.get("glyph_bbox_px") or bbox
        glyph_ok = _bbox_valid(glyph_bbox, image_size)
        if status == "empty":
            # A completely erased/chipped-off glyph has ink_fraction < 0.02, just like a blank margin.
            # If SW alignment maps a character onto this cell AND a view reported damage/erased/null,
            # rescue it as 'erased' instead of discarding it as 'blank'.
            obs_list = c.get("observations") or []
            has_col_obs = any(o.get("source") == "column_read" for o in obs_list)
            any_erased_obs = any(o.get("status") in ("erased", "partial", "obscured") for o in obs_list)
            if hyp and has_col_obs and any_erased_obs:
                status = "erased"
            else:
                c["disposition"] = "blank"
                c["recovered_character"] = None
                c["evidence_type"] = "ink_empty"
                slots.append(_slot(c, damage_type="empty"))
                continue
        if policy_mode:
            damaged = _policy_damaged(c, gate_mode)
        else:
            damaged = status in ("partial", "erased", "obscured", "conflict") or vis is None
        if not damaged and status == "intact":
            c["disposition"] = "intact"
            c["recovered_character"] = None
            continue
        if policy_mode and not damaged:
            c["disposition"] = "hold"
            c["recovered_character"] = None
            c["evidence_type"] = "policy_not_damaged"
            slots.append(
                _slot(
                    c,
                    damage_type="erased" if status in ("erased", "obscured") else "partial",
                )
            )
            continue
        blocked_conflict = (
            not policy_mode and status == "conflict" and gate_mode != "broad"
        )
        if not hyp or blocked_conflict or not bbox_ok or not glyph_ok:
            if (
                allow_ooc_visual
                and outside_body_span
                and not hyp
                and bbox_ok
                and glyph_ok
            ):
                ooc_ch, ooc_conf, ooc_reason = _select_ooc_visual_candidate(
                    c, min_conf=ooc_min_conf
                )
                if ooc_ch:
                    c["disposition"] = "submit"
                    c["recovered_character"] = ooc_ch
                    c["evidence_type"] = "submit_ooc_visual_only"
                    c["ooc_decision_reason"] = ooc_reason
                    c["visual_conf"] = max(conf, ooc_conf)
                    slots.append(
                        _slot(
                            c,
                            damage_type="erased" if status in ("erased", "obscured") else "partial",
                        )
                    )
                    continue
                c["ooc_decision_reason"] = ooc_reason
            c["disposition"] = "hold"
            c["recovered_character"] = None
            if not bbox_ok or not glyph_ok:
                c["evidence_type"] = "invalid_bbox"
            elif not hyp:
                c["evidence_type"] = "no_alignment"
            else:
                c["evidence_type"] = "conflict_hold"
        else:
            alt_chars = {_sim(h["character"]) for h in hyps if h.get("character")}
            unique_ok = len(alt_chars) <= 1 or all(_sim(x) == _sim(hyp) for x in alt_chars)
            visual_agree = vis is not None and _sim(vis) == _sim(hyp)
            can_submit = False
            evidence = "visual"
            if policy_mode:
                if unique_ok:
                    can_submit = True
                    if visual_agree:
                        evidence = "submit_visual_text"
                    elif status in ("erased", "obscured") and vis is None:
                        evidence = "submit_text_reconstructed"
                    else:
                        evidence = f"submit_{gate_mode}"
            else:
                if unique_ok and visual_agree:
                    can_submit = True
                    evidence = "submit_visual_text"
                elif unique_ok and gate_mode != "visual_only" and status in ("erased", "obscured") and vis is None:
                    can_submit = True
                    evidence = "submit_text_reconstructed"
                elif unique_ok and gate_mode == "broad" and status in ("partial", "erased", "obscured", "conflict"):
                    can_submit = True
                    evidence = "submit_text_assisted"
            if can_submit:
                c["disposition"] = "submit"
                c["recovered_character"] = _render_glyph(vis, source_char, hyp, visual_agree=visual_agree)
                c["evidence_type"] = evidence
            else:
                c["disposition"] = "hold"
                c["recovered_character"] = None
                c["evidence_type"] = "non_unique_alignment"
        if c["disposition"] in ("submit", "hold"):
            slots.append(
                _slot(
                    c,
                    damage_type="erased" if status in ("erased", "obscured") else "partial",
                )
            )
    return {"slots": slots, "cells": cells, "submit_count": sum(1 for s in slots if s["disposition"] == "submit")}
