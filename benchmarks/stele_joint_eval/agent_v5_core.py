"""Agent v5 core: physical cells, immutable observations, SW DP alignment, submit gate."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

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


def _fit_axis(profile: np.ndarray, trim: int = 70) -> tuple[list[float], float]:
    """Fit a regular lattice to the ink projection. Returns centers, pitch."""
    prof = profile.astype(np.float64).copy()
    prof[:trim] = 0
    prof[-trim:] = 0
    sm = _smooth(prof)
    peaks = _peaks(prof, distance=38, height=0.12 * float(sm.max()))
    peaks = np.array([p for p in peaks if trim <= p <= len(prof) - trim], dtype=np.float64)
    if len(peaks) < 4:
        raise ValueError("too few projection peaks")
    best = None
    for pitch in np.arange(46.0, 68.01, 0.05):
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


def locate_grid(image_path: str | Path) -> dict:
    """CV physical grid: 29 columns x 17 rows on FS159, without using HSR boxes."""
    img = Image.open(image_path).convert("L")
    arr = np.asarray(img, dtype=np.float32)
    h, w = arr.shape
    med = float(np.median(arr))
    bright = float(np.percentile(arr, 99.5))
    fg = (arr >= med + 0.45 * max(1.0, bright - med)).astype(np.float32)
    x_centers, pitch_x = _fit_axis(fg.sum(axis=0))
    y_centers, pitch_y = _fit_axis(fg.sum(axis=1))
    cols = len(x_centers)
    rows = len(y_centers)
    cells = []
    # Reading order: RTL columns, top-to-bottom rows; stable physical IDs.
    for col_rtl, cx in enumerate(reversed(x_centers), start=1):
        x0 = int(round(max(0, cx - pitch_x / 2)))
        x1 = int(round(min(w, cx + pitch_x / 2)))
        for row, cy in enumerate(y_centers, start=1):
            y0 = int(round(max(0, cy - pitch_y / 2)))
            y1 = int(round(min(h, cy + pitch_y / 2)))
            cells.append({
                "cell_id": f"C{col_rtl:02d}_R{row:02d}",
                "column": col_rtl,
                "row": row,
                "bbox_px": [x0, y0, x1, y1],
                "geometry_version": 1,
                "occupancy": "expected_glyph",
                "observations": [],
                "text_hypotheses": [],
                "alignment": None,
                "disposition": "unresolved",
            })
    meta = {
        "image_size": [w, h],
        "x_centers": x_centers,
        "y_centers": y_centers,
        "pitch_x": round(pitch_x, 2),
        "pitch_y": round(pitch_y, 2),
        "n_columns": cols,
        "n_rows": rows,
        "reading_order": "columns RTL, rows top-to-bottom",
        "grid_hash": hashlib.sha256(json.dumps([c["bbox_px"] for c in cells]).encode()).hexdigest(),
    }
    return {"meta": meta, "cells": cells}


_VARIANT_TO_CANON = {"尒": "尔", "丗": "世", "眾": "众", "衆": "众", "觀": "观", "說": "说", "於": "于"}


def _sim(ch: str | None) -> str:
    if not ch:
        return ""
    s = to_simplified(compact(ch))[:1]
    return _VARIANT_TO_CANON.get(s, s)


@dataclass
class AlignResult:
    score: float
    pairs: list[tuple[int, int]]
    text_offset: int
    doc_id: str
    chunk_ids: list[str] = field(default_factory=list)
    cell_to_text: dict[int, str] = field(default_factory=dict)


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
) -> AlignResult:
    """Semi-global / local DP alignment allowing extra cells and missing cells.

    Cell chars are visual observations only; text is a passage. Unknown cells
    can be either skipped (free, layout blank) or matched (0), letting the
    surrounding matches decide whether an erased cell belongs to the text.
    """
    text_norm = to_simplified(compact(text))
    n, m = len(cell_chars), len(text_norm)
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
    i, j = best_i, best_j
    while i > 0 and j > 0 and back[i][j] != 0:
        direction = back[i][j]
        if direction == 1:
            pairs.append((i - 1, j - 1))
            mapping[i - 1] = cols[j - 1]
            i -= 1
            j -= 1
        elif direction == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return AlignResult(best_val, pairs, text_offset, doc_id, chunk_ids or [], mapping)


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
        norm = to_simplified(compact(raw))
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
            "span": span,
            "hit_chunk_ids": [h["chunk_id"] for h in hit_chunks],
        }
    return [v for v in by_doc.values() if v]


def retrieve_and_align(cells: list[dict], retriever, top_k: int = 12) -> dict:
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
            res = smith_waterman(cell_chars, text[w0:w1], text_offset=w0, doc_id=doc["doc_id"],
                                 chunk_ids=doc["hit_chunk_ids"])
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
                "document_id": res.doc_id,
                "document_offset": res.text_offset + next((jj for ii, jj in res.pairs if ii == ci), -1),
                "alignment_id": res_align_id,
                "score": round(res.score, 3),
                "rank": rank,
            })
    for ci, ch in best.cell_to_text.items():
        cells[ci]["alignment"] = {
            "character": ch,
            "document_id": best.doc_id,
            "alignment_id": f"align_best_{best.doc_id}_{best.text_offset}",
            "alignment_score": round(best.score, 3),
        }
    return {"hits": hits, "docs": docs, "best": best, "alignments": results[:6]}


def update_visual_consensus(cells: list[dict]) -> None:
    """Combine immutable observations with deterministic ink evidence.

    - A local crop returning erased/null does not erase a confirmed column
      reading when the cell clearly contains ink: the status becomes
      'conflict' (hold) rather than a synthetic text reconstruction.
    - ink_fraction < 0.02 means a blank layout cell ('empty'), not damage.
    """
    for c in cells:
        obs = c.get("observations") or []
        char_obs = [o for o in obs if o.get("observed_character")]
        ink = float(c.get("ink_fraction", 1.0))
        if char_obs:
            # local crop non-null reading with high confidence wins; otherwise
            # take the highest-confidence visible character across views.
            best = max(char_obs, key=lambda o: (o.get("source") == "local_crop", float(o.get("conf", 0) or 0)))
            c["visual_char"] = best["observed_character"]
            c["visual_conf"] = float(best.get("conf", 0) or 0)
            c["visual_source"] = best.get("source")
        else:
            c["visual_char"] = None
            c["visual_conf"] = max((float(o.get("conf", 0) or 0) for o in obs), default=0.0)
            c["visual_source"] = obs[-1].get("source") if obs else None
        statuses = [o.get("status") for o in obs]
        vis = c["visual_char"]
        if not obs:
            status = "unknown"
        elif ink < 0.02 and not vis:
            status = "empty"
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


def select_disputed(cells: list[dict], observed_local: set[str], max_crops: int, allow_recheck: bool = False, force_all: bool = False) -> list[dict]:
    """Rank cells for blind local confirmation: damaged/unreadable, mismatch, low conf."""
    cand = []
    for c in cells:
        local_obs = [o for o in c.get("observations", []) if o.get("source") == "local_crop"]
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
        if c["cell_id"] in observed_local:
            # recheck only genuinely conflicted/unresolved evidence, not clean cells
            conflict = (vis is not None and hyp is not None and _sim(vis) != _sim(hyp))
            if not (conflict or st in ("conflict", "obscured", "erased") or (vis is None and float(c.get("ink_fraction", 1.0)) >= 0.05)):
                continue
            pri = 0 if conflict else 1
        elif vis is None or st in ("partial", "erased", "obscured", "conflict", "unknown") or conf < 0.65:
            pri = 0 if (vis is None or st in ("erased", "obscured", "conflict")) else 1
        elif hyp and _sim(vis) != _sim(hyp):
            pri = 1
        else:
            continue
        cand.append((pri, conf, c))
    cand.sort(key=lambda x: (x[0], x[1]))
    return [c for _, _, c in cand[:max_crops]]


def finalize_ledger(cells: list[dict], gate_mode: str = "balanced") -> dict:
    """Deterministic three-state gate. Only submit cells are drawable downstream.

    gate_mode:
      balanced  - submit visual agreement on damaged cells, or text
                  reconstruction on erased cells with a unique alignment.
      visual_only - submit only when the local/column visual char agrees.
      broad     - also allow damaged cells with a unique text hypothesis when
                  visual is partial but disagrees (riskier; for ablation).
    """
    slots = []
    for c in cells:
        vis = c.get("visual_char")
        status = c.get("visual_status", "unknown")
        conf = float(c.get("visual_conf", 0))
        hyp = (c.get("alignment") or {}).get("character")
        hyps = c.get("text_hypotheses") or []
        if status == "empty":
            c["disposition"] = "blank"
            c["recovered_character"] = None
            slots.append({
                "cell_id": c["cell_id"], "bbox": c["bbox_px"], "damage_type": "empty",
                "observed_character": None, "recovered_character": None,
                "disposition": "blank", "evidence_type": "ink_empty",
                "confidence": 1.0, "document_id": None, "alignment_id": None,
                "observations": c["observations"],
            })
            continue
        damaged = status in ("partial", "erased", "obscured", "conflict") or vis is None
        if not damaged and status == "intact":
            c["disposition"] = "intact"
            c["recovered_character"] = None
            continue
        if not hyp or (status == "conflict" and gate_mode != "broad"):
            c["disposition"] = "hold"
            c["recovered_character"] = None
        else:
            alt_chars = {_sim(h["character"]) for h in hyps if h.get("character")}
            unique_ok = len(alt_chars) <= 1 or all(_sim(x) == _sim(hyp) for x in alt_chars)
            visual_agree = vis is not None and _sim(vis) == _sim(hyp)
            can_submit = False
            evidence = "visual"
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
                c["recovered_character"] = hyp
                c["evidence_type"] = evidence
            else:
                c["disposition"] = "hold"
                c["recovered_character"] = None
        if c["disposition"] in ("submit", "hold"):
            slots.append({
                "cell_id": c["cell_id"],
                "bbox": c["bbox_px"],
                "damage_type": "erased" if status in ("erased", "obscured") else "partial",
                "observed_character": vis,
                "recovered_character": c.get("recovered_character"),
                "disposition": c["disposition"],
                "evidence_type": c.get("evidence_type", "visual"),
                "confidence": conf,
                "document_id": (c.get("alignment") or {}).get("document_id"),
                "alignment_id": (c.get("alignment") or {}).get("alignment_id"),
                "observations": c["observations"],
            })
    return {"slots": slots, "cells": cells, "submit_count": sum(1 for s in slots if s["disposition"] == "submit")}
