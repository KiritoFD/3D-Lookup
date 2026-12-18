"""Re-gate an agent v5 ledger and restore historical glyphs from raw corpus text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.stele_joint_eval.agent_v5_core import GATE_MODES, finalize_ledger
from benchmarks.stele_joint_eval.chinese_variants import prefer_traditional_glyph
from benchmarks.text_recovery.corpus_builder import to_simplified
from stele3d.retrieval import compact


def _reconstruct_source_texts(chunks_path: Path, doc_ids: set[str]) -> dict[str, str]:
    by_doc: dict[str, list[dict]] = {}
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = row.get("doc_id")
            if doc_id in doc_ids:
                by_doc.setdefault(doc_id, []).append(row)
    sources: dict[str, str] = {}
    for doc_id, chunks in by_doc.items():
        chunks.sort(
            key=lambda d: int(d["chunk_id"].rsplit("_c", 1)[1])
            if "_c" in d["chunk_id"]
            else 0
        )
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
        if len(raw_compact) == len(norm):
            sources[doc_id] = raw_compact
        else:
            # 1-to-1 normalization guarantees equal lengths; keep prefix safely if an external file contains combining marks.
            sources[doc_id] = raw_compact
    return sources


def enrich_source_characters(cells: list[dict], sources: dict[str, str]) -> int:
    enriched = 0
    for cell in cells:
        for h in cell.get("text_hypotheses") or []:
            doc_id = h.get("document_id")
            offset = h.get("document_offset")
            source = sources.get(doc_id)
            if source is None or not isinstance(offset, int) or not (0 <= offset < len(source)):
                continue
            raw_char = source[offset]
            if to_simplified(raw_char) == to_simplified(h.get("character") or ""):
                h["source_character"] = prefer_traditional_glyph([raw_char, h.get("source_character")]) or raw_char
        align = cell.get("alignment")
        if not align:
            continue
        doc_id = align.get("document_id")
        source = sources.get(doc_id)
        if source is None:
            continue
        for h in cell.get("text_hypotheses") or []:
            if h.get("document_id") != doc_id or to_simplified(h.get("character") or "") != to_simplified(align.get("character") or ""):
                continue
            if h.get("source_character"):
                align["source_character"] = h["source_character"]
                enriched += 1
                break
    return enriched


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--gate-mode", default="col_or_local_erased", choices=list(GATE_MODES))
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    ledger = json.loads(Path(args.ledger).read_text(encoding="utf-8"))
    cells = ledger["cells"]
    summary = dict(ledger.get("summary") or {})
    doc_ids = {
        (c.get("alignment") or {}).get("document_id")
        for c in cells
        if (c.get("alignment") or {}).get("document_id")
    }
    sources = _reconstruct_source_texts(Path(args.chunks), doc_ids)
    enriched = enrich_source_characters(cells, sources)
    image_size = (summary.get("grid") or {}).get("image_size")
    image_size = tuple(image_size) if image_size else None
    result = finalize_ledger(cells, gate_mode=args.gate_mode, image_size=image_size)
    slots = result["slots"]
    summary.update({
        "gate_mode": args.gate_mode,
        "ledger_submit": result["submit_count"],
        "ledger_hold": sum(1 for s in slots if s["disposition"] == "hold"),
        "ledger_blank": sum(1 for s in slots if s["disposition"] == "blank"),
        "source_glyphs_enriched": enriched,
    })
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ledger.json").write_text(
        json.dumps({"cells": result["cells"], "slots": slots, "summary": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(out),
        "gate_mode": args.gate_mode,
        "submit": result["submit_count"],
        "enriched": enriched,
        "sources": len(sources),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
