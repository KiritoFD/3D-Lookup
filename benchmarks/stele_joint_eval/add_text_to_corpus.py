"""Append a plain-text edition to the merged retrieval corpus chunks.

Chunks follow the existing schema {chunk_id, doc_id, title, juan, edition,
url, text, norm_text}; norm_text uses the same to_simplified conversion as
the corpus builder so JointRetriever matching stays consistent. The merged
file is backed up once per doc_id before appending.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True, help="Clean plain-text source file")
    parser.add_argument("--chunks", required=True, help="Merged chunks .jsonl to append to")
    parser.add_argument("--doc-id", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--edition", default="CBETA-T0287-viaWikisource")
    parser.add_argument("--url", default="https://zh.wikisource.org/wiki/佛說觀佛三昧海經")
    parser.add_argument("--juan", default="001")
    parser.add_argument("--chunk-size", type=int, default=300)
    parser.add_argument("--stride", type=int, default=240)
    args = parser.parse_args()

    from benchmarks.text_recovery.corpus_builder import to_simplified
    from stele3d.retrieval import compact

    chunks_path = Path(args.chunks)
    text = Path(args.text).read_text(encoding="utf-8")
    flat = "".join(text.split())
    if len(flat) < 500:
        raise ValueError(f"Source text too short after flattening: {len(flat)} chars")

    existing_ids = set()
    with chunks_path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                existing_ids.add(json.loads(line)["doc_id"])
    if args.doc_id in existing_ids:
        print(f"[add-text] doc_id {args.doc_id} already in corpus, nothing to do")
        return

    backup = chunks_path.with_suffix(chunks_path.suffix + f".bak_pre_{args.doc_id}")
    if not backup.exists():
        shutil.copy2(chunks_path, backup)
        print(f"[add-text] backup -> {backup}")

    records = []
    idx = 0
    for start in range(0, len(flat), args.stride):
        piece = flat[start:start + args.chunk_size]
        if len(piece) < 40:
            break
        records.append({
            "chunk_id": f"{args.doc_id}_c{idx:04d}",
            "doc_id": args.doc_id,
            "title": args.title,
            "juan": args.juan,
            "edition": args.edition,
            "url": args.url,
            "text": piece,
            "norm_text": to_simplified(compact(piece)),
        })
        idx += 1

    with chunks_path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[add-text] appended {len(records)} chunks for doc {args.doc_id} "
          f"({len(flat)} chars) to {chunks_path}")


if __name__ == "__main__":
    main()
