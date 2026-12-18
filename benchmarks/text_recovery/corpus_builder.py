"""Build normalized chunked corpus JSONL from CBETA TEI XML-P5 and plain text files."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from benchmarks.stele_joint_eval.chinese_variants import to_simplified_canonical
from stele3d.retrieval import compact


def to_simplified(text: str) -> str:
    """Normalize Traditional and stele-variant characters to 1-to-1 canonical Simplified."""
    return to_simplified_canonical(text)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_cbeta_xml(xml_path: Path) -> list[dict]:
    """Parse one CBETA TEI P5 XML file into per-juan document dicts."""
    root = ET.parse(xml_path).getroot()
    title = xml_path.stem
    edition = "CBETA"
    for el in root.iter():
        lname = _local_name(el.tag)
        if lname == "title" and el.text and el.text.strip():
            title = el.text.strip()
            break

    # Walk body, splitting at <milestone unit="juan" n="..."/>
    body = None
    for el in root.iter():
        if _local_name(el.tag) == "body":
            body = el
            break
    if body is None:
        return []

    skip_tags = {"note", "rdg", "fw", "figDesc"}
    docs = []
    cur_juan = "001"
    buf: list[str] = []

    def _flush():
        raw = re.sub(r"\s+", "", "".join(buf))
        if raw:
            docs.append({
                "doc_id": f"{xml_path.stem}_j{cur_juan}",
                "title": title,
                "juan": cur_juan,
                "edition": edition,
                "url": str(xml_path),
                "text": raw,
            })

    def _walk(node):
        nonlocal cur_juan
        lname = _local_name(node.tag)
        if lname in skip_tags:
            return
        if lname == "milestone" and node.attrib.get("unit") == "juan":
            _flush()
            buf.clear()
            cur_juan = node.attrib.get("n", cur_juan).zfill(3)
        if node.text:
            buf.append(node.text)
        for child in node:
            _walk(child)
            if child.tail:
                buf.append(child.tail)

    _walk(body)
    _flush()
    return docs


def parse_txt_file(txt_path: Path) -> list[dict]:
    text = re.sub(r"\s+", "", txt_path.read_text(encoding="utf-8", errors="ignore"))
    if not text:
        return []
    return [{
        "doc_id": txt_path.stem,
        "title": txt_path.stem,
        "juan": "001",
        "edition": "CBETA-TXT" if "cbeta" in str(txt_path).lower() else "TXT",
        "url": str(txt_path),
        "text": text,
    }]


def parse_markdown_file(md_path: Path) -> list[dict]:
    """Split Cinaclassics markdown into per-section docs using # / ## headings."""
    docs = []
    cur_title = md_path.stem
    cur_sub = "001"
    buf: list[str] = []
    sec_idx = 0

    def _flush():
        nonlocal sec_idx
        raw = re.sub(r"\s+", "", "".join(buf))
        if len(raw) >= 32:
            sec_idx += 1
            docs.append({
                "doc_id": f"{md_path.stem}_{sec_idx:05d}",
                "title": cur_title,
                "juan": cur_sub,
                "edition": "Cinaclassics",
                "url": str(md_path),
                "text": raw,
            })

    for line in md_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            _flush()
            buf.clear()
            heading = s.lstrip("#").strip()
            if s.startswith("##"):
                cur_sub = heading[:32] or cur_sub
            else:
                cur_title = heading[:48] or md_path.stem
                cur_sub = "001"
            continue
        if s.startswith(">") or s.startswith("---"):
            continue
        buf.append(s)
    _flush()
    return docs


def parse_jsonl_file(jsonl_path: Path) -> list[dict]:
    """Parse gujilab chinese-classical-corpus JSONL."""
    docs = []
    if jsonl_path.name == "download_manifest.json":
        return docs
    with jsonl_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = row.get("text") or row.get("content") or ""
            if isinstance(text, list):
                text = "".join(str(x) for x in text)
            text = re.sub(r"\s+", "", str(text))
            if len(text) < 32:
                continue
            title = str(row.get("title") or row.get("book") or jsonl_path.stem)[:48]
            juan = str(row.get("juan") or row.get("chapter") or f"{i + 1:05d}")[:32]
            docs.append({
                "doc_id": f"{jsonl_path.stem}_{i + 1:06d}",
                "title": title,
                "juan": juan,
                "edition": "classical-corpus",
                "url": str(jsonl_path),
                "text": text,
            })
    return docs


def chunk_document(doc: dict, chunk_size: int = 192, overlap: int = 32) -> list[dict]:
    text = doc["text"]
    if not text:
        return []
    stride = max(1, chunk_size - overlap)
    chunks = []
    idx = 0
    pos = 0
    while pos < len(text):
        seg = text[pos : pos + chunk_size]
        if len(seg) >= 32 or not chunks:
            chunks.append({
                "chunk_id": f"{doc['doc_id']}_c{idx:04d}",
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "juan": doc["juan"],
                "edition": doc["edition"],
                "url": doc["url"],
                "text": seg,
                "norm_text": to_simplified(compact(seg)),
            })
            idx += 1
        if pos + chunk_size >= len(text):
            break
        pos += stride
    return chunks


def build_corpus(
    input_dir: Path,
    out_dir: Path,
    *,
    max_files: int = 0,
    chunk_size: int = 192,
    overlap: int = 32,
    holdout_ratio: float = 0.1,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_files = sorted(input_dir.rglob("*.xml"))
    txt_files = sorted(input_dir.rglob("*.txt"))
    md_files = sorted(input_dir.rglob("*.md"))
    jsonl_files = sorted(input_dir.rglob("*.jsonl"))
    all_files = xml_files + txt_files + md_files + jsonl_files
    if max_files > 0:
        all_files = all_files[:max_files]

    all_docs = []
    for fpath in all_files:
        try:
            suf = fpath.suffix.lower()
            if suf == ".xml":
                all_docs.extend(parse_cbeta_xml(fpath))
            elif suf == ".md":
                all_docs.extend(parse_markdown_file(fpath))
            elif suf == ".jsonl":
                all_docs.extend(parse_jsonl_file(fpath))
            else:
                all_docs.extend(parse_txt_file(fpath))
        except Exception:
            continue

    # Split strictly by work/doc_id into in_corpus vs out_of_corpus
    doc_ids = sorted({d["doc_id"] for d in all_docs})
    step = max(1, int(round(1.0 / max(holdout_ratio, 1e-6))))
    holdout_ids = {doc_ids[i] for i in range(0, len(doc_ids), step)} if holdout_ratio > 0 else set()

    in_chunks_path = out_dir / "corpus_in.jsonl"
    out_docs_path = out_dir / "holdout_docs.jsonl"
    in_count = 0
    out_count = 0
    with in_chunks_path.open("w", encoding="utf-8") as f_in, out_docs_path.open("w", encoding="utf-8") as f_out:
        for doc in all_docs:
            if doc["doc_id"] in holdout_ids:
                f_out.write(json.dumps(doc, ensure_ascii=False) + "\n")
                out_count += 1
            else:
                for ch in chunk_document(doc, chunk_size=chunk_size, overlap=overlap):
                    f_in.write(json.dumps(ch, ensure_ascii=False) + "\n")
                    in_count += 1

    meta = {
        "files_scanned": len(all_files),
        "total_docs": len(all_docs),
        "in_corpus_docs": len(all_docs) - out_count,
        "in_corpus_chunks": in_count,
        "holdout_docs": out_count,
    }
    (out_dir / "corpus_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=192)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--holdout-ratio", type=float, default=0.1)
    args = parser.parse_args()
    meta = build_corpus(
        Path(args.input_dir),
        Path(args.output_dir),
        max_files=args.max_files,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        holdout_ratio=args.holdout_ratio,
    )
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
