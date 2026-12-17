"""Download the 8 Cinaclassics markdown texts and chinese-classical-corpus JSONL."""

import hashlib
import json
import shutil
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen


def main():
    root = Path.cwd()
    base = "https://raw.githubusercontent.com/cinagroup/cinaclassics/master/"
    books = [
        ("全唐文", "集藏/文总集/全唐文.md"),
        ("全上古三代秦汉三国六朝文", "集藏/文总集/全上古三代秦汉三国六朝文.md"),
        ("唐文拾遗续拾", "集藏/文总集/唐文拾遗续拾.md"),
        ("文苑英华", "集藏/文总集/文苑英华.md"),
        ("金石录", "史藏/目录/金石录.md"),
        ("隶释", "史藏/目录/隶释.md"),
        ("隶续", "史藏/目录/隶续.md"),
        ("集古录", "史藏/目录/集古录.md"),
    ]
    files = [(f"{name}.md", base + quote(path, safe="/")) for name, path in books]
    files.append((
        "corpus.jsonl",
        "https://raw.githubusercontent.com/gujilab/chinese-classical-corpus/main/output/corpus.jsonl",
    ))

    manifest = []
    for name, url in files:
        dest = root / name
        if not dest.exists():
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urlopen(url, timeout=180) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
            tmp.replace(dest)
        sha = hashlib.sha256()
        with dest.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                sha.update(block)
        manifest.append({
            "file": name,
            "url": url,
            "bytes": dest.stat().st_size,
            "sha256": sha.hexdigest(),
        })
        print(name, dest.stat().st_size, flush=True)

    (root / "download_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
