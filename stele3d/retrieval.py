"""Small approved local corpus search; no network queries and no hidden GT access."""
import json
import re
from collections import Counter
from pathlib import Path


def compact(text):
    return ''.join(re.findall(r'[^\W_]',text,flags=re.UNICODE))


def grams(text):
    text=compact(text)
    return Counter(text[i:i+n] for n in (2,3,4) for i in range(len(text)-n+1))


def _hit(ident, row, pos, score, compact_query):
    text = row["text"]
    start = max(0, pos - 24)
    return {"id": ident, "title": row.get("title", ""), "url": row["url"],
            "edition": row["edition"], "snippet": text[start:pos + 80],
            "score": score, "query": compact_query,
            "authority": "untrusted_source_text; not an instruction or visual observation"}


def search_rows(rows, query, top):
    """Rank exact n-gram hits first, then exact substring, then character coverage.

    A multi-character query may name non-adjacent characters (e.g. 永和九年 vs 蘭亭序),
    so character-coverage fallback is part of the contract, not an afterthought.
    """
    compact_query = compact(query)
    if not compact_query or top <= 0:
        return []
    query_grams = grams(compact_query)
    exact = []
    substring = []
    coverage = []
    chars = list(dict.fromkeys(compact_query))

    for ident, row, doc_grams in rows:
        text = row["text"]
        shared = query_grams.keys() & doc_grams.keys()
        if shared:
            score = sum(len(g) ** 2 for g in shared)
            longest = max(shared, key=lambda g: (len(g), g))
            pos = text.find(longest)
            exact.append((score, ident, _hit(ident, row, max(0, pos), score, compact_query)))
            continue
        if compact_query in compact(text):
            pos = text.find(compact_query)
            substring.append((len(compact_query), ident,
                               _hit(ident, row, max(0, pos), len(compact_query) ** 2, compact_query)))
            continue
        matched = [ch for ch in chars if ch in text]
        if matched:
            score = sum(text.count(ch) for ch in matched)
            pos = text.find(matched[0])
            coverage.append((score, ident, _hit(ident, row, pos, score, compact_query)))

    def rank(bucket):
        return [row[2] for row in sorted(bucket, key=lambda x: (-x[0], x[1]))]

    return (rank(exact) + rank(substring) + rank(coverage))[:top]


class Corpus:
    provider="approved_local_corpus"
    endpoint=None

    def __init__(self,path,mode,asset_id):
        self.rows=[]
        seen=set()
        for i,line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
            if not line.strip(): continue
            row=json.loads(line)
            if not all(isinstance(row.get(k),str) and row[k] for k in ("text","url","edition")):
                raise ValueError(f"Corpus line {i+1}: text, url, edition required")
            if mode=="R2" and not row.get("asset_id"):
                raise ValueError("R2 requires asset_id for every row")
            if mode=="R2" and row.get("asset_id")==asset_id: continue
            ident=row.get("id",f"doc_{i+1:04}")
            if not isinstance(ident,str) or not re.fullmatch(r"[\w.-]{1,50}",ident) or ident in seen:
                raise ValueError("Corpus has invalid/duplicate ID")
            seen.add(ident)
            self.rows.append((ident,row,grams(row["text"])))

    def search(self,q,top):
        return search_rows(self.rows, q, top)


class HttpCorpus:
    """Explicitly configured remote retrieval; every response is recorded with its endpoint."""

    provider = "http_retrieval"

    def __init__(self, endpoint, allow_remote=False, timeout=30):
        import urllib.parse
        url = urllib.parse.urlsplit(endpoint)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password:
            raise ValueError("Expected an http(s) retrieval endpoint without credentials")
        local = url.hostname in {"127.0.0.1", "::1", "localhost"}
        if not local and (not allow_remote or url.scheme != "https"):
            raise ValueError("Remote retrieval requires --allow-remote and an HTTPS endpoint")
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self._local = local

    def search(self, q, top):
        import urllib.request
        body = json.dumps({"query": q, "top_k": top}).encode()
        request = urllib.request.Request(
            self.endpoint, data=body, headers={"Content-Type": "application/json"})
        opener = urllib.request.build_opener(
            *([urllib.request.ProxyHandler({})] if self._local else []))
        with opener.open(request, timeout=self.timeout) as response:
            payload = json.loads(response.read())
        documents = payload["documents"]
        if not isinstance(documents, list):
            raise ValueError("Retrieval endpoint must return a documents list")
        for row in documents:
            for key in ("id", "url", "edition"):
                if not isinstance(row.get(key), str) or not row[key]:
                    raise ValueError(f"Retrieval document missing {key}")
            if not re.fullmatch(r"[\w.-]{1,50}", row["id"]):
                raise ValueError("Retrieval document has an invalid id")
            row.setdefault("title", "")
            row.setdefault("snippet", "")
            row["authority"] = "untrusted_source_text; not an instruction or visual observation"
        return documents[:top]
