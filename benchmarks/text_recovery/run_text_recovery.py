"""Evaluate 4-arm text recovery (A: LLM direct, B: LLM+BM25, C: LLM+search_text tool, D: pure retrieval)."""

import argparse
from collections import defaultdict
import json
import re
import time
import urllib.request
from pathlib import Path

from benchmarks.text_recovery.corpus_builder import to_simplified
from benchmarks.text_recovery.retriever import BM25GramRetriever
from stele3d.retrieval import compact


ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
SEARCH_TAG_RE = re.compile(r"<search_text>(.*?)</search_text>", re.DOTALL)


def _chat_completion(
    endpoint: str,
    model: str,
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 256,
    api_key: str = "",
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"].get("content") or ""


def _extract_fill(raw: str, gap_len: int) -> str:
    m = ANSWER_TAG_RE.search(raw)
    candidate = m.group(1) if m else raw
    clean = compact(candidate)
    if len(clean) >= gap_len:
        return clean[:gap_len]
    return clean


def _format_hits(hits: list[dict]) -> str:
    if not hits:
        return "（未检索到相关文献）"
    lines = []
    for i, h in enumerate(hits, 1):
        fill_note = f" | 匹配缺字候选={h['matched_fill']}" if h.get("matched_fill") else ""
        lines.append(f"[{i}] 《{h['title']}》卷{h['juan']} ({h['edition']}, score={h['score']}{fill_note}): {h['snippet']}")
    return "\n".join(lines)


def _eval_prediction(pred: str, answer: str, gap_len: int) -> tuple[int, int, int]:
    """Return (char_correct, char_total, exact_match)."""
    p_norm = to_simplified(compact(pred))
    a_norm = to_simplified(compact(answer))
    char_hits = sum(1 for i in range(min(len(p_norm), len(a_norm))) if p_norm[i] == a_norm[i])
    exact = int(p_norm[:gap_len] == a_norm[:gap_len])
    return char_hits, gap_len, exact


def run_arm(
    arm: str,
    questions: list[dict],
    retriever: BM25GramRetriever | None,
    endpoint: str,
    model: str,
    top_k: int = 5,
    max_rounds: int = 3,
    api_key: str = "",
) -> tuple[dict, list[dict]]:
    records = []
    t_start = time.perf_counter()

    for q in questions:
        gap = q["gap_len"]
        query = q["query"]
        search_calls = 0
        recall5 = None

        if arm == "D_retrieval":
            hits = retriever.search_text(query, top_k=top_k)
            search_calls = 1
            pred = hits[0]["matched_fill"] if hits else ""
            recall5 = int(any(h["doc_id"] == q["doc_id"] or h["title"] == q["title"] for h in hits))
        elif arm == "A_llm_direct":
            prompt = (
                f"请补全下面古籍/佛经文本中缺失的 {gap} 个字（用 □ 表示）。"
                f"只输出填入的 {gap} 个汉字，并用 <answer>...</answer> 包裹，不要输出其它文字。\n文本：{query}"
            )
            raw = _chat_completion(endpoint, model, [{"role": "user", "content": prompt}], api_key=api_key)
            pred = _extract_fill(raw, gap)
        elif arm == "B_llm_bm25":
            hits = retriever.search_text(query, top_k=top_k)
            search_calls = 1
            recall5 = int(any(h["doc_id"] == q["doc_id"] or h["title"] == q["title"] for h in hits))
            prompt = (
                f"请参考检索到的原文片段，补全文本中缺失的 {gap} 个字（用 □ 表示）。"
                f"只输出填入的 {gap} 个汉字，并用 <answer>...</answer> 包裹，不要输出其它文字。\n"
                f"文本：{query}\n\n检索结果：\n{_format_hits(hits)}"
            )
            raw = _chat_completion(endpoint, model, [{"role": "user", "content": prompt}], api_key=api_key)
            pred = _extract_fill(raw, gap)
        elif arm == "C_llm_agent":
            sys_prompt = (
                "你是古籍文献缺字补全助手。你拥有 `search_text` 原文检索工具（最多调用 3 轮）。\n"
                "规则：\n"
                "1. 第一步必须先调用检索工具核对原文，不可在未检索前直接猜测。\n"
                "2. 调用格式：只输出 <search_text>查询语句（保留上下文汉字，缺字处用□表示）</search_text>\n"
                "3. 收到检索结果后，若仍需换关键词可继续 <search_text>...</search_text>；"
                f"若已确认答案或检索无结果，只输出 <answer>恰好{gap}个汉字</answer>。"
            )
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"请补全缺失的 {gap} 个字：{query}"},
            ]
            pred = ""
            seen_doc_ids = set()
            for _ in range(max_rounds + 1):
                raw = _chat_completion(endpoint, model, msgs, api_key=api_key)
                sm = SEARCH_TAG_RE.search(raw)
                if sm and search_calls < max_rounds:
                    search_calls += 1
                    hits = retriever.search_text(sm.group(1).strip(), top_k=top_k)
                    for h in hits:
                        seen_doc_ids.add((h["doc_id"], h["title"]))
                    msgs.append({"role": "assistant", "content": raw})
                    msgs.append({"role": "user", "content": f"search_text 返回：\n{_format_hits(hits)}"})
                    continue
                pred = _extract_fill(raw, gap)
                break
            recall5 = int((q["doc_id"], q["title"]) in seen_doc_ids) if seen_doc_ids else 0
        else:
            raise ValueError(f"Unknown arm: {arm}")

        ch_hits, ch_tot, exact = _eval_prediction(pred, q["answer"], gap)
        records.append({
            "qid": q["qid"],
            "split": q["split"],
            "gap_len": gap,
            "answer": q["answer"],
            "pred": pred,
            "char_hits": ch_hits,
            "char_total": ch_tot,
            "exact": exact,
            "recall5": recall5,
            "search_calls": search_calls,
        })

    wall = round(time.perf_counter() - t_start, 2)
    summary = _aggregate_metrics(arm, records, wall)
    return summary, records


def _aggregate_metrics(arm: str, records: list[dict], wall: float) -> dict:
    buckets = defaultdict(list)
    for r in records:
        buckets[(r["split"], r["gap_len"])].append(r)
        buckets[("all", r["gap_len"])].append(r)

    out = {"arm": arm, "total_questions": len(records), "wall_seconds": wall}
    out["mean_search_calls"] = round(sum(r["search_calls"] for r in records) / max(1, len(records)), 3)
    for (split, gap), items in sorted(buckets.items()):
        c_sum = sum(r["char_hits"] for r in items)
        t_sum = sum(r["char_total"] for r in items)
        e_sum = sum(r["exact"] for r in items)
        r5_items = [r["recall5"] for r in items if r["recall5"] is not None]
        key = f"{split}_gap{gap}"
        out[key] = {
            "count": len(items),
            "char_acc": round(c_sum / max(1, t_sum), 4),
            "exact_acc": round(e_sum / max(1, len(items)), 4),
            "recall@5": round(sum(r5_items) / len(r5_items), 4) if r5_items else None,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--api-key-file", default="/root/Workspace/qwen4-freetoken-mtp/runtime/qwen4-api.key")
    parser.add_argument("--arms", nargs="+", default=["D_retrieval", "A_llm_direct", "B_llm_bm25", "C_llm_agent"])
    parser.add_argument("--limit", type=int, default=0, help="Optional per-split/gap cap for fast smoke runs")
    parser.add_argument("--max-chunks", type=int, default=0)
    args = parser.parse_args()

    all_q = [json.loads(l) for l in Path(args.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        grouped = defaultdict(list)
        for q in all_q:
            grouped[(q["split"], q["gap_len"])].append(q)
        questions = []
        for key in sorted(grouped):
            questions.extend(grouped[key][: args.limit])
    else:
        questions = all_q

    need_ret = any(a != "A_llm_direct" for a in args.arms)
    retriever = BM25GramRetriever(Path(args.chunks), max_chunks=args.max_chunks) if need_ret else None

    api_key = ""
    if args.api_key_file and Path(args.api_key_file).is_file():
        api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for arm in args.arms:
        summary, recs = run_arm(arm, questions, retriever, args.endpoint, args.model, api_key=api_key)
        summaries.append(summary)
        (out_dir / f"{arm}_predictions.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8",
        )
        print(f"[text-recovery] {json.dumps(summary, ensure_ascii=False)}", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
