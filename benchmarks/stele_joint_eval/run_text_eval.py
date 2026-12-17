"""Run Layer-1 text evaluation (T0: VLM direct, T1: CPU retrieval, T2: VLM+BM25, T3: VLM agent)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import time
import urllib.request

from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever
from benchmarks.text_recovery.corpus_builder import to_simplified
from stele3d.retrieval import compact


ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
SEARCH_TAG_RE = re.compile(r"<search_text>(.*?)</search_text>", re.DOTALL)


def chat_completion(
    endpoint: str,
    model: str,
    messages: list[dict],
    *,
    temperature: float = 0.0,
    max_tokens: int = 256,
    api_key: str = "",
    disable_thinking: bool = True,
) -> str:
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"].get("content") or ""


def _extract_fill(raw: str, gap_len: int) -> tuple[str, bool]:
    m = ANSWER_TAG_RE.search(raw)
    candidate = m.group(1).strip() if m else raw.strip()
    if "无法确定" in candidate or "未知" in candidate or "ABSTAIN" in candidate.upper():
        return "", True
    clean = compact(candidate)
    return clean[:gap_len], False


def _format_ret(ret: dict) -> str:
    hits = ret["hits"]
    if not hits:
        return "检索状态：no_match（未检索到匹配原文）"
    lines = [f"检索状态：{ret['status']}，候选答案：{ret['candidates']}"]
    for i, h in enumerate(hits, 1):
        fill = f" | 候选={h['matched_fill']}" if h.get("matched_fill") else ""
        lines.append(f"[{i}] 《{h['title']}》({h['edition']}, score={h['score']}{fill}): {h['snippet']}")
    return "\n".join(lines)


def eval_arm(
    arm: str,
    tasks: list[dict],
    retriever: JointRetriever | None,
    endpoint: str,
    model: str,
    *,
    api_key: str = "",
    disable_thinking: bool = True,
) -> tuple[dict, list[dict]]:
    records = []
    t0 = time.perf_counter()

    subset = [t for t in tasks if t.get("is_hard_t3")] if arm == "T3" else tasks
    for q in subset:
        gap = q["gap_len"]
        query = q["query"]
        search_calls = 0
        recall5 = None
        abstained = False
        pred = ""

        if arm == "T1":
            ret = retriever.search_with_status(query, top_k=5)
            search_calls = 1
            recall5 = int(any(h["doc_id"] == q["doc_id"] or h["title"] == q["title"] for h in ret["hits"]))
            if ret["status"] == "unique" and ret["unique_answer"]:
                pred = ret["unique_answer"][:gap]
            else:
                abstained = True
        elif arm == "T0":
            prompt = (
                f"请补全下面古籍文本中缺失的 {gap} 个字（用 □ 表示）。"
                f"只输出填入的 {gap} 个汉字，并用 <answer>...</answer> 包裹。\n文本：{query}"
            )
            raw = chat_completion(
                endpoint, model, [{"role": "user", "content": prompt}],
                api_key=api_key, disable_thinking=disable_thinking,
            )
            pred, abstained = _extract_fill(raw, gap)
        elif arm == "T2":
            ret = retriever.search_with_status(query, top_k=5)
            search_calls = 1
            recall5 = int(any(h["doc_id"] == q["doc_id"] or h["title"] == q["title"] for h in ret["hits"]))
            prompt = (
                f"请结合文献检索结果，补全文本中缺失的 {gap} 个字（用 □ 表示）。"
                f"若检索状态为 ambiguous 且语境无法区分，或完全无可靠依据，可输出 <answer>无法确定</answer>；"
                f"否则输出 <answer>恰好{gap}个汉字</answer>。\n文本：{query}\n\n{_format_ret(ret)}"
            )
            raw = chat_completion(
                endpoint, model, [{"role": "user", "content": prompt}],
                api_key=api_key, disable_thinking=disable_thinking,
            )
            pred, abstained = _extract_fill(raw, gap)
        elif arm == "T3":
            sys_prompt = (
                "你是古籍文献缺字补全助手。你拥有 `search_text` 原文检索工具（最多 3 轮）。\n"
                "规则：\n"
                "1. 第一步必须先调用检索工具核对原文，不可在未检索前直接猜测。\n"
                "2. 调用格式：只输出 <search_text>查询语句（保留上下文汉字，缺字处用□）</search_text>\n"
                f"3. 收到检索结果后，若仍需检索可继续 <search_text>...</search_text>；否则输出 <answer>恰好{gap}个汉字</answer>（无法确定可输出 <answer>无法确定</answer>）。"
            )
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"请补全缺失的 {gap} 个字：{query}"},
            ]
            seen = set()
            for _ in range(4):
                raw = chat_completion(
                    endpoint, model, msgs, api_key=api_key, disable_thinking=disable_thinking,
                )
                sm = SEARCH_TAG_RE.search(raw)
                if sm and search_calls < 3:
                    search_calls += 1
                    ret = retriever.search_with_status(sm.group(1).strip(), top_k=5)
                    for h in ret["hits"]:
                        seen.add((h["doc_id"], h["title"]))
                    msgs.append({"role": "assistant", "content": raw})
                    msgs.append({"role": "user", "content": _format_ret(ret)})
                    continue
                pred, abstained = _extract_fill(raw, gap)
                break
            recall5 = int((q["doc_id"], q["title"]) in seen) if seen else 0
        else:
            raise ValueError(f"Unknown arm: {arm}")

        p_norm = to_simplified(compact(pred))
        a_norm = to_simplified(compact(q["answer"]))
        ch_hits = sum(1 for i in range(min(len(p_norm), len(a_norm))) if p_norm[i] == a_norm[i])
        exact = int(len(p_norm) >= gap and p_norm[:gap] == a_norm[:gap])
        false_certain = int((not abstained) and exact == 0)

        records.append({
            "qid": q["qid"],
            "split": q["split"],
            "gap_len": gap,
            "answer": q["answer"],
            "pred": pred,
            "abstained": int(abstained),
            "false_certain": false_certain,
            "char_hits": ch_hits,
            "char_total": gap,
            "exact": exact,
            "recall5": recall5,
            "search_calls": search_calls,
        })

    wall = round(time.perf_counter() - t0, 2)
    buckets = defaultdict(list)
    for r in records:
        buckets[(r["split"], r["gap_len"])].append(r)
        buckets[("all", r["gap_len"])].append(r)

    summary: dict = {
        "arm": arm,
        "model": model,
        "total_questions": len(records),
        "wall_seconds": wall,
        "mean_search_calls": round(sum(r["search_calls"] for r in records) / max(1, len(records)), 3),
        "abstention_rate": round(sum(r["abstained"] for r in records) / max(1, len(records)), 4),
        "false_certain_rate": round(sum(r["false_certain"] for r in records) / max(1, len(records)), 4),
    }
    for (sp, gp), items in sorted(buckets.items()):
        r5 = [x["recall5"] for x in items if x["recall5"] is not None]
        summary[f"{sp}_gap{gp}"] = {
            "count": len(items),
            "char_acc": round(sum(x["char_hits"] for x in items) / max(1, sum(x["char_total"] for x in items)), 4),
            "exact_acc": round(sum(x["exact"] for x in items) / max(1, len(items)), 4),
            "recall@5": round(sum(r5) / len(r5), 4) if r5 else None,
        }
    return summary, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--variants", default="")
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--api-key-file", default="")
    parser.add_argument("--arms", nargs="+", default=["T1", "T0", "T2", "T3"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-disable-thinking", action="store_true")
    args = parser.parse_args()

    tasks = [json.loads(l) for l in Path(args.tasks).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        grouped = defaultdict(list)
        for t in tasks:
            grouped[(t["split"], t["gap_len"])].append(t)
        tasks = [x for k in sorted(grouped) for x in grouped[k][: args.limit]]

    need_ret = any(a != "T0" for a in args.arms)
    retriever = None
    if need_ret:
        chunks_path = Path(args.chunks)
        if args.variants and Path(args.variants).is_file():
            merged = Path(args.output) / "_merged_chunks.jsonl"
            merged.parent.mkdir(parents=True, exist_ok=True)
            merged.write_text(
                chunks_path.read_text(encoding="utf-8") + Path(args.variants).read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            retriever = JointRetriever(merged)
        else:
            retriever = JointRetriever(chunks_path)

    api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip() if args.api_key_file and Path(args.api_key_file).is_file() else ""
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for arm in args.arms:
        s, recs = eval_arm(
            arm, tasks, retriever, args.endpoint, args.model,
            api_key=api_key, disable_thinking=not args.no_disable_thinking,
        )
        summaries.append(s)
        (out_dir / f"{arm}_preds.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
        )
        print(f"[layer1] {json.dumps(s, ensure_ascii=False)}", flush=True)
    (out_dir / "text_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
