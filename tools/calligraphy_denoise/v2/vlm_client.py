"""Small cached OpenAI-compatible client for candidate classification only."""
from __future__ import annotations

import argparse
import base64
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from contracts import dump

PROMPT = """你正在判断书法单字中一个已编号的局部候选。图1是原扫描，图2是当前二值图，彩色框不是笔画。请独立读字；不确定输出 unknown。判断候选属于 foreign、legitimate_stroke、observed_ink_loss、unobserved_ink_loss、ambiguous 之一，并给 action remove、add、keep、abstain 之一。不要输出坐标，不要根据常见字体补全。只输出 JSON：literal_read, kind, action, evidence, risk。"""


def image_data(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def parse(content):
    match = re.search(r"\{.*\}", content, re.S)
    if not match:
        raise ValueError("VLM response has no JSON object")
    value = json.loads(match.group())
    required = {"literal_read", "kind", "action", "evidence", "risk"}
    if set(value) != required or value["kind"] not in {"foreign", "legitimate_stroke", "observed_ink_loss", "unobserved_ink_loss", "ambiguous"} or value["action"] not in {"remove", "add", "keep", "abstain"}:
        raise ValueError(f"Invalid VLM schema: {value}")
    return value


def ask(key, board_path):
    payload = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": [
        {"type": "text", "text": PROMPT}, {"type": "image_url", "image_url": {"url": image_data(board_path)}}]}],
        "max_tokens": 180, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    request = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.urlopen(request, timeout=120) as response:
        value = json.loads(response.read())
    return parse(value["choices"][0]["message"]["content"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--boards", type=Path, required=True, help="JSONL with roi_id and board_path")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    key = Path("/root/Workspace/qwen4-freetoken-mtp/runtime/qwen4-api.key").read_text().strip()
    output = []
    for line in args.boards.read_text().splitlines()[:args.limit]:
        task = json.loads(line)
        started = time.time()
        record = {"roi_id": task["roi_id"], "board_path": task["board_path"], "prompt_version": "roi-v2-20261215"}
        try:
            record["response"] = ask(key, task["board_path"])
            record["status"] = "ok"
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as error:
            record["status"] = "error"
            record["error"] = str(error)
        record["elapsed_seconds"] = time.time() - started
        with args.out.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        output.append(record)
    dump(args.out.with_suffix(".summary.json"), {"count": len(output), "ok": sum(x["status"] == "ok" for x in output),
                                                   "mean_seconds": sum(x["elapsed_seconds"] for x in output) / max(1, len(output))})


if __name__ == "__main__":
    main()
