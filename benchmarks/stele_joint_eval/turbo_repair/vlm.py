"""Small OpenAI-compatible VLM client helpers for caption / judge / tool review."""
from __future__ import annotations

import base64
import io
import json
import re
import time
import urllib.request
from pathlib import Path

from PIL import Image

Q4_EP = "http://127.0.0.1:18000/v1"
Q4_MD = "qwen4-35b-a3b"
Q27_EP = "http://127.0.0.1:8004/v1"
Q27_MD = "/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf"
Q4_KEY_PATH = Path("/root/Test/demo/restore_demo/.qwen4.key")


def img_uri(im: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _q4_key() -> str:
    return Q4_KEY_PATH.read_text(encoding="utf-8").strip() if Q4_KEY_PATH.exists() else ""


def _post(endpoint: str, model: str, api_key: str, messages: list[dict], max_tokens: int = 900,
          temperature: float = 0.0, timeout: int = 300) -> str:
    body = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return (msg.get("content") or msg.get("reasoning_content") or "").strip()


def _messages(images: list[Image.Image], prompt: str) -> list[dict]:
    content = [{"type": "image_url", "image_url": {"url": img_uri(im)}} for im in images]
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def chat_text(backend: str, images: list[Image.Image], prompt: str, max_tokens: int = 900,
              temperature: float = 0.0, timeout: int = 300) -> str:
    if backend == "q4":
        ep, md, key = Q4_EP, Q4_MD, _q4_key()
    elif backend == "q27":
        ep, md, key = Q27_EP, Q27_MD, ""
    else:
        raise ValueError(backend)
    return _post(ep, md, key, _messages(images, prompt), max_tokens=max_tokens,
                 temperature=temperature, timeout=timeout)


def extract_json_tolerant(txt: str):
    """Extract the first complete JSON object from model text."""
    if not txt:
        return None
    # strip code fences
    s = re.sub(r"```(?:json)?", "", txt).strip()
    # direct parse
    try:
        return json.loads(s)
    except Exception:
        pass
    # balanced braces scan
    start = None
    depth = 0
    in_str = False
    esc = False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    frag = s[start:i + 1]
                    try:
                        return json.loads(frag)
                    except Exception:
                        # try trailing comma cleanup
                        try:
                            return json.loads(re.sub(r",\s*([}\]])", r"\1", frag))
                        except Exception:
                            start = None
    return None


def chat_json(backend: str, images: list[Image.Image], prompt: str, max_tokens: int = 900,
              timeout: int = 300) -> tuple[dict, str, float]:
    t0 = time.perf_counter()
    txt = chat_text(backend, images, prompt, max_tokens=max_tokens, timeout=timeout)
    dt = round(time.perf_counter() - t0, 2)
    obj = extract_json_tolerant(txt)
    if obj is None:
        raise ValueError(f"no JSON in reply: {txt[:300]!r}")
    return obj, txt, dt
