"""Remote VLM client: Qwen4-35B-A3B served on the 3090 host via SSH tunnel.

The 3090 runs the FreeToken deployment from
``/root/Workspace/qwen4-freetoken-mtp/runtime/serve-3d-lookup.sh``
(OpenAI-compatible API on 127.0.0.1:8000, 32K context, multimodal).
4090-side code reaches it through an ``ssh -L`` tunnel, so no docker port
publishing is needed.  Understanding/decoding moves to the 3090; the 4090
keeps only BAGEL prefill + Flow generation.

Environment overrides:
    UNIHIR_VLM_URL          direct base URL (skips tunnel), e.g. http://127.0.0.1:18000
    UNIHIR_VLM_KEY_FILE     API key file (default /root/.config_qwen4_key)
    UNIHIR_VLM_SSH_HOST     default root@10.176.54.42
    UNIHIR_VLM_SSH_PORT     default 10321
    UNIHIR_VLM_SSH_KEY      default ~/.ssh/id_ed25519_to3090
    UNIHIR_VLM_LOCAL_PORT   default 18000
    UNIHIR_VLM_REMOTE_PORT  default 8000
"""

import base64
import io
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

_tunnel_proc = None


def _ssh_cmd(local_port: int) -> list:
    host = os.environ.get("UNIHIR_VLM_SSH_HOST", "root@10.176.54.42")
    port = os.environ.get("UNIHIR_VLM_SSH_PORT", "10321")
    key = os.path.expanduser(os.environ.get("UNIHIR_VLM_SSH_KEY", "~/.ssh/id_ed25519_to3090"))
    remote_port = os.environ.get("UNIHIR_VLM_REMOTE_PORT", "8000")
    return [
        "ssh", "-i", key, "-o", "StrictHostKeyChecking=no",
        "-o", "BatchMode=yes", "-p", port, "-N",
        "-L", f"{local_port}:127.0.0.1:{remote_port}", host,
    ]


def ensure_tunnel() -> str:
    """Return the local base URL, starting the SSH tunnel if needed."""
    global _tunnel_proc
    direct = os.environ.get("UNIHIR_VLM_URL")
    if direct:
        return direct.rstrip("/")
    local_port = int(os.environ.get("UNIHIR_VLM_LOCAL_PORT", "18000"))
    url = f"http://127.0.0.1:{local_port}"
    if _tunnel_proc is not None and _tunnel_proc.poll() is None:
        return url
    _tunnel_proc = subprocess.Popen(
        _ssh_cmd(local_port),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/v1/models", timeout=3):
                return url
        except urllib.error.HTTPError:
            return url  # server reachable; only auth was rejected
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("SSH tunnel to 3090 VLM did not come up")


def _api_key() -> str:
    key_file = Path(os.environ.get("UNIHIR_VLM_KEY_FILE", "/root/.config_qwen4_key"))
    return key_file.read_text().strip()


def _image_b64(image) -> str:
    if isinstance(image, (str, os.PathLike)):
        data = Path(image).read_bytes()
    elif isinstance(image, Image.Image):
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        data = buf.getvalue()
    elif isinstance(image, (bytes, bytearray)):
        data = bytes(image)
    else:
        raise TypeError(f"unsupported image type: {type(image).__name__}")
    return base64.b64encode(data).decode()


def chat(prompt, image=None, images=None, max_tokens=512, temperature=0.0,
         model="qwen4-35b-a3b", disable_thinking=True, timeout=900) -> dict:
    """One OpenAI-style chat completion against the remote VLM."""
    url = ensure_tunnel()
    content = []
    all_images = ([image] if image is not None else []) + list(images or [])
    for img in all_images:
        content.append({"type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + _image_b64(img)}})
    content.append({"type": "text", "text": prompt})
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if disable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + _api_key()},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read())
    message = out["choices"][0]["message"]
    return {
        "text": (message.get("content") or "").strip(),
        "reasoning": (message.get("reasoning_content") or "").strip(),
        "usage": out.get("usage", {}),
        "finish_reason": out["choices"][0].get("finish_reason"),
    }


def _parse_json_object(text: str) -> dict:
    cleaned = text.strip().strip("`")
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object in VLM response: {text[:200]!r}")
    return json.loads(cleaned[start:end + 1])


CHAR_VERIFY_PROMPT = (
    "这是一张书法单字扫描图。请以 JSON 输出且只输出 JSON："
    '{"char":"识别的字符","damaged":true或false,'
    '"damage":"无或断笔/缺损/污渍/粘连及部位简述","confidence":0到1的小数}'
)


def verify_char(image, label=None, **kwargs) -> dict:
    """Single-character identity/damage check via the remote VLM.

    Polarity is deliberately not asked: it is determined exactly from image
    corner pixels by classical code, the VLM's judgement is unreliable.
    """
    prompt = CHAR_VERIFY_PROMPT
    if label:
        prompt += f'图中字符的标注标签是「{label}」，请判断识别字符是否与该标签一致，一并在 JSON 中输出 "label_match":true或false。'
    result = chat(prompt, image=image, max_tokens=kwargs.pop("max_tokens", 256), **kwargs)
    parsed = _parse_json_object(result["text"])
    parsed["_usage"] = result["usage"]
    return parsed


PAGE_TRANSCRIBE_PROMPT = (
    "这是一页竖排繁体古籍扫描图，部分文字破损。请按从右到左、从上到下的阅读顺序，"
    "逐行转写图中全部可辨认文字（纯文本，不要解释）；无法辨认的破损字用□占位。"
    "转写完另起一行列出你判断的破损字（字形+所在行序）。"
)


def transcribe_page(image, max_tokens=2048, **kwargs) -> dict:
    return chat(PAGE_TRANSCRIBE_PROMPT, image=image, max_tokens=max_tokens, **kwargs)
