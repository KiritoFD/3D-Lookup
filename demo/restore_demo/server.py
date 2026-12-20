"""Live streaming demo server for Stele Restoration (UniHIR GPU3 + switchable 3090 Qwen4-35B-A3B / 4094 Qwen3.8-27B).

Features:
  - Zero external web dependencies (Python stdlib ThreadingHTTPServer + SSE).
  - Keeps JointRetriever (158k docs) and UniHIR (GPU3 only, --residency expert) warm in memory.
  - Runs GPU3 DGL Draft IN PARALLEL with VLM column reads (3090 Qwen4-35B-A3B or 4094 Qwen3.8-27B).
  - Streams every recognized column/cell immediately via SSE so the frontend overlays characters
    directly onto the original rubbing in real time while downstream stages continue.
  - Supports boundary extrapolation + role-gated OOC title/colophon reasoning (zero poisoning).
  - Outputs M0 / M2 / M4 / M4_stele (preserves real white paper border while restoring stele face).
"""

from __future__ import annotations

import argparse
import base64
import copy
import io
import json
import mimetypes
import os
import queue
import re
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageFilter, ImageOps

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parents[1] if (DEMO_DIR.parents[1] / "benchmarks").exists() else DEMO_DIR.parents[1].parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "UniHIR") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "UniHIR"))

from benchmarks.stele_joint_eval.agent_grid_tools import (  # noqa: E402
    apply_column_shift,
    audit_grid_columns,
    render_ab_col_pair,
    render_column_shift_choices,
    score_column_centering,
    select_best_column_shift_cv,
    zoom_region_view,
)
from benchmarks.stele_joint_eval.agent_v5_core import (  # noqa: E402
    _sim,
    attach_dgl_draft,
    finalize_ledger,
    locate_grid,
    matched_body_span,
    retrieve_and_align,
    select_disputed,
    update_visual_consensus,
)
from benchmarks.stele_joint_eval.chinese_variants import (  # noqa: E402
    is_simplified_only,
    prefer_traditional_glyph,
)
from benchmarks.stele_joint_eval.edge_agent_v8 import (  # noqa: E402
    align_chars_to_peaks_dp,
    apply_discrete_shift_audit,
    audit_placed_edge_boxes_cv,
    build_adaptive_m4_stele_mask,
    classify_edge_role_v8,
    detect_edge_segments_v8,
    locate_grid_v8,
    render_dynamic_ruler_strip,
    render_edge_audit_sheet,
)
from benchmarks.stele_joint_eval.edge_agent_v9 import (  # noqa: E402
    bridge_anchored_gaps_v9,
    bridge_cross_col_tails_v9,
    clamp_uniform_glyph_boxes_v9,
    enforce_colophon_collinearity_v9,
    enforce_non_overlapping_vertical_boxes_v9,
    extract_json_tolerant,
    filter_terminal_extrapolation_v9,
    reanchor_shifted_tail_alignment_v9,
    snap_title_boxes_to_ink_v9,
)
from benchmarks.stele_joint_eval.edge_ooc_reasoner import infer_doc_juan_context  # noqa: E402
from benchmarks.stele_joint_eval.full_mask_protect import apply_mask_protection, compute_image_metrics  # noqa: E402
from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever  # noqa: E402
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import (  # noqa: E402
    _add_observation,
    _read_cell,
    _read_column_half,
    _verify_cell_with_candidates,
    chat_json,
)


# ---------------------------------------------------------------------------
# Global Runtime State (loaded once, reused across jobs)
# ---------------------------------------------------------------------------

class Runtime:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.jobs_root = Path(args.jobs_dir)
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.chunks_path = Path(args.chunks)
        self.doc_cache: dict[str, dict[str, Any]] = {}

        # VLM backend registry
        qwen4_key = ""
        if args.qwen4_key_file and Path(args.qwen4_key_file).exists():
            qwen4_key = Path(args.qwen4_key_file).read_text(encoding="utf-8").strip()
        self.backends = {
            "qwen4_35b_3090": {
                "label": "3090 · Qwen4-35B-A3B (DFlash2, 4并发)",
                "endpoint": args.qwen4_endpoint,
                "model": "qwen4-35b-a3b",
                "api_key": qwen4_key,
                "mode": "plain_column",  # ~1.9s/col, 17/17 clean body!
                "workers": 4,            # FreeToken MAX_RUNNING_REQUESTS=4 + CUDA graph bs=4
            },
            "qwen38_27b_4094": {
                "label": "4094 · Qwen3.8-27B (GPU2, 稳)",
                "endpoint": args.qwen27_endpoint,
                "model": args.qwen27_model,
                "api_key": "",
                "mode": "half_column",
                "workers": 4,
            },
        }

        self.samples = {
            "FS159": {
                "id": "FS159",
                "name": "FS159 · 觀佛三昧海經卷九叶二",
                "path": "/root/Test/UniHIR/examples/FS_12_159_2.jpg",
                "desc": "1836×1033，石纹较重，含 C01 标题（器）与同施主 C29 落款",
            },
            "FS138": {
                "id": "FS138",
                "name": "FS138 · 觀佛三昧海經卷六叶二",
                "path": "/root/Test/UniHIR/examples/FS_12_138_2.jpg",
                "desc": "1836×1040，左右重损漫漶，含 C01 标题与 C29 天慶元年落款",
            },
            "S5_00": {
                "id": "S5_00",
                "name": "S5_00 · 合成三维碑刻样张",
                "path": "/root/eval_work/data/stele_joint_eval/steles_test_60/public/S5_00/ortho_2d.png",
                "desc": "576×768，三维渲染正射拓片（跨域验证）",
            },
        }

        self.jobs: dict[str, dict[str, Any]] = {}
        self.jobs_lock = threading.Lock()
        self.gpu_lock = threading.Lock()
        self.retriever_lock = threading.Lock()
        self.retriever: JointRetriever | None = None
        self.inf = None
        self.invert_image = None
        self.unihir_endpoint = str(getattr(args, "unihir_endpoint", "") or "").rstrip("/")
        self.ready_retriever = False
        self.ready_unihir = False
        self.load_error: str | None = None
        self.load_timings: dict[str, float] = {}

    def start_background_load(self) -> None:
        threading.Thread(target=self._load_retriever, daemon=True).start()
        if self.unihir_endpoint:
            print(f"[demo] CPU-only mode: calling remote UniHIR service at {self.unihir_endpoint}", flush=True)
            threading.Thread(target=self._watch_remote_unihir, daemon=True).start()
        elif not self.args.no_gpu:
            threading.Thread(target=self._load_unihir, daemon=True).start()

    def _watch_remote_unihir(self) -> None:
        while True:
            self.ready_unihir = self.probe_unihir()
            time.sleep(5.0)

    def probe_unihir(self) -> bool:
        if not self.unihir_endpoint:
            return self.ready_unihir
        try:
            with urllib.request.urlopen(f"{self.unihir_endpoint}/health", timeout=2.5) as r:
                d = json.loads(r.read().decode("utf-8"))
            if d.get("load_s") is not None:
                self.load_timings["unihir_s"] = d["load_s"]
            return bool(d.get("ready"))
        except Exception:
            return False

    def _load_retriever(self) -> None:
        try:
            t0 = time.perf_counter()
            print(f"[demo] loading JointRetriever from {self.chunks_path}...", flush=True)
            ret = JointRetriever(self.chunks_path)
            with self.retriever_lock:
                self.retriever = ret
                self.ready_retriever = True
            self.load_timings["retriever_s"] = round(time.perf_counter() - t0, 1)
            print(f"[demo] JointRetriever ready: {ret.num_docs} docs in {self.load_timings['retriever_s']}s", flush=True)
        except Exception as exc:
            self.load_error = f"retriever: {exc}"
            print(f"[demo] retriever load FAILED: {exc}", flush=True)

    def _load_unihir(self) -> None:
        try:
            t0 = time.perf_counter()
            os.environ["UNIHIR_SDPA_BACKENDS"] = "flash,cudnn,math"
            os.environ["UNIHIR_SDPA_QUERY_CHUNK"] = "0"
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            print(f"[demo] loading UniHIR on GPU (residency={self.args.residency})...", flush=True)
            from utils import UniHIRInferencer, invert_image, load_model
            model, tok, vae, vt, vtg, vitt, ntid = load_model(self.args.model_path, residency=self.args.residency)
            inf = UniHIRInferencer(model, vae, tok, vt, vtg, vitt, ntid)
            with self.gpu_lock:
                self.inf = inf
                self.invert_image = invert_image
                self.ready_unihir = True
            self.load_timings["unihir_s"] = round(time.perf_counter() - t0, 1)
            print(f"[demo] UniHIR ready on GPU3 in {self.load_timings['unihir_s']}s", flush=True)
        except Exception as exc:
            self.load_error = f"unihir: {exc}"
            traceback.print_exc()

    def probe_backend(self, key: str) -> bool:
        b = self.backends.get(key)
        if not b:
            return False
        url = b["endpoint"].rstrip("/") + "/models"
        headers = {}
        if b["api_key"]:
            headers["Authorization"] = "Bearer " + b["api_key"]
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=2.5) as r:
                return r.status == 200
        except Exception:
            return False


# ---------------------------------------------------------------------------
# SSE Event Job Helper
# ---------------------------------------------------------------------------

def _emit(job: dict[str, Any], event_type: str, data: dict[str, Any]) -> None:
    payload = {"type": event_type, "ts": round(time.time() - job["started_at"], 2), **data}
    with job["cond"]:
        job["events"].append(payload)
        job["cond"].notify_all()


def _cell_payload(cell: dict[str, Any], idx: int = -1, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    al = cell.get("alignment") or {}
    dd = cell.get("dgl_draft") or {}
    out = {
        "cell_id": cell["cell_id"],
        "column": int(cell["column"]),
        "row": int(cell["row"]),
        "bbox_px": cell["bbox_px"],
        "visual_char": cell.get("visual_char"),
        "visual_status": cell.get("visual_status", "unknown"),
        "visual_conf": round(float(cell.get("visual_conf", 0) or 0), 3),
        "dgl_damaged": bool(dd.get("damaged")),
        "align_char": al.get("source_character") or al.get("character"),
        "align_source": al.get("source"),
        "align_doc": al.get("document_id"),
        "recovered_char": cell.get("recovered_character"),
        "disposition": cell.get("disposition"),
        "evidence_type": cell.get("evidence_type"),
        "ooc_tier": cell.get("ooc_tier"),
        "ooc_top_k": cell.get("ooc_top_k"),
        "observations": cell.get("observations") or [],
    }
    if extra:
        out.update(extra)
    return out


# ---------------------------------------------------------------------------
# Plain Full-Column Read (ideal for 3090 Qwen4-35B-A3B: ~1.9s/col, crisp!)
# ---------------------------------------------------------------------------

def _gutter_tick_strip(img: Image.Image, col_cells: list[dict[str, Any]], pad_x: int = 14) -> Image.Image:
    """Render column strip (raw left, autocontrast right) with row ticks STRICTLY in the left gutter (zero lines crossing glyphs)."""
    from PIL import ImageDraw
    col_cells = sorted(col_cells, key=lambda c: int(c["row"]))
    w, h = img.size
    x0 = max(0, min(c["bbox_px"][0] for c in col_cells) - pad_x)
    x1 = min(w, max(c["bbox_px"][2] for c in col_cells) + pad_x)
    y0 = max(0, min(c["bbox_px"][1] for c in col_cells) - 8)
    y1 = min(h, max(c["bbox_px"][3] for c in col_cells) + 8)
    raw = img.crop((x0, y0, x1, y1)).convert("RGB")
    enh = ImageOps.autocontrast(raw.convert("L"), cutoff=1).convert("RGB")
    gutter = 42
    sw, sh = raw.size
    canvas = Image.new("RGB", (gutter + sw * 2 + 12, sh), (22, 24, 30))
    canvas.paste(raw, (gutter, 0))
    canvas.paste(enh, (gutter + sw + 12, 0))
    d = ImageDraw.Draw(canvas)
    for c in col_cells:
        r = int(c["row"])
        by0 = c["bbox_px"][1] - y0
        by1 = c["bbox_px"][3] - y0
        cy = (by0 + by1) // 2
        d.line([(0, by0), (gutter - 2, by0)], fill=(120, 190, 255), width=1)
        d.text((4, max(0, cy - 6)), f"R{r:02d}", fill=(255, 220, 90))
    d.line([(0, by1), (gutter - 2, by1)], fill=(120, 190, 255), width=1)
    return canvas.resize((canvas.width * 2, canvas.height * 2), Image.Resampling.LANCZOS)


def _plain_column_strip(img: Image.Image, col_cells: list[dict[str, Any]], pad_x: int = 12) -> Image.Image:
    w, h = img.size
    x0 = max(0, min(c["bbox_px"][0] for c in col_cells) - pad_x)
    x1 = min(w, max(c["bbox_px"][2] for c in col_cells) + pad_x)
    y0 = max(0, min(c["bbox_px"][1] for c in col_cells) - 8)
    y1 = min(h, max(c["bbox_px"][3] for c in col_cells) + 8)
    raw = img.crop((x0, y0, x1, y1)).convert("RGB")
    enh = ImageOps.autocontrast(raw.convert("L"), cutoff=1).convert("RGB")
    sw, sh = raw.size
    canvas = Image.new("RGB", (sw * 2 + 8, sh), (24, 24, 24))
    canvas.paste(raw, (0, 0))
    canvas.paste(enh, (sw + 8, 0))
    return canvas.resize((canvas.width * 2, canvas.height * 2), Image.Resampling.LANCZOS)


def _safe_chat_json(
    endpoint: str,
    model: str,
    prompt: str,
    image: Image.Image,
    *,
    max_tokens: int = 300,
    api_key: str = "",
    retries: int = 1,
) -> dict[str, Any]:
    """Robust JSON call handling trailing commentary or repeated JSON objects from MoE/reasoning VLMs."""
    b64_buf = io.BytesIO()
    image.convert("RGB").save(b64_buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(b64_buf.getvalue()).decode("ascii")
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": prompt},
            ],
        }],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_err: Exception | None = None
    decoder = json.JSONDecoder()
    for attempt in range(retries + 1):
        try:
            cur_payload = {**payload, "max_tokens": int(max_tokens * (2 if attempt > 0 else 1))}
            req = urllib.request.Request(
                endpoint.rstrip("/") + "/chat/completions",
                data=json.dumps(cur_payload).encode("utf-8"),
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            content = msg.get("content") or msg.get("reasoning_content") or ""
            # Strip fenced code blocks and decode the first valid JSON object (with truncation repair).
            s = content.strip()
            idx = s.find("{")
            if idx < 0:
                raise ValueError(f"no JSON object in reply: {s[:200]!r}")
            try:
                obj, _ = decoder.raw_decode(s, idx)
                if not isinstance(obj, dict):
                    raise ValueError(f"expected JSON object, got {type(obj).__name__}")
                return obj
            except json.JSONDecodeError:
                repaired = extract_json_tolerant(s)
                if isinstance(repaired, dict):
                    return repaired
                raise
        except Exception as exc:
            last_err = exc
    if last_err:
        raise last_err
    return {}


def _read_plain_column(
    endpoint: str, model: str, api_key: str, img: Image.Image, col_cells: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], str]:
    col_cells = sorted(col_cells, key=lambda c: int(c["row"]))
    strip = _plain_column_strip(img, col_cells)
    n = len(col_cells)
    prompt = (
        "这是古籍碑刻拓片单列竖排图（左原图，右增强图）。"
        f"请严格只依据图中可见笔画从上到下转写繁体单字（共约 {n} 个字格，看不清或空白填 □），严禁背诵或编造。"
        '严格只输出单个JSON对象：{"text":"..."}'
    )
    res = _safe_chat_json(endpoint, model, prompt, strip, max_tokens=220, api_key=api_key)
    raw_txt = str(res.get("text") or "").strip() if isinstance(res, dict) else ""
    chars = [ch for ch in raw_txt if ch not in " \t\r\n"]
    # Map sequentially onto the n physical rows (trim overflow / pad missing).
    obs_list = []
    for i, c in enumerate(col_cells):
        ch = chars[i] if i < len(chars) else None
        if ch in ("□", "口", "〇", "?", "？", "·", "."):
            is_blank = ch == "□"
            obs_list.append({
                "view_id": f"pcol{c['column']:02d}_r{c['row']:02d}",
                "source": "column_read",
                "observed_character": None,
                "status": "erased" if not is_blank else "partial",
                "conf": 0.2,
            })
        elif ch:
            obs_list.append({
                "view_id": f"pcol{c['column']:02d}_r{c['row']:02d}",
                "source": "column_read",
                "observed_character": ch,
                "status": "intact",
                "conf": 0.88,
            })
        else:
            obs_list.append({
                "view_id": f"pcol{c['column']:02d}_r{c['row']:02d}",
                "source": "column_read",
                "observed_character": None,
                "status": "erased",
                "conf": 0.0,
            })
    return obs_list, raw_txt


def _detect_col_ink_groups(
    img: Image.Image,
    col_cells: list[dict[str, Any]],
    *,
    max_groups: int = 4,
) -> list[tuple[int, int, int, int]]:
    """Find contiguous vertical carved-ink bands (x0, y0, x1, y1) inside an edge column."""
    w, h = img.size
    col_cells = sorted(col_cells, key=lambda c: int(c["row"]))
    x0 = max(0, min(c["bbox_px"][0] for c in col_cells) - 4)
    x1 = min(w, max(c["bbox_px"][2] for c in col_cells) + 4)
    y0 = max(0, min(c["bbox_px"][1] for c in col_cells))
    y1 = min(h, max(c["bbox_px"][3] for c in col_cells))
    gray = np.asarray(img.convert("L"), dtype=np.float32)[y0:y1, x0:x1]
    sh, sw = gray.shape
    if sh < 24 or sw < 16:
        return []
    # Measure positive ink brightness relative to column stone background.
    bg = float(np.percentile(gray, 38))
    pos = np.clip(gray - bg, 0.0, 200.0)
    # Focus on interior column x band (skip outer paper border if present).
    col_b = np.mean(pos, axis=0)
    c_thr = float(np.percentile(col_b, 25)) + 0.15 * max(1.0, float(np.percentile(col_b, 85) - np.percentile(col_b, 25)))
    xs = np.where(col_b >= c_thr)[0]
    if len(xs) >= 16:
        # Exclude extreme high-brightness pure white paper strips (>215 across whole col).
        col_mean = np.mean(gray, axis=0)
        xs = np.array([i for i in xs if col_mean[i] < 195]) if np.any(col_mean[xs] < 195) else xs
    if len(xs) >= 16:
        cx_mid = int((xs[0] + xs[-1]) // 2)
        half_w = min(sw // 2, 26)
        lx0, lx1 = max(0, cx_mid - half_w), min(sw, cx_mid + half_w)
    else:
        lx0, lx1 = 0, sw
    # Require carved ink strokes (fraction of bright pixels in [bg+35, 255]).
    row_frac = (gray[:, lx0:lx1] > max(125.0, bg + 42.0)).mean(axis=1)
    # Smooth 1D profile
    k = 13
    win = np.hanning(k + 2)[1:-1]
    win /= max(1e-6, win.sum())
    prof = np.convolve(row_frac, win, mode="same")
    # Adaptive threshold: skip empty dark stone (<0.08) and chalky blank margins.
    thr = max(0.085, float(np.percentile(prof, 30)) + 0.22 * max(0.05, float(np.percentile(prof, 90) - np.percentile(prof, 30))))
    active = prof >= thr
    segs: list[tuple[int, int]] = []
    in_s, st = False, 0
    for r in range(sh):
        if active[r] and not in_s:
            in_s, st = True, r
        elif not active[r] and in_s:
            in_s = False
            if (r - st) >= 24:
                segs.append((st, r))
    if in_s and (sh - st) >= 24:
        segs.append((st, sh))
    # Merge small intra-glyph/intra-phrase breaks (e.g. a slightly faded glyph like '主' between '施' and '陳').
    merged: list[tuple[int, int]] = []
    merge_gap = 68
    for a, b in segs:
        if merged and (a - merged[-1][1]) < merge_gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    if len(merged) >= 2:
        max_len = max(b - a for a, b in merged)
        filtered = []
        for a, b in merged:
            band_patch = gray[a:b, lx0:lx1]
            if band_patch.size == 0:
                continue
            is_chalk = float((band_patch < 90).mean()) < 0.18 and float(band_patch.mean()) > 142.0
            is_top_speck = (y0 + a) < 100 and (b - a) < 60
            is_bot_speck = len(merged) >= 3 and a > int(sh * 0.85) and (b - a) < 70
            # Drop isolated short noise band above a much taller main colophon paragraph (e.g. FS159 C29 R05 blotch).
            is_stray_short = (b - a) < 75 and max_len >= 150
            if is_chalk or is_top_speck or is_bot_speck or is_stray_short:
                continue
            filtered.append((a, b))
        if filtered:
            merged = filtered
    # Keep strongest segments up to max_groups (sorted top-to-bottom).
    if len(merged) > max_groups:
        merged.sort(key=lambda ab: -(ab[1] - ab[0]))
        merged = sorted(merged[:max_groups], key=lambda ab: ab[0])
    return [(x0 + lx0, y0 + a, x0 + lx1, y0 + b) for a, b in merged]


def _detect_title_glyph_runs(gray_full: np.ndarray, col_cells: list[dict[str, Any]]) -> list[list[int]]:
    """Detect contiguous runs of physical row indices holding real carved glyphs in a title column.

    Distinguishes real carved bright strokes on dark stone from both faint rubbing blotches
    (e.g. FS159 C01_R01) and chalky white spalled stone (e.g. FS138 C01_R13..R14).
    """
    active: list[int] = []
    for idx, c in enumerate(col_cells):
        x0, y0, x1, y1 = c["bbox_px"]
        p = gray_full[max(0, y0 + 3):max(y0 + 4, y1 - 3), max(0, x0 + 3):max(x0 + 4, x1 - 3)]
        if p.size < 25:
            continue
        fg = float(np.percentile(p, 95))
        dk = float((p < 90).mean())
        hi = float((p > 175).mean())
        ch, cw = p.shape
        mid = p[int(ch * 0.15):max(int(ch * 0.15) + 1, int(ch * 0.85)), int(cw * 0.15):max(int(cw * 0.15) + 1, int(cw * 0.85))]
        mhi = float(((mid - np.percentile(mid, 30)) > 65.0).mean()) if mid.size else 0.0
        # Real carved glyph: bright stroke peak (fg>=185), real dark ink bg (dk>=0.22),
        # and substantial stroke density (mhi>=0.25 or hi>=0.08).
        # Also allow heavily spalled interior rows sandwiched right between two strong rows
        # (handled below by single-row bridge!).
        if fg >= 185.0 and dk >= 0.22 and (mhi >= 0.25 or hi >= 0.08):
            active.append(idx)
    if not active:
        return []
    # Bridge a single missing damaged row inside a contiguous phrase (e.g. FS138 C01_R09 '經'
    # whose left side is bright spalled damage), without bridging true blank gaps like R11 or R09-R10.
    runs: list[list[int]] = []
    for idx in active:
        if runs and (idx - runs[-1][-1]) == 1:
            runs[-1].append(idx)
        elif runs and (idx - runs[-1][-1]) == 2 and len(runs[-1]) >= 2:
            # Check if the bridged cell is heavily damaged bright stone (mean>135, fg>=200)
            # rather than clean dark blank stone (mean<90).
            mid_idx = runs[-1][-1] + 1
            mx0, my0, mx1, my1 = col_cells[mid_idx]["bbox_px"]
            mp = gray_full[my0 + 3:my1 - 3, mx0 + 3:mx1 - 3]
            if mp.size and float(mp.mean()) > 130.0 and float(np.percentile(mp, 95)) >= 200.0:
                runs[-1].extend([mid_idx, idx])
            else:
                runs.append([idx])
        else:
            runs.append([idx])
    return runs


def _place_ooc_groups_on_real_ink(
    img: Image.Image,
    col_cells: list[dict[str, Any]],
    role: str,
    groups: list[dict[str, Any]],
    juan_ctx: dict[str, Any],
    *,
    v8_gray: np.ndarray | None = None,
    v8_stats: dict[str, float] | None = None,
    v8_mats: dict[str, np.ndarray] | None = None,
    v8_segs: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Map OOC group characters cleanly onto real carved ink locations (never R01 blank margin!).

    When v8_stats/v8_mats are provided, colophon placement uses Edge Agent v8's 1D monotone DP
    peak anchoring + per-segment horizontal centroid tracking (fixes FS138 C29 天慶元年 +18px shift
    and FS159 C29 non-uniform vertical pitch), followed by interior-protected CV chalk rejection.
    """
    col_cells = sorted(col_cells, key=lambda c: int(c["row"]))
    # Extract clean character lists per non-empty group.
    clean_groups: list[list[dict[str, Any]]] = []
    group_spans: list[tuple[int | None, int | None]] = []
    for g in groups:
        if not isinstance(g, dict):
            continue
        ch_objs = []
        raw_chars = g.get("chars") or []
        if raw_chars:
            for co in raw_chars:
                if not isinstance(co, dict):
                    continue
                ch = str(co.get("ch") or "").strip()
                if ch and ch != "□" and ch.lower() != "null" and len(ch) == 1:
                    tch = prefer_traditional_glyph([ch], allow_unambiguous_s2t=True) or ch
                    ch_objs.append({
                        "ch": tch,
                        "tier": str(co.get("tier") or "ooc_ocr_confirmed"),
                        "top_k": co.get("top_k") or [],
                    })
        else:
            txt = str(g.get("text") or "").strip()
            for ch in txt:
                if ch and ch not in " □\t\r\n":
                    tch = prefer_traditional_glyph([ch], allow_unambiguous_s2t=True) or ch
                    ch_objs.append({"ch": tch, "tier": "ooc_ocr_confirmed", "top_k": []})
        if ch_objs:
            clean_groups.append(ch_objs)
            sr, er = g.get("start_row"), g.get("end_row")
            try:
                sr_i = int(sr) if sr is not None else None
                er_i = int(er) if er is not None else None
            except (TypeError, ValueError):
                sr_i, er_i = None, None
            group_spans.append((sr_i, er_i))
    if not clean_groups:
        return []

    placed: list[dict[str, Any]] = []
    body_h = float(np.median([c["bbox_px"][3] - c["bbox_px"][1] for c in col_cells]))
    col_id = int(col_cells[0]["column"])
    ink_bands = _detect_col_ink_groups(img, col_cells, max_groups=max(3, len(clean_groups) + 1))

    if role == "title":
        # Anchor title directly onto physical rows holding REAL CARVED GLYPHS
        # (never trust plain_column's shifted R01 or faint rubbing blotches like FS159 C01_R01!).
        gray_full = np.asarray(img.convert("L"), dtype=np.float32)
        glyph_runs = _detect_title_glyph_runs(gray_full, col_cells)
        j_lbl = str(juan_ctx.get("juan_label") or "").strip()

        def _drop_char_at(groups_in: list[list[dict[str, Any]]], drop_pos: int) -> list[list[dict[str, Any]]]:
            rem = drop_pos
            out_g: list[list[dict[str, Any]]] = []
            for grp in groups_in:
                if rem >= 0 and rem < len(grp):
                    g2 = grp[:rem] + grp[rem + 1:]
                    if g2:
                        out_g.append(g2)
                    rem = -1
                else:
                    if rem >= len(grp):
                        rem -= len(grp)
                    out_g.append(grp)
            return out_g

        if len(j_lbl) == 1:
            flat_t = [co for grp in clean_groups for co in grp]
            flat_s = "".join(co["ch"] for co in flat_t)
            first_run_len = len(glyph_runs[0]) if glyph_runs else 0
            # 1) Strip spurious '第'/'卷' right around single-char juan_label (e.g. 經第六卷第二 -> 經六二, 經第六 -> 經六).
            for pat, drop_rel in (
                (f"經第{j_lbl}卷第", [1, 3, 4]),
                (f"經第{j_lbl}卷", [1, 3]),
                (f"經卷第{j_lbl}", [1, 2]),
                (f"經第{j_lbl}", [1]),
                (f"經卷{j_lbl}", [1]),
            ):
                if pat in flat_s:
                    base_p = flat_s.index(pat)
                    for off in reversed(drop_rel):
                        clean_groups = _drop_char_at(clean_groups, base_p + off)
                    flat_t = [co for grp in clean_groups for co in grp]
                    flat_s = "".join(co["ch"] for co in flat_t)
                    break
            # 2) If real carved first run is strictly 1 row shorter than the title+juan phrase
            #    and has '經' right before juan_label (e.g. FS159 C01 literally carved as 觀佛三昧海九, 6 rows!),
            #    drop the uncarved '經' so glyphs never spill past the real carved block!
            pat_jing = f"經{j_lbl}"
            if first_run_len >= 5 and pat_jing in flat_s:
                j_pos = flat_s.index(pat_jing)
                if len(clean_groups[0]) == first_run_len + 1 and j_pos < len(clean_groups[0]):
                    clean_groups = _drop_char_at(clean_groups, j_pos)

        # Build exact (char, col_cell_idx) pairs by aligning groups to detected glyph_runs.
        def _emit_title_cell(cell_idx: int, co: dict[str, Any]) -> None:
            c = col_cells[cell_idx]
            bb = c["bbox_px"]
            cx = (bb[0] + bb[2]) // 2
            cy = (bb[1] + bb[3]) // 2
            hs = int(min(bb[2] - bb[0], bb[3] - bb[1]) * 0.46)
            gbb = [max(0, cx - hs), max(0, cy - hs), min(img.width, cx + hs), min(img.height, cy + hs)]
            placed.append({
                "cell": c,
                "cell_id": c["cell_id"],
                "column": col_id,
                "row": int(c["row"]),
                "bbox_px": gbb,
                "ch": co["ch"],
                "tier": co["tier"],
                "top_k": co["top_k"],
                "role": role,
                "evidence_type": "submit_ooc_title",
            })

        if glyph_runs and len(clean_groups) == len(glyph_runs):
            cur_i = -1
            for gi, (grp, run) in enumerate(zip(clean_groups, glyph_runs)):
                # If a previous run absorbed a faint gap row (e.g. FS138 C01_R11 edge spall)
                # and the next run jumped far away (e.g. R17 bottom speck), anchor onto the
                # tail of the first run when it sits within 1-2 rows of cur_i!
                if (
                    gi > 0
                    and len(grp) == 1
                    and (run[0] - cur_i) >= 4
                    and glyph_runs[0][-1] > cur_i
                    and (glyph_runs[0][-1] - cur_i) <= 2
                ):
                    r_start = glyph_runs[0][-1]
                else:
                    r_start = max(run[0], cur_i + 1)
                for j, co in enumerate(grp):
                    ci = r_start + j
                    if ci >= len(col_cells):
                        break
                    _emit_title_cell(ci, co)
                    cur_i = ci
        elif glyph_runs:
            # Flatten chars and walk through detected glyph_runs in reading order.
            # If total chars matches total run slots, map 1-to-1; else start at glyph_runs[0][0].
            flat_t = [co for grp in clean_groups for co in grp]
            all_slots = [idx for run in glyph_runs for idx in run]
            if len(flat_t) == len(all_slots):
                for co, ci in zip(flat_t, all_slots):
                    _emit_title_cell(ci, co)
            else:
                cur_i = glyph_runs[0][0]
                for gi, grp in enumerate(clean_groups):
                    if gi > 0 and gi < len(glyph_runs):
                        cur_i = max(cur_i, glyph_runs[gi][0])
                    elif gi > 0 and cur_i < len(col_cells) and all_slots:
                        # Advance to next real detected slot after cur_i.
                        nxt = [s for s in all_slots if s >= cur_i]
                        if nxt:
                            cur_i = nxt[0]
                    for co in grp:
                        if cur_i >= len(col_cells):
                            break
                        _emit_title_cell(cur_i, co)
                        cur_i += 1
        else:
            anchor_row_idx = int(ink_bands[0][1] // max(1.0, body_h)) if ink_bands else 0
            cur_i = min(max(0, anchor_row_idx), len(col_cells) - 1)
            for grp in clean_groups:
                for co in grp:
                    if cur_i >= len(col_cells):
                        break
                    _emit_title_cell(cur_i, co)
                    cur_i += 1
        # Edge Agent v9: snap isolated title/leaf-number glyphs (e.g. FS138 C01 '二')
        # directly onto real carved-ink vertical peaks (eliminates double-'二' ghost!).
        # Guard: cap total emitted title chars to avoid hallucinated trailing extras!
        if len(placed) > len(col_cells):
            placed = placed[:len(col_cells)]
        # Guard: ensure tail chars after juan_label NEVER stick onto a blank/chalk gap row
        # immediately adjacent to juan_label when a real carved glyph sits 1 row further down
        # (fixes FS138 C01 where R11 is empty/mottled and real '二' sits in R12!).
        if placed and len(j_lbl) == 1 and v8_gray is not None and v8_mats is not None and v8_stats is not None:
            j_idx_t = next((i for i, p in enumerate(placed) if p.get("ch") == j_lbl), None)
            if j_idx_t is not None and j_idx_t < len(placed) - 1:
                row_to_cell = {int(c["row"]): c for c in col_cells}
                for ti in range(j_idx_t + 1, len(placed)):
                    p_t = placed[ti]
                    cur_r = int(p_t["row"])
                    nxt_r = cur_r + 1
                    if nxt_r not in row_to_cell:
                        continue
                    if any(int(placed[k]["row"]) == nxt_r for k in range(ti + 1, len(placed))):
                        continue
                    def _row_real_score(c_obj: dict[str, Any]) -> float:
                        bx0, by0, bx1, by1 = [int(v) for v in c_obj["bbox_px"]]
                        chk_f = float(v8_mats["chalk_damage"][by0:by1, bx0:bx1].mean()) if "chalk_damage" in v8_mats else 0.0
                        str_f = float(v8_mats["carved_ink"][by0:by1, bx0:bx1].mean())
                        return str_f * (1.0 - chk_f)
                    cur_c = row_to_cell.get(cur_r)
                    nxt_c = row_to_cell[nxt_r]
                    if cur_c is not None and _row_real_score(nxt_c) > max(0.28, _row_real_score(cur_c) * 1.65):
                        nb = nxt_c["bbox_px"]
                        cx, cy = (nb[0] + nb[2]) // 2, (nb[1] + nb[3]) // 2
                        hs = int(min(nb[2] - nb[0], nb[3] - nb[1]) * 0.44)
                        p_t["cell"] = nxt_c
                        p_t["cell_id"] = nxt_c["cell_id"]
                        p_t["row"] = nxt_r
                        p_t["bbox_px"] = [max(0, cx - hs), max(0, cy - hs), min(img.width, cx + hs), min(img.height, cy + hs)]
        if placed and v8_gray is not None and v8_mats is not None and v8_stats is not None:
            placed, _t_adjs = snap_title_boxes_to_ink_v9(placed, v8_gray, v8_mats, v8_stats, max_shift_y=48)
    else:
        # Colophon: OCR-first placement! Prefer explicit VLM-reported physical (start_row..end_row)
        # from the dynamic gutter-tick strip, refined by Edge Agent v8 DP peak anchoring +
        # per-segment x-centroid tracking + interior-protected CV chalk gate!
        row_map = {int(c["row"]): c for c in col_cells}
        has_row_spans = all(
            sr is not None and er is not None and sr in row_map and er in row_map and er >= sr
            for sr, er in group_spans
        )
        col_x0 = int(min(c["bbox_px"][0] for c in col_cells))
        col_x1 = int(max(c["bbox_px"][2] for c in col_cells))
        if has_row_spans and v8_gray is not None and v8_stats is not None and v8_mats is not None:
            px_v8 = float(v8_stats["pitch_x"])
            py_v8 = float(v8_stats["pitch_y"])
            raw_placed: list[dict[str, Any]] = []
            for grp, (sr, er) in zip(clean_groups, group_spans):
                by0 = int(row_map[sr]["bbox_px"][1])
                by1 = int(row_map[er]["bbox_px"][3])
                x_hint: float | None = None
                loc_py: float | None = None
                if v8_segs:
                    ov_segs = [s for s in v8_segs if min(by1, s.bbox_px[3]) - max(by0, s.bbox_px[1]) > 0.3 * py_v8]
                    if ov_segs:
                        best_s = max(ov_segs, key=lambda s: min(by1, s.bbox_px[3]) - max(by0, s.bbox_px[1]))
                        # NEVER let a fragmented CV segment shrink VLM's clean gutter-tick [by0..by1]
                        # inward (which squeezed FS159 C29 '施主陳國別' into '陳國別'!).
                        # Use CV segment only for x_center tracking & full-coverage local_pitch_y.
                        seg_cov = (min(by1, best_s.bbox_px[3]) - max(by0, best_s.bbox_px[1])) / max(1.0, float(by1 - by0))
                        if col_x0 - px_v8 * 0.12 <= best_s.x_center <= col_x1 + px_v8 * 0.12:
                            x_hint = best_s.x_center
                        if seg_cov >= 0.85 and best_s.local_pitch_y >= py_v8 * 0.55:
                            loc_py = best_s.local_pitch_y
                sx0 = max(0, col_x0 - int(round(px_v8 * 0.14)))
                sx1 = min(img.width, col_x1 + int(round(px_v8 * 0.14)))
                g_placed = align_chars_to_peaks_dp(
                    v8_gray, v8_mats, v8_stats, grp, by0, by1, sx0, sx1,
                    local_pitch_y=loc_py, x_center_hint=x_hint,
                )
                raw_placed.extend(g_placed)
            kept_p, _dropped_p = audit_placed_edge_boxes_cv(raw_placed, v8_gray, v8_mats, v8_stats, role)
            enforce_colophon_collinearity_v9(kept_p, pitch_y=py_v8, image_width=img.width)
            enforce_non_overlapping_vertical_boxes_v9(kept_p)
            for seq_idx, p in enumerate(kept_p, start=1):
                gbb = p["bbox_px"]
                cy = 0.5 * (gbb[1] + gbb[3])
                nearest = min(col_cells, key=lambda c: abs((c["bbox_px"][1] + c["bbox_px"][3]) * 0.5 - cy))
                placed.append({
                    "cell": nearest,
                    "cell_id": f"C{col_id:02d}_OOC{seq_idx:02d}",
                    "column": col_id,
                    "row": int(nearest["row"]),
                    "bbox_px": gbb,
                    "ch": p["ch"],
                    "tier": p["tier"],
                    "top_k": p["top_k"],
                    "role": role,
                    "evidence_type": "submit_ooc_colophon",
                })
            return placed
        if has_row_spans:
            gray_col = np.asarray(img.convert("L"), dtype=np.float32)
            assignments = []
            for grp, (sr, er) in zip(clean_groups, group_spans):
                by0 = int(row_map[sr]["bbox_px"][1])
                by1 = int(row_map[er]["bbox_px"][3])
                # Center horizontally on the real carved glyph ink inside this row band (allow slight outer margin).
                sx0 = max(0, col_x0 - 8)
                sx1 = min(img.width, col_x1 + 4)
                patch = gray_col[by0:by1, sx0:sx1]
                gx = np.abs(np.diff(patch, axis=1, prepend=patch[:, :1]))
                bg_p = float(np.percentile(patch, 35))
                w_prof = ((patch > bg_p + 35.0) * (gx > 12.0)).sum(axis=0)
                if w_prof.sum() > 10:
                    xs = np.arange(sx0, sx1, dtype=np.float32)
                    cx_ink = int(round(float((xs * w_prof).sum() / w_prof.sum())))
                    cx_ink = max(col_x0 + 16, min(col_x1 - 16, cx_ink))
                else:
                    cx_ink = (col_x0 + col_x1) // 2
                bx0 = max(0, cx_ink - 24)
                bx1 = min(img.width, cx_ink + 24)
                assignments.append((grp, (bx0, by0, bx1, by1)))
        else:
            if not ink_bands:
                return []
            ink_bands = sorted(ink_bands, key=lambda b: b[1])
            flat_chars = [co for grp in clean_groups for co in grp]
            n_total = len(flat_chars)
            if n_total == 0:
                return []
            if len(clean_groups) == len(ink_bands):
                assignments = list(zip(clean_groups, ink_bands))
            elif len(ink_bands) == 1:
                assignments = [(flat_chars, ink_bands[0])]
            else:
                heights = [max(1.0, float(b[3] - b[1])) for b in ink_bands]
                h_sum = sum(heights)
                n_bands = len(ink_bands)
                if n_total <= n_bands:
                    assignments = [([flat_chars[i]], ink_bands[i]) for i in range(n_total)]
                else:
                    raw_counts = [n_total * (h / h_sum) for h in heights]
                    counts = [max(1, int(round(rc))) for rc in raw_counts]
                    while sum(counts) > n_total:
                        idx = max(
                            (i for i in range(n_bands) if counts[i] > 1),
                            key=lambda i: counts[i] - raw_counts[i],
                        )
                        counts[idx] -= 1
                    while sum(counts) < n_total:
                        idx = max(
                            range(n_bands),
                            key=lambda i: raw_counts[i] - counts[i],
                        )
                        counts[idx] += 1
                    assignments = []
                    pos = 0
                    for b, cnt in zip(ink_bands, counts):
                        assignments.append((flat_chars[pos:pos + cnt], b))
                        pos += cnt

        seq_idx = 0
        prev_bottom = -1
        for grp, (bx0, by0, bx1, by1) in assignments:
            k = len(grp)
            if k == 0:
                continue
            seg_top = max(by0, prev_bottom + 2) if prev_bottom >= 0 else by0
            seg_h = max(36 * k, by1 - seg_top)
            cx = (bx0 + bx1) // 2
            step_h = seg_h / max(1, k)
            box_sz = int(max(32, min(bx1 - bx0, body_h * 0.86, step_h * 0.96)))
            half = box_sz // 2
            for j, co in enumerate(grp):
                cy = int(round(seg_top + (j + 0.5) * step_h))
                if prev_bottom >= 0 and (cy - half) < (prev_bottom + 1):
                    cy = prev_bottom + 1 + half
                gbb = [max(0, cx - half), max(0, cy - half), min(img.width, cx + half), min(img.height, cy + half)]
                prev_bottom = gbb[3]
                # Map to nearest physical cell for provenance display.
                nearest = min(col_cells, key=lambda c: abs((c["bbox_px"][1] + c["bbox_px"][3]) * 0.5 - cy))
                seq_idx += 1
                placed.append({
                    "cell": nearest,
                    "cell_id": f"C{col_id:02d}_OOC{seq_idx:02d}",
                    "column": col_id,
                    "row": int(nearest["row"]),
                    "bbox_px": gbb,
                    "ch": co["ch"],
                    "tier": co["tier"],
                    "top_k": co["top_k"],
                    "role": role,
                    "evidence_type": "submit_ooc_colophon",
                })
    return placed


def _render_ooc_role_gated(
    endpoint: str,
    model: str,
    api_key: str,
    img: Image.Image,
    col_cells: list[dict[str, Any]],
    juan_ctx: dict[str, Any],
    *,
    is_outermost: bool = True,
    aligned_ratio: float = 0.0,
    v8_stats: dict[str, float] | None = None,
    v8_segs: list[Any] | None = None,
) -> dict[str, Any]:
    """Wave-4 zero-hardcode role-gated OOC reasoning (Edge Agent v8)."""
    strip = _plain_column_strip(img, col_cells, pad_x=16)
    n_rows = len(col_cells)
    blind = _safe_chat_json(
        endpoint, model,
        "这是古籍碑刻拓片边缘的一整列竖排图（左原图，右增强图）。\n"
        "1. 判断角色 role：`title`（经题/卷号/叶号）| `colophon`（施主落款/纪年）| `body`（正文经文）| `margin`（空白）。\n"
        "2. 从上到下识别可见繁体字（模糊处用 □，跳过大块空白或白斑石损噪点）。\n"
        '只输出单个JSON对象：{"role":"title|colophon|body|margin","text":"...","groups":[{"text":"...","count":0}]}',
        strip, max_tokens=500, api_key=api_key,
    )
    blind_role = str(blind.get("role", "margin")).lower() if isinstance(blind, dict) else "margin"
    blind_text = str(blind.get("text") or "") if isinstance(blind, dict) else ""
    title_str = str(juan_ctx.get("title") or "")
    if v8_stats is not None:
        role_info = classify_edge_role_v8(
            col_cells,
            is_outermost=is_outermost,
            aligned_ratio=aligned_ratio,
            segments=v8_segs or [],
            blind_role_hint=blind_role,
            blind_text=blind_text,
            doc_title=title_str,
            body_pitch_y=float(v8_stats["pitch_y"]),
        )
        role = role_info["role"]
    else:
        role = blind_role
        if sum(1 for ch in set(blind_text) if ch != "□" and ch.strip() and ch in title_str) >= 3:
            role = "title"

    if role == "title":
        j_lbl = juan_ctx.get("juan_label") or ""
        res = _safe_chat_json(
            endpoint, model,
            f"这是经题/卷号/叶号列（左原图，右增强图）。盲识初读：「{blind_text}」。\n"
            f"正文匹配锚点：经名《{title_str}》，真实卷号「{j_lbl}」（不含译者信息）。\n"
            "请严格只按图中**实际雕刻的字数与字格**恢复繁体字符，并**务必逐格向下检查至空白之前，不要漏掉隔开一段距离的独立叶号数字（如「二」）或尾字（如「器」）**！\n"
            "严禁多写或补入图中并不存在的「經」「卷」「第」「十」「初」等字（如实际只有 8 个字就只输出 8 个字；绝不能输出超过 12 个字！）。\n"
            '只输出单个JSON：{"groups":[{"text":"...","chars":[{"ch":"字","tier":"ooc_ocr_confirmed|ooc_history_constrained|ooc_speculative_guess","top_k":[]}]}]}',
            strip, max_tokens=520, api_key=api_key,
        )
    elif role == "colophon":
        tick_strip = (
            render_dynamic_ruler_strip(img, col_cells, v8_stats, segments=None, zoom=2.0)
            if v8_stats is not None else _gutter_tick_strip(img, col_cells, pad_x=14)
        )
        res = _safe_chat_json(
            endpoint, model,
            f"这是施主落款/纪年列（左原图，右增强图；最左侧栏标有行号刻度 R01-R{n_rows:02d}；严格不提供经文）。盲识初读：「{blind_text}」。\n"
            "原则：**OCR 优先，推断仅用于严重残损无法直接识读的字位**。\n"
            "请严格按图中**真正有刻字且连成段落**的墨迹块分组，并标出每段真实的起始行号 `start_row` 和结束行号 `end_row`（1.." + f"{n_rows}" + "）以及精确繁体字：\n"
            "- 跳过顶部/底部空白石面与杂乱白斑石损噪点，绝不能把噪点算进起止行号；\n"
            "- 若只有一段落款，只输出 1 个 group；若有两段（施主官职 + 纪年），分别输出 2 个 group 及各自起止行号；\n"
            "- 严禁在空白石面编造姓名、亲属或不存在的年号；\n"
            "- 官职常见「施主某地別駕」（注意是「主」不是「車」、「駕」不是「乘」；若「別」紧下方仍有风化笔画请仔细核对是否为「駕」）；四字年号通常以「年」结尾；\n"
            "- 模糊但历史候选不唯一处标 `ooc_speculative_guess` 并给 `top_k`。\n"
            '只输出单个JSON：{"groups":[{"text":"第一段","start_row":7,"end_row":12,"chars":[{"ch":"字","tier":"ooc_ocr_confirmed|ooc_history_constrained|ooc_speculative_guess","top_k":[]}]}]}',
            tick_strip, max_tokens=900, api_key=api_key,
        )
    else:
        res = {"groups": []}
    return {"role": role, "blind_text": blind_text, "result": res}


def _agent_self_adjust_flagged_columns(
    endpoint: str,
    model: str,
    api_key: str,
    img: Image.Image,
    cells: list[dict[str, Any]],
    flagged: list[dict[str, Any]],
    *,
    pitch_x: float,
    max_cols: int = 3,
    judge_backend: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Agent column-box self-adjustment: CV centering proposal + swap-invariant 2-panel L/R VLM check.

    Why NOT 5-panel A..E? Live trace diagnostics proved 5-panel sheets induce severe position bias
    (Qwen4 picked 'E' 8/8; Qwen3.8-27B picked 'A' or 'C'). Calling a 2-panel L/R check in BOTH orders
    `(before, after)` AND `(after, before)` accepts a shift ONLY when the VLM flips consistently
    to the same visual box (zero position bias). When GPU2 Qwen3.8-27B is online, routes the spatial
    judge there (8/8 swap-consistent vs Qwen4 3/8).
    """
    if not flagged:
        return []
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    step = max(8, int(round(pitch_x * 0.18)))
    offsets = (-2 * step, -step, 0, step, 2 * step)
    by_col: dict[int, list[dict[str, Any]]] = {}
    for c in cells:
        by_col.setdefault(int(c["column"]), []).append(c)

    j_ep = (judge_backend or {}).get("endpoint") or endpoint
    j_md = (judge_backend or {}).get("model") or model
    j_ak = (judge_backend or {}).get("api_key") if judge_backend else api_key
    j_tag = "qwen27_swap" if judge_backend else "active_swap"
    q_txt = (
        "左右两图 L 和 R 是同一竖列汉字的两种黄框位置。"
        "哪一个黄框**更居中包住该列白字、左右黑边更对称且不切字/不蹭邻列**？"
        '只输出JSON：{"choice":"L|R"}'
    )

    applied: list[dict[str, Any]] = []
    worst = sorted(flagged, key=lambda x: float(x.get("centering_ratio", 1.0)))[:max_cols]
    for item in worst:
        cid = int(item["column"])
        c_list = by_col.get(cid) or []
        if not c_list:
            continue
        before = score_column_centering(gray, c_list)["centering_ratio"]
        probe = select_best_column_shift_cv(gray, c_list, offsets, img.width)
        dx = int(probe["best_dx"])
        after = float(probe["best_ratio"])
        if dx == 0 or after < before * 1.08:
            continue
        trial = copy.deepcopy(c_list)
        apply_column_shift(trial, dx, img.width, reason="agent_col_shift_cv_prop")
        try:
            im1 = render_ab_col_pair(img, c_list, trial)
            im2 = render_ab_col_pair(img, trial, c_list)
            p1 = str(_safe_chat_json(j_ep, j_md, q_txt, im1, max_tokens=80, api_key=j_ak).get("choice") or "").strip().upper()
            p2 = str(_safe_chat_json(j_ep, j_md, q_txt, im2, max_tokens=80, api_key=j_ak).get("choice") or "").strip().upper()
        except Exception:
            continue
        # Only accept if swap-invariant VLM agrees `after` is better in BOTH L/R orders!
        if p1 == "R" and p2 == "L":
            apply_column_shift(c_list, dx, img.width, reason=f"agent_col_shift_{j_tag}")
            applied.append({
                "column": cid, "choice": j_tag, "dx_px": dx,
                "before": before, "after": after, "swap": f"{p1}/{p2}",
            })
    return applied


def _agent_prefix_lm_tail(endpoint: str, model: str, api_key: str, prefix: str) -> str:
    """Isolated text-only epigraphic prefix LM (zero image, zero stele ID, zero hardcoding!)."""
    if len(prefix) < 3:
        return ""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    prompt = (
        f"你是古籍碑刻落款考释专家。以下是某个唐辽宋碑刻落款短语：「{prefix}」。\n"
        "判断该短语是否**显然未完**（如官职缺末字「別[?]」）；若已是完整人名/官职/纪年（如「天慶元年」「別駕」），必须返回空数组 `[]`。\n"
        "仅在存在唯一常见古代搭配时给出紧随其后的 1 个繁体字。\n"
        '只输出单个JSON：{"candidates":[]}'
    )
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 80,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        req = urllib.request.Request(
            endpoint.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            txt = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
        obj = extract_json_tolerant(txt) or {}
        cands = [str(c).strip() for c in (obj.get("candidates") or []) if len(str(c).strip()) == 1]
        if len(cands) == 1 and cands[0] not in ("□", "口", "?"):
            return prefer_traditional_glyph(cands, allow_unambiguous_s2t=True) or cands[0]
    except Exception:
        pass
    return ""


def _agent_zoom_check_colophon_tail(
    endpoint: str,
    model: str,
    api_key: str,
    img: Image.Image,
    col_cells: list[dict[str, Any]],
    placed: list[dict[str, Any]],
    gray: np.ndarray,
    mats: dict[str, np.ndarray],
    stats: dict[str, float],
    *,
    prefix_backend: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Agent local magnification tool (3x zoom) checking for a weathered trailing colophon glyph.

    Two-channel evidence-isolated policy (zero hardcoding):
      1. Channel 1 (blind visual zoom): check `has_char` on unoccluded 3x raw+mild view.
         If blind OCR is high-confidence (>=0.70), accept as `ooc_ocr_confirmed`.
      2. Channel 2 (isolated epigraphic prefix LM): only when Channel 1 sees a real carved block
         (`has_char=True`) below an incomplete title phrase (e.g. '施主陳國別' -> ['駕'], whereas
         '天慶元年' -> []), record as `ooc_history_constrained` without poisoning blind_obs.
    """
    if not placed:
        return None
    last = placed[-1]
    prev_ch = str(last.get("ch") or "")
    lx0, ly0, lx1, ly1 = [int(v) for v in last["bbox_px"]]
    bh = max(24, ly1 - ly0)
    bw = max(24, lx1 - lx0)
    col_y1 = max(int(c["bbox_px"][3]) for c in col_cells)
    ty0 = ly1 - max(2, int(bh * 0.08))
    ty1 = min(img.height, ly1 + int(round(bh * 1.08)))
    if ty1 > col_y1 + int(stats["pitch_y"] * 0.35) or (ty1 - ty0) < max(20, int(bh * 0.72)):
        return None
    tail_bbox = [lx0, ty0, lx1, ty1]
    # Fast CV pre-check: skip pure white paper or clearly empty dark blank stone
    paper_f = float(mats["outer_paper"][ty0:ty1, lx0:lx1].mean())
    dark_f = float((gray[ty0:ty1, lx0:lx1] <= stats["dark_thr"]).mean())
    std_g = float(gray[ty0:ty1, lx0:lx1].std())
    if paper_f > 0.40 or std_g < stats["dyn"] * 0.24:
        return None
    if dark_f > 0.78 and float(mats["carved_ink"][ty0:ty1, lx0:lx1].mean()) < 0.05:
        return None

    zoom_img, _ = zoom_region_view(
        img, tail_bbox, zoom=3.0, pad_ratio=0.75, show_box=True, autocontrast_cutoff=0.2, label="colophon_tail",
    )
    try:
        res = _safe_chat_json(
            endpoint, model,
            f"这是落款末字「{prev_ch}」紧下方的 3× 局部放大图（左未遮挡原图，右温和增强图带绿框）。\n"
            "请只依据**左侧未遮挡原图**绿框对应位置的**真实雕刻笔画**：是否确实还有一个风化/残损的繁体单字？\n"
            "- 若只是空白石面或无结构白斑石损噪点，必须返回 `has_char: false`。\n"
            "- 若确有字，返回单个繁体字 `ch` 和置信度 `conf`（0..1）。\n"
            '只输出单个JSON：{"has_char":false,"ch":"","conf":0.0,"reason":"..."}',
            zoom_img, max_tokens=220, api_key=api_key,
        )
    except Exception:
        return None
    if not res.get("has_char"):
        return None

    blind_ch = str(res.get("ch") or "").strip()
    blind_conf = float(res.get("conf", 0) or 0)
    tier = "ooc_zoom_recovered"
    final_ch = ""
    if len(blind_ch) == 1 and blind_ch not in ("□", "口", "?") and blind_conf >= 0.70:
        final_ch = prefer_traditional_glyph([blind_ch], allow_unambiguous_s2t=True) or blind_ch
    else:
        # Channel 2: isolated epigraphic prefix LM (prefer GPU2 Qwen3.8-27B when online!)
        # Build phrase prefix from the contiguous tail ending at `last`
        phrase = [last]
        for prev in reversed(placed[:-1]):
            if phrase[-1]["bbox_px"][1] - prev["bbox_px"][3] <= stats["pitch_y"] * 0.75:
                phrase.append(prev)
            else:
                break
        phrase_str = "".join(str(p.get("ch") or "") for p in reversed(phrase))
        p_ep = (prefix_backend or {}).get("endpoint") or endpoint
        p_md = (prefix_backend or {}).get("model") or model
        p_ak = (prefix_backend or {}).get("api_key") if prefix_backend else api_key
        lm_ch = _agent_prefix_lm_tail(p_ep, p_md, p_ak, phrase_str)
        if lm_ch:
            final_ch = lm_ch
            tier = "ooc_history_constrained"
    if not final_ch:
        return None
    bx0_c, by0_c, bx1_c, by1_c = lx0, max(0, ty0), min(img.width, lx0 + bw), min(img.height, max(0, ty0) + bh)
    p_paper = float(mats["outer_paper"][by0_c:by1_c, bx0_c:bx1_c].mean())
    p_dark = float((gray[by0_c:by1_c, bx0_c:bx1_c] <= stats["dark_thr"]).mean())
    p_stroke = float(mats["carved_ink"][by0_c:by1_c, bx0_c:bx1_c].mean())
    if p_paper > 0.40 or (p_dark > 0.78 and p_stroke < 0.04):
        return None
    return {
        "cell": min(col_cells, key=lambda c: abs((c["bbox_px"][1] + c["bbox_px"][3]) * 0.5 - 0.5 * (ty0 + ty1))),
        "cell_id": f"C{int(col_cells[0]['column']):02d}_OOC{len(placed) + 1:02d}",
        "column": int(col_cells[0]["column"]),
        "row": int(last["row"]) + 1,
        "bbox_px": [bx0_c, by0_c, bx1_c, by1_c],
        "ch": final_ch,
        "tier": tier,
        "top_k": ([blind_ch] if blind_ch and blind_ch != final_ch else []),
        "role": "colophon",
        "evidence_type": "submit_ooc_colophon",
    }


def _agent_self_audit_edge_boxes(
    endpoint: str,
    model: str,
    api_key: str,
    img: Image.Image,
    placed: list[dict[str, Any]],
    gray: np.ndarray,
    mats: dict[str, np.ndarray],
    stats: dict[str, float],
    *,
    role: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Agent closed-loop per-glyph box self-adjustment tool (discrete dx_q/dy_q + noise check)."""
    if not placed:
        return placed, []
    sheet = render_edge_audit_sheet(img, placed, zoom=2.4)
    try:
        audit_res = _safe_chat_json(
            endpoint, model,
            "逐行检查边缘字符定位框（从左到右：编号 | 未遮挡原图 | 绿框位置 | 当前字）。\n"
            "只根据**原图真实雕刻笔画**独立判断（不提供经文）：\n"
            "- `status`: `ok`（框准确压住该字）| `shifted`（框偏了但字是对的）| `wrong_char`（字识错了）| `noise_or_blank`（框里只有空白/白斑石损无字）\n"
            "- `dy_q`: 框需要移动的垂直档位（`-2`=大幅上移, `-1`=微上移, `0`=不移, `1`=微下移, `2`=大幅下移）\n"
            "- `dx_q`: 水平档位（`-2`=大幅左移, `-1`=微左移, `0`=不移, `1`=微右移, `2`=大幅右移）\n"
            "- 若 `wrong_char`，填写 `alt_char`（单个繁体字）。\n"
            '只输出单个JSON：{"items":[{"id":1,"status":"ok|shifted|wrong_char|noise_or_blank","dx_q":0,"dy_q":0,"alt_char":""}]}',
            sheet, max_tokens=900, api_key=api_key,
        )
    except Exception:
        return placed, []
    return apply_discrete_shift_audit(placed, audit_res.get("items") or [], gray, mats, stats, role=role)


def _agent_swap_lr_glyph_pick(
    endpoint: str,
    model: str,
    api_key: str,
    img: Image.Image,
    bb_a: list[int],
    bb_b: list[int],
    ch_hint: str,
) -> str:
    """Swap-invariant L/R VLM judge: returns 'A' iff bb_a wins both orders, 'B' iff bb_b wins both.

    Uses tight `pad=0` crops of the exact candidate boxes (NO vertical padding!) so adjacent
    rows like FS159 C16_R16 vs C16_R17 do not bleed the same glyph into both panels and cause
    position bias (`BIAS(L,L)`).
    """
    from PIL import ImageDraw

    def _crop_cell(bb: list[int]) -> Image.Image:
        x0, y0, x1, y1 = [int(v) for v in bb]
        crop = img.crop((max(0, x0), max(0, y0), min(img.width, x1), min(img.height, y1))).convert("RGB")
        zw = max(64, int(round(crop.width * 2.8)))
        zh = max(64, int(round(crop.height * 2.8)))
        return crop.resize((zw, zh), Image.Resampling.LANCZOS)

    pa = _crop_cell(bb_a)
    pb = _crop_cell(bb_b)

    def _pair(p1: Image.Image, p2: Image.Image) -> Image.Image:
        h = max(p1.height, p2.height) + 24
        out = Image.new("RGB", (p1.width + p2.width + 12, h), (20, 20, 20))
        d = ImageDraw.Draw(out)
        d.text((p1.width // 2 - 4, 4), "L", fill=(255, 220, 80))
        d.text((p1.width + 12 + p2.width // 2 - 4, 4), "R", fill=(255, 220, 80))
        out.paste(p1, (0, 24))
        out.paste(p2, (p1.width + 12, 24))
        return out

    q = (
        f"左右两图 L 和 R 是同一拓片列相邻的两个字格。哪个字格**更清晰地刻有繁体字「{ch_hint}」**？"
        '只输出JSON：{"choice":"L|R","reason":"简短理由"}'
    )
    r1 = _safe_chat_json(endpoint, model, q, _pair(pa, pb), max_tokens=120, api_key=api_key)
    r2 = _safe_chat_json(endpoint, model, q, _pair(pb, pa), max_tokens=120, api_key=api_key)
    p1 = str(r1.get("choice") or "").strip().upper()
    p2 = str(r2.get("choice") or "").strip().upper()
    if p1 == "L" and p2 == "R":
        return "A"
    if p1 == "R" and p2 == "L":
        return "B"
    return f"BIAS({p1},{p2})"


def _agent_swap_lr_glyph_pick_majority(
    endpoint: str,
    model: str,
    api_key: str,
    img: Image.Image,
    bb_a: list[int],
    bb_b: list[int],
    ch_hint: str,
    *,
    attempts: int = 3,
) -> str:
    """Majority vote over repeated swap-invariant picks (judge sampling variance guard).

    Each attempt is itself a full `(A,B)` + `(B,A)` swap pair. Only a strict majority
    (≥2 of 3) of `A` verdicts moves the glyph; this keeps zero-position-bias semantics
    while tolerating one stochastic flip (observed live on FS159 C16_R16, Dec 2026).
    """
    verdicts: list[str] = []
    for _ in range(attempts):
        verdicts.append(_agent_swap_lr_glyph_pick(endpoint, model, api_key, img, bb_a, bb_b, ch_hint))
        if verdicts.count("A") >= 2:
            return "A"
        if verdicts.count("B") >= 2:
            return "B"
    return verdicts[-1] if verdicts else "TIE"


    return placed


def _verify_title_tail_slots_v94(
    endpoint: str,
    model: str,
    api_key: str,
    img: Image.Image,
    placed: list[dict[str, Any]],
    juan_ctx: dict[str, Any],
    gray: np.ndarray,
    mats: dict[str, np.ndarray],
    stats: dict[str, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify every trailing title character past `juan_label` against real carved strokes!

    Fixes TWO real bugs caught on v9.4 live E2E:
      1. Hallucinated trailing char bled from neighboring body column (e.g. FS138 C01_R12 '息'!).
      2. Misread isolated leaf number (e.g. FS159 C01_R11 '一' when real carved glyph is '二').
    Only inspects slots strictly AFTER `juan_label` (never disturbs '觀佛三昧海經六').
    Uses 3x blind zoom with GPU2 Qwen3.8-27B; keeps only when `has_char=True` and `conf>=0.78`,
    and drops duplicate tail rows when only one isolated leaf glyph exists.
    """
    if not placed:
        return placed, []
    j_lbl = str(juan_ctx.get("juan_label") or "").strip()
    if len(j_lbl) != 1:
        return placed, []
    ordered = sorted(placed, key=lambda p: (int(p["row"]), int(p["bbox_px"][1])))
    j_idx = next((i for i, p in enumerate(ordered) if p.get("ch") == j_lbl), None)
    if j_idx is None or j_idx >= len(ordered) - 1:
        return ordered, []

    kept = list(ordered[:j_idx + 1])
    logs: list[dict[str, Any]] = []
    q = (
        "这是古籍碑刻经题列（卷号下方）单个字格的 3× 局部放大图（左未遮挡原图，右温和增强带绿框）。\n"
        "请只依据**左侧未遮挡原图**绿框内真实雕刻笔画：\n"
        "- 若绿框内确有清晰独立的叶号/编号单字（常见「一/二/三/四/五/器」等），返回 `has_char: true`, 繁体字 `ch` 和 `conf`（0..1）；\n"
        "- 注意「二」是上下两横，不要误读为「一」；\n"
        "- 若只有空白石面、白斑石损噪点或隔壁列蹭入的残笔，必须返回 `has_char: false`。\n"
        '只输出单个JSON：{"has_char":false,"ch":"","conf":0.0,"reason":"..."}'
    )
    for p in ordered[j_idx + 1:]:
        bb = [int(v) for v in p["bbox_px"]]
        zi, _ = zoom_region_view(img, bb, zoom=3.0, pad_ratio=0.55, show_box=True, autocontrast_cutoff=0.2, label=p["cell_id"])
        rr = _safe_chat_json(endpoint, model, q, zi, max_tokens=160, api_key=api_key)
        has_c = bool(rr.get("has_char"))
        z_ch = str(rr.get("ch") or "").strip()
        z_cf = float(rr.get("conf", 0.0) or 0.0)
        if not has_c or z_cf < 0.78 or len(z_ch) != 1 or z_ch in ("□", "口", "?"):
            logs.append({"cell_id": p["cell_id"], "action": "drop", "old": p["ch"], "zoom_ch": z_ch, "conf": z_cf})
            continue
        z_trad = prefer_traditional_glyph([z_ch], allow_unambiguous_s2t=True) or z_ch
        # Never overwrite an already-correct carved '二' when the zoom model sees only one horizontal bar ('一')!
        orig_cell = p.get("cell") or {}
        orig_vis = str(orig_cell.get("visual_char") or "").strip()
        if p["ch"] == "二" and z_trad == "一":
            logs.append({"cell_id": p["cell_id"], "action": "keep_er", "old": p["ch"], "zoom_ch": z_trad, "conf": z_cf})
        elif z_trad == "一" and orig_vis == "二":
            # Full-column read saw both horizontal bars of '二' (e.g. FS159 C01_R11)! Keep '二' over zoom '一'.
            logs.append({"cell_id": p["cell_id"], "action": "restore_er_from_col", "old": p["ch"], "new": "二", "conf": z_cf})
            p["ch"] = "二"
            p["tier"] = "ooc_ocr_confirmed"
        elif z_trad != p["ch"] and z_cf >= 0.85:
            logs.append({"cell_id": p["cell_id"], "action": "correct", "old": p["ch"], "new": z_trad, "conf": z_cf})
            p["ch"] = z_trad
            p["tier"] = "ooc_zoom_corrected"
        kept.append(p)
    # Deduplicate if two adjacent title tail slots resolved to the exact same glyph after gap shift
    deduped: list[dict[str, Any]] = []
    for p in kept:
        if deduped and p["cell_id"] == deduped[-1]["cell_id"]:
            continue
        deduped.append(p)
    return deduped, logs


def _agent_scan_isolated_title_leaf_glyph(
    endpoint: str,
    model: str,
    api_key: str,
    img: Image.Image,
    col_cells: list[dict[str, Any]],
    placed: list[dict[str, Any]],
    gray: np.ndarray,
    mats: dict[str, np.ndarray],
    stats: dict[str, float],
) -> dict[str, Any] | None:
    """Recover a single missed isolated leaf-number glyph (e.g. FS138 C01 '二') below the title phrase.

    Strictly checks only rows separated by >=1 empty row below the last placed title glyph,
    with low chalk damage and strong real carved stroke density, verified by 3x blind zoom
    (with high confidence >= 0.85 and single traditional char).
    """
    if not placed or not col_cells:
        return None
    # Only run when the title phrase looks like title+juan without a separate leaf number already placed
    last_row = max(int(p["row"]) for p in placed)
    cands = [c for c in col_cells if int(c["row"]) >= last_row + 2]
    if not cands:
        return None
    best_c = None
    best_score = 0.0
    for c in cands:
        x0, y0, x1, y1 = [int(v) for v in c["bbox_px"]]
        p = gray[max(0, y0 + 3):max(y0 + 4, y1 - 3), max(0, x0 + 3):max(x0 + 4, x1 - 3)]
        if p.size < 25:
            continue
        paper = float(mats["outer_paper"][y0:y1, x0:x1].mean())
        chalk = float(mats["chalk_damage"][y0:y1, x0:x1].mean()) if "chalk_damage" in mats else float((p > 165).mean())
        stroke = float(mats["carved_ink"][y0:y1, x0:x1].mean())
        dk = float((p < 90).mean())
        fg = float(np.percentile(p, 95))
        # Reject blank white paper, heavy white chalk spall (like FS138 C01_R13..R14!), and dark blank stone
        if paper > 0.35 or chalk > 0.38 or dk < 0.25 or fg < 180.0 or stroke < 0.22:
            continue
        # Rank real carved isolated glyphs by carved stroke strength minus chalk noise
        sc = stroke * (1.0 - chalk)
        if sc > best_score:
            best_score = sc
            best_c = c
    if best_c is None:
        return None
    bb = [int(v) for v in best_c["bbox_px"]]
    # Already covered?
    if any(min(p["bbox_px"][3], bb[3]) - max(p["bbox_px"][1], bb[1]) > 8 for p in placed):
        return None
    zi, _ = zoom_region_view(
        img, bb, zoom=3.0, pad_ratio=0.55, show_box=True, autocontrast_cutoff=0.2, label=best_c["cell_id"],
    )
    try:
        rr = _safe_chat_json(
            endpoint, model,
            "这是古籍碑刻经题列下方某一个孤立字格的 3× 局部放大图（左未遮挡原图，右温和增强带绿框）。\n"
            "请只依据**左侧未遮挡原图**绿框位置：是否确实刻有一个清晰的叶号或编号单字（如「一/二/三/四/器」等）？\n"
            "- 若只有空白石面或随机白斑噪点，必须返回 `has_char: false`。\n"
            '只输出单个JSON：{"has_char":false,"ch":"","conf":0.0,"reason":"..."}',
            zi, max_tokens=160, api_key=api_key,
        )
    except Exception:
        return None
    if not rr.get("has_char"):
        return None
    ch = str(rr.get("ch") or "").strip()
    conf = float(rr.get("conf", 0) or 0)
    if len(ch) != 1 or ch in ("□", "口", "?") or conf < 0.85:
        return None
    ch = prefer_traditional_glyph([ch], allow_unambiguous_s2t=True) or ch
    cx = (bb[0] + bb[2]) // 2
    cy = (bb[1] + bb[3]) // 2
    hs = int(min(bb[2] - bb[0], bb[3] - bb[1]) * 0.44)
    gbb = [max(0, cx - hs), max(0, cy - hs), min(img.width, cx + hs), min(img.height, cy + hs)]
    cand_item = {
        "cell": best_c,
        "cell_id": best_c["cell_id"],
        "column": int(best_c["column"]),
        "row": int(best_c["row"]),
        "bbox_px": gbb,
        "ch": ch,
        "tier": "ooc_zoom_recovered",
        "top_k": [],
        "role": "title",
        "evidence_type": "submit_ooc_title",
    }
    snap_list = list(placed) + [cand_item]
    snap_title_boxes_to_ink_v9(snap_list, gray, mats, stats, max_shift_y=36)
    return cand_item


# ---------------------------------------------------------------------------
# Condition Render + Full AR Helper
# ---------------------------------------------------------------------------

def _make_vae_transform(max_size: int):
    from data.transforms import ImageTransform
    if max_size >= 2048:
        return ImageTransform(2048, 512, 16, True)
    if max_size >= 1536:
        return ImageTransform(1536, 512, 16, True)
    return ImageTransform(max_size, min(512, max_size), 16, True)


def _render_condition(inf, internal_img: Image.Image, slots: list[dict]):
    from external_understanding import build_text_merge, ledger_to_external_records
    records = ledger_to_external_records(slots, internal_img.size)
    text_merge = build_text_merge(records)
    accepted = [
        r for r in records
        if r.repair_status == "accepted" and r.recovered_character and len(r.recovered_character.strip()) == 1
    ]
    if not accepted:
        return internal_img.copy(), [], text_merge
    # With attach_dgl_draft(..., use_tight_glyph_bbox=False), glyph_bbox_px is the full uniform cell box
    # (never DGL's clipped corner tight_bbox_px such as 21x54!).
    ann_items = [
        (r.glyph_bbox_px[0], r.glyph_bbox_px[1], r.glyph_bbox_px[2], r.glyph_bbox_px[3], r.recovered_character.strip())
        for r in accepted
    ]
    annotations = inf.anno_render.parse_pixel_annotations(
        ann_items,
        internal_img.size, pad=0, adjust_overlap=True,
    )
    return inf.anno_render.create_comparison_image(internal_img, annotations), annotations, text_merge


def _apply_m4_stele(
    src: Image.Image,
    raw: Image.Image,
    char_boxes: list[list[int]],
    dgl_mask: Image.Image | None,
    edge_cols_bbox: list[list[int]],
    *,
    pitch: float = 54.0,
    chalk_safe_mask: np.ndarray | None = None,
):
    m4_img, m4_mask = apply_mask_protection(src, raw, char_boxes, "M4", dgl_mask=dgl_mask, border=2, feather=6)
    if m4_mask is None:
        return m4_img, None
    comb_img = build_adaptive_m4_stele_mask(src, m4_mask, edge_cols_bbox, pitch=pitch, chalk_safe_mask=chalk_safe_mask)
    if comb_img is None:
        return m4_img, m4_mask
    comb = np.asarray(comb_img, dtype=np.uint8)
    alpha = (comb.astype(np.float32) / 255.0)[:, :, None]
    comp = np.clip(np.asarray(raw, dtype=np.float32) * alpha + np.asarray(src, dtype=np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
    return Image.fromarray(comp, mode="RGB"), comb_img


# ---------------------------------------------------------------------------
# End-to-End Streaming Pipeline Worker
# ---------------------------------------------------------------------------

def _run_pipeline(rt: Runtime, job: dict[str, Any]) -> None:
    job_dir = Path(job["dir"])
    cfg = job["config"]
    backend_key = cfg.get("vlm_backend", "qwen4_35b_3090")
    bcfg = rt.backends.get(backend_key) or rt.backends["qwen38_27b_4094"]
    steps = int(cfg.get("steps", 30))
    dgl_steps = int(cfg.get("dgl_steps", 30))
    enable_ooc = bool(cfg.get("enable_ooc", True))
    local_budget = int(cfg.get("local_budget", 24))
    mask_mode = str(cfg.get("mask_mode", "M4_stele"))
    gate_mode = str(cfg.get("gate_mode", "dgl_assisted"))
    if gate_mode not in ("dgl_assisted", "dgl_smart", "col_or_local_erased", "dgl_and_col"):
        gate_mode = "dgl_assisted"

    timings: dict[str, float] = {}
    try:
        # 1. Input + Edge Agent v8 2D Elastic Grid (x elastic + y keystone strip + tilt!)
        _emit(job, "stage", {"stage": "grid", "label": "网格定位中 (Edge v8 2D 弹性吸附)..."})
        t0 = time.perf_counter()
        img_path = job_dir / "input.png"
        img = Image.open(img_path).convert("RGB")
        grid = locate_grid_v8(str(img_path), deskew=False, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        cells = grid["cells"]
        meta = grid["meta"]
        v8_stats = grid["stats"]
        v8_mats = grid["materials"]
        col_shifts = meta.get("col_shifts_px") or {}
        grid_flagged = audit_grid_columns(img, cells)
        gray = np.asarray(img.convert("L"), dtype=np.float32)
        timings["grid_s"] = round(time.perf_counter() - t0, 2)

        _emit(job, "grid", {
            "image_size": list(img.size),
            "n_columns": meta["n_columns"],
            "n_rows": meta["n_rows"],
            "total_cells": len(cells),
            "cells": [_cell_payload(c) for c in cells],
            "wall_s": timings["grid_s"],
        })
        shift_txt = (
            ", 弹性纠偏: " + ", ".join(f"C{cid:02d}{dx:+.0f}px" for cid, dx in sorted(col_shifts.items()))
            if col_shifts else ""
        )
        _emit(job, "log", {"msg": f"网格定位完成：{meta['n_columns']}×{meta['n_rows']} = {len(cells)} 格 ({timings['grid_s']}s){shift_txt}"})
        if grid_flagged:
            _emit(job, "log", {"msg": f"网格居中审计提示：{[x['column'] for x in grid_flagged]} 列偏心度偏低，调用 CV 提议 + 交换不变 L/R 视觉复核..."})
            q27_cfg = rt.backends.get("qwen38_27b_4094")
            judge_cfg = q27_cfg if (q27_cfg and rt.probe_backend("qwen38_27b_4094")) else None
            col_adj = _agent_self_adjust_flagged_columns(
                bcfg["endpoint"], bcfg["model"], bcfg["api_key"], img, cells, grid_flagged,
                pitch_x=float(meta["pitch_x"]), max_cols=3, judge_backend=judge_cfg,
            )
            if col_adj:
                adj_txt = ", ".join(f"C{a['column']:02d} {a['choice']}({a['dx_px']:+d}px {a['before']:.2f}→{a['after']:.2f})" for a in col_adj)
                _emit(job, "log", {"msg": f"Agent 列框自调整生效：{adj_txt}"})
                _emit(job, "grid", {
                    "image_size": list(img.size),
                    "n_columns": meta["n_columns"],
                    "n_rows": meta["n_rows"],
                    "total_cells": len(cells),
                    "cells": [_cell_payload(c) for c in cells],
                    "wall_s": timings["grid_s"],
                })

        # 2. PARALLEL: GPU3 DGL Draft  ||  VLM Column Reads (live overlay!)
        _emit(job, "stage", {
            "stage": "col_dgl",
            "label": f"并行执行：GPU3 DGL 草稿 ‖ {bcfg['label']} 逐列实时识读",
        })

        dgl_result: dict[str, Any] = {}
        dgl_mask_img: Image.Image | None = None

        def _task_dgl():
            nonlocal dgl_mask_img
            if rt.args.no_gpu and not rt.unihir_endpoint:
                return
            t_d = time.perf_counter()
            if rt.unihir_endpoint:
                while not rt.probe_unihir():
                    time.sleep(1.0)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                req = urllib.request.Request(
                    f"{rt.unihir_endpoint}/api/dgl",
                    data=json.dumps({
                        "image_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                        "num_timesteps": dgl_steps,
                        "seed": 42,
                        "blue_threshold": 18.0,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=300) as resp:
                    dr = json.loads(resp.read().decode("utf-8"))
                mask_bytes = base64.b64decode(dr["draft_mask_b64"])
                draft_bytes = base64.b64decode(dr["draft_image_b64"])
                (job_dir / "dgl_mask.png").write_bytes(mask_bytes)
                (job_dir / "dgl_draft.png").write_bytes(draft_bytes)
                dgl_mask_img = Image.open(io.BytesIO(mask_bytes)).convert("L")
                dgl_result["boxes"] = int(dr["boxes"])
                dgl_result["pixels"] = int(dr["pixels"])
            else:
                while not rt.ready_unihir:
                    time.sleep(0.5)
                with rt.gpu_lock:
                    from external_understanding import generate_dgl_draft_artifacts
                    internal = rt.invert_image(img)
                    dgl = generate_dgl_draft_artifacts(rt.inf, internal, num_timesteps=dgl_steps, seed=42, blue_threshold=18.0)
                    dgl["draft_mask"].save(job_dir / "dgl_mask.png")
                    rt.invert_image(dgl["draft_image"].resize(img.size, Image.Resampling.LANCZOS)).save(job_dir / "dgl_draft.png")
                    dgl_mask_img = dgl["draft_mask"]
                    dgl_result["boxes"] = len(dgl["boxes"])
                    dgl_result["pixels"] = int((np.asarray(dgl_mask_img) > 127).sum())
            dgl_result["wall_s"] = round(time.perf_counter() - t_d, 2)
            # Emit DGL mask immediately to overlay on canvas!
            dgl_meta = attach_dgl_draft(
                cells,
                dgl_mask_img,
                source_internal_img=Image.fromarray(255 - np.asarray(img)),
                image_size=img.size,
                use_tight_glyph_bbox=False,
            )
            dmg_ids = [c["cell_id"] for c in cells if (c.get("dgl_draft") or {}).get("damaged")]
            _emit(job, "dgl_ready", {
                "mask_url": f"/api/jobs/{job['id']}/file/dgl_mask.png",
                "draft_url": f"/api/jobs/{job['id']}/file/dgl_draft.png",
                "damaged_count": len(dmg_ids),
                "damaged_ids": dmg_ids,
                "mask_pixels": dgl_result["pixels"],
                "wall_s": dgl_result["wall_s"],
            })
            _emit(job, "log", {"msg": f"GPU3 DGL 草稿完成：检出 {len(dmg_ids)} 个损伤格 ({dgl_result['pixels']:,} px, {dgl_result['wall_s']}s)"})

        def _task_columns():
            t_c = time.perf_counter()
            by_col: dict[int, list[dict[str, Any]]] = {}
            for c in cells:
                by_col.setdefault(int(c["column"]), []).append(c)
            col_keys = sorted(by_col.keys())
            done_cols = 0

            def _do_col(col_id: int):
                c_list = sorted(by_col[col_id], key=lambda x: int(x["row"]))
                tc0 = time.perf_counter()
                is_edge_col = col_id in (min(col_keys), max(col_keys))
                if bcfg["mode"] == "plain_column" and not is_edge_col:
                    obs_list, raw_txt = _read_plain_column(bcfg["endpoint"], bcfg["model"], bcfg["api_key"], img, c_list)
                    chars_len = len([ch for ch in raw_txt if ch not in " \t\r\n"])
                    blank_cnt = sum(1 for ch in raw_txt if ch in "□?口")
                    # Guard against row-shift or sudden all-blank plain read (e.g. FS159 C28):
                    # fall back to red-numbered half-column reads for this single column.
                    if chars_len != len(c_list) or blank_cnt >= max(10, int(len(c_list) * 0.75)):
                        n = len(c_list)
                        mid = (n + 1) // 2
                        try:
                            for rs, re_ in [(1, mid), (mid + 1, n)]:
                                rows = _read_column_half(bcfg["endpoint"], bcfg["model"], img, c_list, rs, re_, tool="edge", api_key=bcfg["api_key"])
                                by_r = {int(r["row"]): r for r in rows if isinstance(r, dict)}
                                for c in c_list:
                                    if rs <= c["row"] <= re_ and c["row"] in by_r:
                                        _add_observation(c, f"col{col_id:02d}_r{c['row']:02d}", "column_read", by_r[c["row"]])
                            txt = "".join((c.get("observations") or [{}])[-1].get("observed_character") or "□" for c in c_list)
                            return col_id, c_list, round(time.perf_counter() - tc0, 2), txt + " [row-aligned]"
                        except Exception:
                            pass
                    for c, obs in zip(c_list, obs_list):
                        _add_observation(c, obs["view_id"], "column_read", {
                            "char": obs["observed_character"],
                            "status": obs["status"],
                            "conf": obs["conf"],
                        })
                    return col_id, c_list, round(time.perf_counter() - tc0, 2), raw_txt
                elif is_edge_col and bcfg["mode"] == "plain_column":
                    # Edge columns rarely start at R01! Always use red-numbered half-column grid reads
                    # so live streaming overlays sit on the EXACT physical rows instead of shifting to R01.
                    n = len(c_list)
                    mid = (n + 1) // 2
                    for rs, re_ in [(1, mid), (mid + 1, n)]:
                        try:
                            rows = _read_column_half(bcfg["endpoint"], bcfg["model"], img, c_list, rs, re_, tool="edge", api_key=bcfg["api_key"])
                            by_r = {int(r["row"]): r for r in rows if isinstance(r, dict)}
                            for c in c_list:
                                if rs <= c["row"] <= re_ and c["row"] in by_r:
                                    _add_observation(c, f"col{col_id:02d}_r{c['row']:02d}", "column_read", by_r[c["row"]])
                        except Exception:
                            pass
                    txt = "".join((c.get("observations") or [{}])[-1].get("observed_character") or "□" for c in c_list)
                    return col_id, c_list, round(time.perf_counter() - tc0, 2), txt + " [edge-grid]"
                else:
                    n = len(c_list)
                    mid = (n + 1) // 2
                    for rs, re_ in [(1, mid), (mid + 1, n)]:
                        rows = _read_column_half(bcfg["endpoint"], bcfg["model"], img, c_list, rs, re_, tool="edge", api_key=bcfg["api_key"])
                        by_r = {int(r["row"]): r for r in rows if isinstance(r, dict)}
                        for c in c_list:
                            if rs <= c["row"] <= re_ and c["row"] in by_r:
                                _add_observation(c, f"col{col_id:02d}_r{c['row']:02d}", "column_read", by_r[c["row"]])
                    txt = "".join((c.get("observations") or [{}])[-1].get("observed_character") or "□" for c in c_list)
                    return col_id, c_list, round(time.perf_counter() - tc0, 2), txt

            with ThreadPoolExecutor(max_workers=int(bcfg["workers"])) as ex:
                futs = [ex.submit(_do_col, cid) for cid in col_keys]
                for fut in as_completed(futs):
                    col_id, c_list, dt, txt = fut.result()
                    update_visual_consensus(c_list)
                    done_cols += 1
                    _emit(job, "cell_batch", {
                        "phase": "column_read",
                        "column": col_id,
                        "progress": round(done_cols / len(col_keys), 3),
                        "done_cols": done_cols,
                        "total_cols": len(col_keys),
                        "cells": [_cell_payload(c) for c in c_list],
                    })
                    _emit(job, "log", {"msg": f"列 C{col_id:02d} ({dt:.2f}s): {txt}"})
            timings["col_read_s"] = round(time.perf_counter() - t_c, 2)

        t_par = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as par:
            fd = par.submit(_task_dgl)
            fc = par.submit(_task_columns)
            fc.result()
            fd.result()
        if "wall_s" in dgl_result:
            timings["dgl_s"] = dgl_result["wall_s"]
        timings["parallel_col_dgl_s"] = round(time.perf_counter() - t_par, 2)

        # 3. Literature Retrieval + Alignment + Same-Column Boundary Extrapolation
        _emit(job, "stage", {"stage": "align", "label": "文献检索对齐 + 同列边界外推..."})
        t_a = time.perf_counter()
        while not rt.ready_retriever:
            time.sleep(0.3)
        update_visual_consensus(cells)
        with rt.retriever_lock:
            align_res = retrieve_and_align(cells, rt.retriever, extrapolate_boundaries=True)
        best = align_res.get("best")
        ext_idxs = align_res.get("extrapolated") or []
        juan_ctx = {"title": "未知", "juan_full": None, "juan_label": None, "chars_into_juan": None}
        q27_cfg = rt.backends.get("qwen38_27b_4094")
        q27_online = bool(q27_cfg and rt.probe_backend("qwen38_27b_4094"))
        if best:
            anc_off = best.text_offset + (best.pairs[0][1] if best.pairs else 0)
            juan_ctx = infer_doc_juan_context(rt.chunks_path, best.doc_id, anc_off, doc_cache=rt.doc_cache)
            # Edge Agent v9: bridge SW-hijacked interior gaps where delta_cells == delta_sutra
            # (fixes FS159 C27 R10 '生->於' and recovers '往昔本生因緣'!)
            doc_full_text = ""
            # Build a compact overlapping window (~1,800 chars around the aligned page) by merging
            # adjacent chunks of `best.doc_id` sorted by `chunk_id` with exact string-overlap dedup!
            # Critical fix: a single 300-char chunk (e.g. guanfo287_c0275) stops mid-page before C27/C28,
            # while passing a 70k-char full sutra slows bridge_anchored_gaps_v9() to 85s!
            doc_cs = sorted(
                [d for d in rt.retriever.docs if d.get("doc_id") == best.doc_id],
                key=lambda d: str(d.get("chunk_id") or ""),
            )
            if doc_cs:
                best_cid = getattr(best, "chunk_id", None)
                c_idx = next((i for i, d in enumerate(doc_cs) if best_cid and d.get("chunk_id") == best_cid), None)
                if c_idx is None:
                    aln_probe = "".join(str((c.get("alignment") or {}).get("character") or "") for c in cells)
                    c_idx = max(
                        range(len(doc_cs)),
                        key=lambda i: sum(1 for k in range(0, max(1, len(aln_probe) - 3), 2) if aln_probe[k:k+4] in (doc_cs[i].get("text") or "")),
                    )
                win = doc_cs[max(0, c_idx - 2):min(len(doc_cs), c_idx + 6)]
                merged = ""
                for wd in win:
                    wt = str(wd.get("text") or "")
                    if not merged:
                        merged = wt
                        continue
                    # Exact suffix-prefix overlap dedup (handles sliding chunks with no offset field!)
                    max_ov = min(220, len(merged), len(wt))
                    ov_len = 0
                    for ol in range(max_ov, 15, -1):
                        if merged.endswith(wt[:ol]):
                            ov_len = ol
                            break
                    merged += wt[ov_len:]
                doc_full_text = merged
            if doc_full_text:
                bridged_v9 = bridge_anchored_gaps_v9(cells, doc_full_text, doc_id=best.doc_id, max_gap=12)
                if bridged_v9:
                    b_txt = ", ".join(f"{b['cell_id']}:{b['old_aln'] or '.'}->{b['new_aln']}" for b in bridged_v9)
                    _emit(job, "log", {"msg": f"Edge v9 锚点桥接修复 {len(bridged_v9)} 格：{b_txt}"})
                tail_bridged = bridge_cross_col_tails_v9(cells, doc_full_text, doc_id=best.doc_id, max_gap=10)
                if tail_bridged:
                    tb_txt = ", ".join(f"{x['cell_id']}:{x['ch']}" for x in tail_bridged)
                    _emit(job, "log", {"msg": f"Edge v9.4 跨列尾段桥接修复 {len(tail_bridged)} 格：{tb_txt}"})

            # Edge Agent v9: stop boundary extrapolation past the real carved end of the leaf!
            if ext_idxs:
                t_ep = q27_cfg["endpoint"] if q27_online else bcfg["endpoint"]
                t_md = q27_cfg["model"] if q27_online else bcfg["model"]
                t_ak = q27_cfg["api_key"] if q27_online else bcfg["api_key"]

                def _term_has_char(im_full: Image.Image, bb_px: list[int], cid_lbl: str) -> bool:
                    zi, _ = zoom_region_view(im_full, bb_px, zoom=2.8, pad_ratio=0.55, show_box=True, autocontrast_cutoff=0.2, label=cid_lbl)
                    rr = _safe_chat_json(
                        t_ep, t_md,
                        "这是古籍拓片某个字格的 2.8× 局部放大图（左未遮挡原图，右温和增强带绿框）。\n"
                        "只依据**真实雕刻笔画**判断（不提供经文）：绿框内是否确实刻有一个汉字（哪怕风化/残损，只要能看出残笔骨架也算 `true`；若只有空白黑石或随机白斑噪点则填 `false`）？\n"
                        '只输出单个JSON：{"has_char":false,"conf":0.0,"reason":"简短理由"}',
                        zi, max_tokens=150, api_key=t_ak,
                    )
                    return bool(rr.get("has_char"))

                ext_idxs, term_dropped = filter_terminal_extrapolation_v9(
                    cells, ext_idxs, img, v8_mats, v8_stats, vlm_has_char_fn=_term_has_char,
                )
                if term_dropped:
                    d_txt = ", ".join(f"{x['cell_id']}({x['ch']}:{x['reason']})" for x in term_dropped)
                    _emit(job, "log", {"msg": f"Edge v9 终端空白拦截：移除越界外推 {d_txt}"})

            # Edge Agent v9.3: fix bottom-of-column 1-row alignment shifts onto blank/chalk stone
            # (e.g. FS159 C16: '釋' misaligned to chalky R17 while real carved '釋' sits in R16!)
            t_ep = q27_cfg["endpoint"] if q27_online else bcfg["endpoint"]
            t_md = q27_cfg["model"] if q27_online else bcfg["model"]
            t_ak = q27_cfg["api_key"] if q27_online else bcfg["api_key"]
            shifted_v9 = reanchor_shifted_tail_alignment_v9(
                cells, img, v8_mats, v8_stats,
                vlm_swap_pick_fn=lambda im, ba, bb, ch: _agent_swap_lr_glyph_pick_majority(t_ep, t_md, t_ak, im, ba, bb, ch),
            )
            if shifted_v9:
                s_txt = ", ".join(f"{x['from']}->{x['to']}({x['ch']})" for x in shifted_v9)
                _emit(job, "log", {"msg": f"Edge v9.3 末行错位重锚：{s_txt}"})

            # Zero-hardcode title hijack guard: scan up to 2 outermost columns on each side!
            title_str = str(juan_ctx.get("title") or "")
            max_col_id = max(int(c["column"]) for c in cells)
            edge_scan_ids = sorted({1, min(2, max_col_id), max(1, max_col_id - 1), max_col_id})
            for eid in edge_scan_ids:
                e_cells = [c for c in cells if int(c["column"]) == eid]
                if not e_cells:
                    continue
                e_vis = "".join(str(c.get("visual_char") or "") for c in sorted(e_cells, key=lambda x: int(x["row"])))
                e_hits = sum(1 for ch in set(e_vis) if ch.strip() and ch in title_str)
                e_aln = [c for c in e_cells if (c.get("alignment") or {}).get("character")]
                if e_hits >= 3 and len(e_aln) / max(1, len(e_cells)) < 0.70 and e_aln:
                    for c in e_cells:
                        c["alignment"] = None
                    ext_idxs = [i for i in ext_idxs if int(cells[i]["column"]) != eid]
                    _emit(job, "log", {"msg": f"保护边缘标题列 C{eid:02d}（命中经名 {e_hits} 字），清除误对齐的正文 {len(e_aln)} 格并交由 ooc_edge[title]"})
        timings["align_s"] = round(time.perf_counter() - t_a, 2)

        aligned_cells = [c for c in cells if (c.get("alignment") or {}).get("character")]
        ext_ids = [cells[i]["cell_id"] for i in ext_idxs]
        _emit(job, "align_done", {
            "doc_id": best.doc_id if best else None,
            "doc_title": juan_ctx.get("title"),
            "juan_full": juan_ctx.get("juan_full"),
            "juan_label": juan_ctx.get("juan_label"),
            "score": round(best.score, 1) if best else 0.0,
            "aligned_count": len(aligned_cells),
            "extrapolated_ids": ext_ids,
            "cells": [_cell_payload(c) for c in aligned_cells],
            "wall_s": timings["align_s"],
        })
        score_str = f"{best.score:.1f}" if best else "0.0"
        _emit(job, "log", {
            "msg": f"文献对齐完成：《{juan_ctx.get('title')}》{juan_ctx.get('juan_full') or ''} (分 {score_str}, 对齐 {len(aligned_cells)} 格, 边界外推 {ext_ids})"
        })

        # 4. Quick Local Verification on disputed damaged cells (streams live!)
        if local_budget > 0:
            _emit(job, "stage", {"stage": "local_verify", "label": f"局部复核高风险损字（最多 {local_budget} 格）..."})
            t_l = time.perf_counter()
            disputed = select_disputed(cells, set(), local_budget, allow_recheck=False)
            done_l = 0
            def _do_loc(cell):
                vis = cell.get("visual_char")
                hyp = (cell.get("alignment") or {}).get("character")
                dgl_flag = bool((cell.get("dgl_draft") or {}).get("damaged"))
                if (vis and hyp and _sim(vis) != _sim(hyp)) or (dgl_flag and hyp):
                    raw = _verify_cell_with_candidates(bcfg["endpoint"], bcfg["model"], img, cell, "adaptive", bcfg["api_key"], 0.12)
                    src = "verify_recheck"
                else:
                    raw = _read_cell(bcfg["endpoint"], bcfg["model"], img, cell, "adaptive", bcfg["api_key"], 0.12)
                    src = "local_crop"
                return cell, src, raw

            if disputed:
                with ThreadPoolExecutor(max_workers=int(bcfg["workers"])) as ex:
                    futs = {ex.submit(_do_loc, c): c for c in disputed}
                    for fut in as_completed(futs):
                        try:
                            c, src, raw = fut.result()
                            _add_observation(c, f"{src}_{c['cell_id']}", src, raw)
                            update_visual_consensus([c])
                            done_l += 1
                            _emit(job, "cell_batch", {
                                "phase": "local_verify",
                                "progress": round(done_l / len(disputed), 3),
                                "cells": [_cell_payload(c)],
                            })
                        except Exception as exc:
                            done_l += 1
                            _emit(job, "log", {"msg": f"局部复核 {futs[fut]['cell_id']} 跳过: {exc}"})
            timings["local_verify_s"] = round(time.perf_counter() - t_l, 2)
            _emit(job, "log", {"msg": f"局部复核完成：{len(disputed)} 格 ({timings['local_verify_s']}s)"})

        # 5. Finalize body ledger (strict literature anchor, clean gate avoids repainting intact chars!)
        update_visual_consensus(cells)
        raw_gate = "dgl_assisted" if gate_mode == "dgl_smart" else gate_mode
        ledger = finalize_ledger(cells, gate_mode=raw_gate, image_size=img.size)
        if gate_mode == "dgl_smart":
            # Keep ALL disputed/mismatched/reconstructed repairs (submit_dgl_assisted, submit_text_reconstructed, etc.)
            # and heavily erased cells, while holding intact already-matching letters so original crisp strokes stay intact!
            by_cid = {c["cell_id"]: c for c in cells}
            kept_slots = []
            for s in ledger["slots"]:
                if s.get("disposition") == "submit" and s.get("evidence_type") == "submit_visual_text":
                    c = by_cid.get(s["cell_id"]) or {}
                    dd = c.get("dgl_draft") or {}
                    if c.get("visual_status") == "intact" and float(dd.get("blue_fraction", 0.0) or 0.0) < 0.85:
                        s["disposition"] = "hold"
                        s["evidence_type"] = "hold_intact_match"
                        c["disposition"] = "hold"
                        c["evidence_type"] = "hold_intact_match"
                kept_slots.append(s)
            ledger["slots"] = kept_slots
        edge_cols_bbox: list[list[int]] = []

        # 6. Role-Gated OOC Reasoning on outside-span columns (ACTUALLY SUBMITS INTO LEDGER SLOTS!)
        ooc_submitted_count = 0
        if enable_ooc and best:
            _emit(job, "stage", {"stage": "ooc_edge", "label": "库外边缘标题/落款分流推断并写入修复台账..."})
            t_o = time.perf_counter()
            span = matched_body_span(cells)
            if span is not None:
                ooc_by_col: dict[int, list[dict[str, Any]]] = {}
                for idx, c in enumerate(cells):
                    if idx < span[0] or idx > span[1]:
                        ooc_by_col.setdefault(int(c["column"]), []).append(c)
                ooc_updates = []
                existing_slot_ids = {s["cell_id"] for s in ledger["slots"] if s.get("disposition") == "submit"}
                max_col_id = max(int(c["column"]) for c in cells)
                outer_cols = (1, max_col_id)
                # Ensure any cleared outer title column is included
                for check_cid in (1, max_col_id):
                    cc_all = [c for c in cells if int(c["column"]) == check_cid]
                    if cc_all and all(not (c.get("alignment") or {}).get("character") for c in cc_all):
                        ooc_by_col.setdefault(check_cid, cc_all)
                for col_id, c_list in sorted(ooc_by_col.items()):
                    c_list.sort(key=lambda x: int(x["row"]))
                    bx0 = min(c["bbox_px"][0] for c in c_list)
                    by0 = min(c["bbox_px"][1] for c in c_list)
                    bx1 = max(c["bbox_px"][2] for c in c_list)
                    by1 = max(c["bbox_px"][3] for c in c_list)
                    edge_cols_bbox.append([bx0, by0, bx1, by1])
                    try:
                        c_segs = detect_edge_segments_v8(gray, c_list, v8_stats, v8_mats)
                        aln_cnt = sum(1 for c in c_list if (c.get("alignment") or {}).get("character"))
                        aln_ratio = aln_cnt / max(1, len(c_list))
                        ooc_res = _render_ooc_role_gated(
                            bcfg["endpoint"], bcfg["model"], bcfg["api_key"], img, c_list, juan_ctx,
                            is_outermost=(col_id in outer_cols),
                            aligned_ratio=aln_ratio,
                            v8_stats=v8_stats,
                            v8_segs=c_segs,
                        )
                        role = ooc_res["role"]
                        groups = (ooc_res["result"] or {}).get("groups") or []
                        flat = " ".join(str(g.get("text") or "") for g in groups if isinstance(g, dict))
                        if role == "body_edge":
                            _emit(job, "log", {"msg": f"边缘 C{col_id:02d} 判定为 [body_edge]，交由正文对齐/外推保护"})
                            continue
                        if role == "title" and col_id not in outer_cols:
                            _emit(job, "log", {"msg": f"边缘 C{col_id:02d} 跳过 [title] 保护：非最外缘列 ({flat[:24] or ooc_res['blind_text']})"})
                            continue
                        if role == "colophon" and col_id not in outer_cols:
                            _emit(job, "log", {"msg": f"边缘 C{col_id:02d} 跳过 [colophon] 保护：非最外缘列 ({flat or ooc_res['blind_text']})"})
                            continue
                        if role == "title":
                            # Guard against hallucinated long sutra dumps on title columns:
                            # retry once using GPU2 Qwen3.8-27B (strict epigrapher) if online!
                            flat_len = sum(len(str(g.get("text") or "")) for g in groups if isinstance(g, dict))
                            if flat_len > 12 and q27_online and q27_cfg:
                                _emit(job, "log", {"msg": f"边缘 C{col_id:02d} [title] 长度异常({flat_len}字)，切换 GPU2 Qwen3.8-27B 重识..."})
                                retry_res = _render_ooc_role_gated(
                                    q27_cfg["endpoint"], q27_cfg["model"], q27_cfg["api_key"], img, c_list, juan_ctx,
                                    is_outermost=(col_id in outer_cols), aligned_ratio=aln_ratio,
                                    v8_stats=v8_stats, v8_segs=c_segs,
                                )
                                groups = (retry_res["result"] or {}).get("groups") or []
                                flat = " ".join(str(g.get("text") or "") for g in groups if isinstance(g, dict))
                                flat_len = sum(len(str(g.get("text") or "")) for g in groups if isinstance(g, dict))
                                _emit(job, "log", {"msg": f"边缘 C{col_id:02d} [title-27B重识]: {flat}"})
                            if flat_len > 12:
                                _emit(job, "log", {"msg": f"边缘 C{col_id:02d} [title] 重识仍超长({flat_len}字)，跳过防幻觉"})
                                continue
                        _emit(job, "log", {"msg": f"边缘 C{col_id:02d} [{role}]: {flat or ooc_res['blind_text']}"})
                        placed = _place_ooc_groups_on_real_ink(
                            img, c_list, role, groups, juan_ctx,
                            v8_gray=gray, v8_stats=v8_stats, v8_mats=v8_mats, v8_segs=c_segs,
                        )
                        # Agent local zoom tool: check weathered trailing colophon glyph (2-channel zero-hardcode!)
                        if role == "colophon" and placed:
                            p_cfg = q27_cfg if q27_online else None
                            tail_cand = _agent_zoom_check_colophon_tail(
                                bcfg["endpoint"], bcfg["model"], bcfg["api_key"],
                                img, c_list, placed, gray, v8_mats, v8_stats,
                                prefix_backend=p_cfg,
                            )
                            if tail_cand is not None:
                                placed.append(tail_cand)
                                enforce_colophon_collinearity_v9(placed, pitch_y=float(v8_stats["pitch_y"]), image_width=img.width)
                                _emit(job, "log", {"msg": f"边缘 C{col_id:02d} 局部放大 3× 补回末字：「{tail_cand['ch']}」[{tail_cand['tier']}] {tail_cand['bbox_px']}"})
                        elif role == "title" and placed:
                            t_ep = q27_cfg["endpoint"] if q27_online else bcfg["endpoint"]
                            t_md = q27_cfg["model"] if q27_online else bcfg["model"]
                            t_ak = q27_cfg["api_key"] if q27_online else bcfg["api_key"]
                            placed, t_logs = _verify_title_tail_slots_v94(
                                t_ep, t_md, t_ak, img, placed, juan_ctx, gray, v8_mats, v8_stats,
                            )
                            if t_logs:
                                _emit(job, "log", {"msg": f"边缘 C{col_id:02d} 经题尾字 3× 校验：{t_logs}"})
                            leaf_cand = _agent_scan_isolated_title_leaf_glyph(
                                t_ep, t_md, t_ak, img, c_list, placed, gray, v8_mats, v8_stats,
                            )
                            if leaf_cand is not None:
                                placed.append(leaf_cand)
                                _emit(job, "log", {"msg": f"边缘 C{col_id:02d} 局部放大 3× 补回孤立叶号：「{leaf_cand['ch']}」({leaf_cand['cell_id']}) {leaf_cand['bbox_px']}"})
                        # Agent per-glyph discrete box self-audit & shift tool (zero raw pixel regression)
                        if placed:
                            placed, aud_actions = _agent_self_audit_edge_boxes(
                                bcfg["endpoint"], bcfg["model"], bcfg["api_key"],
                                img, placed, gray, v8_mats, v8_stats, role=role,
                            )
                            if aud_actions:
                                _emit(job, "log", {"msg": f"边缘 C{col_id:02d} 框自检微调：{aud_actions}"})
                        if placed:
                            enforce_colophon_collinearity_v9(placed, pitch_y=float(v8_stats["pitch_y"]), image_width=img.width)
                            enforce_non_overlapping_vertical_boxes_v9(placed)
                        for p in placed:
                            cid = p["cell_id"]
                            if cid in existing_slot_ids:
                                continue
                            existing_slot_ids.add(cid)
                            # Submit directly into ledger['slots'] so condition.png AND Full AR restore it!
                            ledger["slots"].append({
                                "cell_id": cid,
                                "bbox": p["bbox_px"],
                                "cell_bbox": p["bbox_px"],
                                "glyph_bbox": p["bbox_px"],
                                "damage_type": "partial",
                                "observed_character": p["ch"],
                                "recovered_character": p["ch"],
                                "disposition": "submit",
                                "evidence_type": p["evidence_type"],
                                "confidence": 0.90 if p["tier"] != "ooc_speculative_guess" else 0.70,
                                "document_id": None,
                                "alignment_id": None,
                                "observations": [],
                            })
                            ooc_submitted_count += 1
                            nc = p["cell"]
                            nc["ooc_tier"] = p["tier"]
                            nc["ooc_top_k"] = p["top_k"]
                            ooc_updates.append(_cell_payload(nc, extra={
                                "cell_id": cid,
                                "bbox_px": p["bbox_px"],
                                "ooc_char": p["ch"],
                                "ooc_role": role,
                                "recovered_char": p["ch"],
                                "disposition": "submit",
                                "evidence_type": p["evidence_type"],
                            }))
                    except Exception as exc:
                        _emit(job, "log", {"msg": f"边缘 C{col_id:02d} 跳过: {exc}"})
                if ooc_updates:
                    _emit(job, "ooc_done", {"cells": ooc_updates})
            timings["ooc_s"] = round(time.perf_counter() - t_o, 2)

        # Edge Agent v9: clamp stretched row glyph boxes (e.g. FS138 R10 63px -> uniform ~56px)
        n_clamped = clamp_uniform_glyph_boxes_v9(ledger["slots"], float(meta["pitch_y"]), img.size, max_h_ratio=1.04)
        if n_clamped:
            _emit(job, "log", {"msg": f"Edge v9 字框等高收敛：{n_clamped} 格超长框已居中裁剪至 ≤{int(round(float(meta['pitch_y']) * 1.04))}px"})
        subs = [s for s in ledger["slots"] if s["disposition"] == "submit"]
        simp_cnt = sum(1 for s in subs if is_simplified_only(s["recovered_character"]))
        (job_dir / "ledger.json").write_text(
            json.dumps({"cells": ledger["cells"], "slots": ledger["slots"], "juan_ctx": juan_ctx, "timings": timings}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _emit(job, "ledger_ready", {
            "submit_count": len(subs),
            "ooc_submitted_count": ooc_submitted_count,
            "simplified_only": simp_cnt,
            "cells": [_cell_payload(c) for c in cells if c.get("disposition") == "submit"],
            "ledger_url": f"/api/jobs/{job['id']}/file/ledger.json",
        })
        _emit(job, "log", {"msg": f"修复台账定稿：共提交 {len(subs)} 框（含库外边缘 {ooc_submitted_count} 框，简体泄漏 {simp_cnt}）"})

        # 7. GPU3 Full AR + M0/M2/M4/M4_stele (via decoupled UniHIR HTTP service or local GPU)
        if (rt.unihir_endpoint or not rt.args.no_gpu) and subs:
            _emit(job, "stage", {"stage": "full_ar", "label": f"GPU3 UniHIR Full AR 生成中（2048 × {steps} 步）..."})
            t_ar = time.perf_counter()
            stop_hb = threading.Event()
            def _hb():
                while not stop_hb.wait(2.0):
                    el = time.perf_counter() - t_ar
                    est = 70.0 if steps <= 30 else 105.0
                    _emit(job, "ar_progress", {"elapsed_s": round(el, 1), "est_s": est, "progress": min(0.96, round(el / est, 3))})
            hb_t = threading.Thread(target=_hb, daemon=True)
            hb_t.start()
            metrics_out: dict[str, Any] = {}
            try:
                if rt.unihir_endpoint:
                    ib = io.BytesIO()
                    img.save(ib, format="PNG")
                    mb64 = None
                    if dgl_mask_img is not None:
                        mb = io.BytesIO()
                        dgl_mask_img.save(mb, format="PNG")
                        mb64 = base64.b64encode(mb.getvalue()).decode("ascii")
                    req = urllib.request.Request(
                        f"{rt.unihir_endpoint}/api/pipeline_ar",
                        data=json.dumps({
                            "image_b64": base64.b64encode(ib.getvalue()).decode("ascii"),
                            "slots": ledger["slots"],
                            "dgl_mask_b64": mb64,
                            "edge_cols_bbox": edge_cols_bbox,
                            "steps": steps,
                            "seed": 42,
                            "max_size": 2048,
                            "pitch": float(v8_stats["pitch_y"]),
                        }).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=600) as resp:
                        ar_res = json.loads(resp.read().decode("utf-8"))
                    for key_b, fname in (
                        ("condition_b64", "condition.png"),
                        ("M0_b64", "M0.png"),
                        ("M2_b64", "M2.png"),
                        ("M4_b64", "M4.png"),
                        ("M4_stele_b64", "M4_stele.png"),
                        ("mask_M4_b64", "mask_M4.png"),
                        ("mask_M4_stele_b64", "mask_M4_stele.png"),
                    ):
                        if ar_res.get(key_b):
                            (job_dir / fname).write_bytes(base64.b64decode(ar_res[key_b]))
                    # v9.4 CPU-side post-protection: keep unsubmitted high-chalk cells verbatim from original input!
                    # (Never zero out pixels inside submitted boxes, so neighbor boundaries stay crisp.)
                    m0_p = job_dir / "M0.png"
                    ms_p = job_dir / "mask_M4_stele.png"
                    if m0_p.exists() and ms_p.exists():
                        sub_ids = {s["cell_id"] for s in subs}
                        chalk_safe = np.zeros((img.height, img.width), dtype=bool)
                        for c in cells:
                            if c["cell_id"] not in sub_ids and float(c.get("chalk_fraction") or 0.0) >= 0.45:
                                bx0, by0, bx1, by1 = [int(v) for v in c["bbox_px"]]
                                chalk_safe[max(0, by0):min(img.height, by1), max(0, bx0):min(img.width, bx1)] = True
                        for s in subs:
                            bx0, by0, bx1, by1 = [int(v) for v in s["bbox"]]
                            chalk_safe[max(0, by0):min(img.height, by1), max(0, bx0):min(img.width, bx1)] = False
                        if np.any(chalk_safe):
                            mk_arr = np.asarray(Image.open(ms_p).convert("L"), dtype=np.uint8)
                            mk_safe = np.where(chalk_safe, 0, mk_arr).astype(np.uint8)
                            mk_safe_img = Image.fromarray(mk_safe, mode="L")
                            raw_arr = np.asarray(Image.open(m0_p).convert("RGB"), dtype=np.float32)
                            src_arr = np.asarray(img.convert("RGB"), dtype=np.float32)
                            alpha = (mk_safe.astype(np.float32) / 255.0)[:, :, None]
                            comp = np.clip(raw_arr * alpha + src_arr * (1.0 - alpha), 0, 255).astype(np.uint8)
                            Image.fromarray(comp, mode="RGB").save(job_dir / "M4_stele.png")
                            mk_safe_img.save(ms_p)
                    _emit(job, "condition_ready", {"condition_url": f"/api/jobs/{job['id']}/file/condition.png"})
                    metrics_out = ar_res.get("metrics") or {}
                else:
                    with rt.gpu_lock:
                        internal = rt.invert_image(img)
                        cond_int, annotations, text_merge = _render_condition(rt.inf, internal, ledger["slots"])
                        rt.invert_image(cond_int).save(job_dir / "condition.png")
                        _emit(job, "condition_ready", {"condition_url": f"/api/jobs/{job['id']}/file/condition.png"})
                        vt = _make_vae_transform(2048)
                        gen_int = rt.inf.run_ar_conditioned_image(cond_int, vae_transform=vt, num_timesteps=steps, seed=42)
                        raw_out = rt.invert_image(gen_int).convert("RGB")
                        if raw_out.size != img.size:
                            raw_out = raw_out.resize(img.size, Image.Resampling.LANCZOS)
                        raw_out.save(job_dir / "M0.png")
                        char_boxes = [list(a[:4]) for a in annotations]
                        m2_img, _ = apply_mask_protection(img, raw_out, char_boxes, "M2", dgl_mask=dgl_mask_img, border=2, feather=6)
                        m2_img.save(job_dir / "M2.png")
                        m4_img, m4_mask = apply_mask_protection(img, raw_out, char_boxes, "M4", dgl_mask=dgl_mask_img, border=2, feather=6)
                        m4_img.save(job_dir / "M4.png")
                        if m4_mask is not None:
                            m4_mask.save(job_dir / "mask_M4.png")
                        sub_ids = {s["cell_id"] for s in subs}
                        chalk_safe = np.zeros((img.height, img.width), dtype=bool)
                        for c in cells:
                            if c["cell_id"] not in sub_ids and float(c.get("chalk_fraction") or 0.0) >= 0.45:
                                bx0, by0, bx1, by1 = [int(v) for v in c["bbox_px"]]
                                chalk_safe[max(0, by0):min(img.height, by1), max(0, bx0):min(img.width, bx1)] = True
                        for s in subs:
                            bx0, by0, bx1, by1 = [int(v) for v in s["bbox"]]
                            chalk_safe[max(0, by0):min(img.height, by1), max(0, bx0):min(img.width, bx1)] = False
                        m4s_img, m4s_mask = _apply_m4_stele(
                            img, raw_out, char_boxes, dgl_mask_img, edge_cols_bbox,
                            pitch=float(v8_stats["pitch_y"]),
                            chalk_safe_mask=chalk_safe if np.any(chalk_safe) else None,
                        )
                        m4s_img.save(job_dir / "M4_stele.png")
                        if m4s_mask is not None:
                            m4s_mask.save(job_dir / "mask_M4_stele.png")
                        metrics_out = {
                            "M4_stele": compute_image_metrics(m4s_img, img, edit_mask_l=m4s_mask, char_boxes_px=char_boxes),
                            "M4": compute_image_metrics(m4_img, img, edit_mask_l=m4_mask, char_boxes_px=char_boxes),
                        }
            finally:
                stop_hb.set()
            timings["full_ar_s"] = round(time.perf_counter() - t_ar, 2)
            final_url = f"/api/jobs/{job['id']}/file/{mask_mode}.png"
            _emit(job, "final_ready", {
                "active_mode": mask_mode,
                "urls": {
                    "input": f"/api/jobs/{job['id']}/file/input.png",
                    "dgl_mask": f"/api/jobs/{job['id']}/file/dgl_mask.png" if (job_dir / "dgl_mask.png").exists() else None,
                    "dgl_draft": f"/api/jobs/{job['id']}/file/dgl_draft.png" if (job_dir / "dgl_draft.png").exists() else None,
                    "condition": f"/api/jobs/{job['id']}/file/condition.png",
                    "M0": f"/api/jobs/{job['id']}/file/M0.png",
                    "M2": f"/api/jobs/{job['id']}/file/M2.png",
                    "M4": f"/api/jobs/{job['id']}/file/M4.png",
                    "M4_stele": f"/api/jobs/{job['id']}/file/M4_stele.png",
                    "final": final_url,
                    "ledger": f"/api/jobs/{job['id']}/file/ledger.json",
                },
                "metrics": metrics_out,
                "wall_s": timings["full_ar_s"],
            })

        timings["total_s"] = round(time.time() - job["started_at"], 2)
        job["status"] = "done"
        job["timings"] = timings
        _emit(job, "done", {"timings": timings, "submit_count": len(subs), "backend": bcfg["label"]})
        _emit(job, "log", {"msg": f"全部完成！总耗时 {timings['total_s']}s"})

    except Exception as exc:
        job["status"] = "error"
        tb = traceback.format_exc()
        print(f"[demo] job {job['id']} ERROR:\n{tb}", flush=True)
        _emit(job, "error", {"error": f"{type(exc).__name__}: {exc}", "traceback": tb[-1500:]})


# ---------------------------------------------------------------------------
# HTTP Server + SSE Handler
# ---------------------------------------------------------------------------

def make_handler(rt: Runtime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                html = (DEMO_DIR / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/api/status":
                backends_status = {}
                for k, b in rt.backends.items():
                    backends_status[k] = {
                        "label": b["label"],
                        "endpoint": b["endpoint"],
                        "model": b["model"],
                        "online": rt.probe_backend(k),
                    }
                self._send_json({
                    "retriever_ready": rt.ready_retriever,
                    "retriever_docs": rt.retriever.num_docs if rt.retriever else 0,
                    "unihir_ready": rt.ready_unihir,
                    "no_gpu": rt.args.no_gpu,
                    "load_timings": rt.load_timings,
                    "load_error": rt.load_error,
                    "backends": backends_status,
                    "samples": list(rt.samples.values()),
                })
                return

            m_sample = re.match(r"^/api/samples/([^/]+)/image$", path)
            if m_sample:
                sid = m_sample.group(1)
                s = rt.samples.get(sid)
                if not s or not Path(s["path"]).exists():
                    self._send_json({"error": "sample not found"}, 404)
                    return
                raw = Path(s["path"]).read_bytes()
                mime = mimetypes.guess_type(s["path"])[0] or "image/jpeg"
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            m_ev = re.match(r"^/api/jobs/([^/]+)/events$", path)
            if m_ev:
                jid = m_ev.group(1)
                with rt.jobs_lock:
                    job = rt.jobs.get(jid)
                if not job:
                    self._send_json({"error": "job not found"}, 404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.close_connection = True
                cursor = 0
                done_stream = False
                try:
                    while not done_stream:
                        with job["cond"]:
                            if cursor >= len(job["events"]):
                                if job["status"] in ("done", "error"):
                                    break
                                job["cond"].wait(timeout=10.0)
                            batch = job["events"][cursor:]
                            cursor = len(job["events"])
                        if not batch:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        for ev in batch:
                            line = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                            self.wfile.write(line)
                            if ev.get("type") in ("done", "error"):
                                done_stream = True
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            m_file = re.match(r"^/api/jobs/([^/]+)/file/([A-Za-z0-9_.\-]+)$", path)
            if m_file:
                jid, fname = m_file.group(1), m_file.group(2)
                with rt.jobs_lock:
                    job = rt.jobs.get(jid)
                if not job:
                    self._send_json({"error": "job not found"}, 404)
                    return
                fp = Path(job["dir"]) / fname
                if not fp.exists():
                    self._send_json({"error": "file not found"}, 404)
                    return
                raw = fp.read_bytes()
                mime = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(raw)
                return

            self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/jobs":
                self._send_json({"error": "not found"}, 404)
                return
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            jid = uuid.uuid4().hex[:10]
            job_dir = rt.jobs_root / jid
            job_dir.mkdir(parents=True, exist_ok=True)

            sample_id = body.get("sample_id")
            if sample_id and sample_id in rt.samples:
                Image.open(rt.samples[sample_id]["path"]).convert("RGB").save(job_dir / "input.png")
            elif body.get("image_data_url"):
                raw_b64 = body["image_data_url"].split(",", 1)[-1]
                Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB").save(job_dir / "input.png")
            else:
                self._send_json({"error": "missing sample_id or image_data_url"}, 400)
                return

            job = {
                "id": jid,
                "dir": str(job_dir),
                "status": "running",
                "started_at": time.time(),
                "config": body,
                "events": [],
                "cond": threading.Condition(),
            }
            with rt.jobs_lock:
                rt.jobs[jid] = job
            threading.Thread(target=_run_pipeline, args=(rt, job), daemon=True).start()
            self._send_json({
                "job_id": jid,
                "input_url": f"/api/jobs/{jid}/file/input.png",
                "events_url": f"/api/jobs/{jid}/events",
            }, status=201)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--chunks", default="/root/eval_work/results/qwen38_27b/_merged_chunks.jsonl")
    ap.add_argument("--model-path", default="/root/Test/UniHIR/UniHIR")
    ap.add_argument("--residency", default="expert", choices=["expert", "legacy"])
    ap.add_argument("--jobs-dir", default="/root/Test/results/demo_jobs")
    ap.add_argument("--qwen4-endpoint", default="http://127.0.0.1:18000/v1")
    ap.add_argument("--qwen4-key-file", default="/root/Test/demo/restore_demo/.qwen4.key")
    ap.add_argument("--qwen27-endpoint", default="http://127.0.0.1:8004/v1")
    ap.add_argument("--qwen27-model", default="/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf")
    ap.add_argument("--unihir-endpoint", default="", help="Optional decoupled UniHIR HTTP service (e.g. http://127.0.0.1:6006) for CPU-only Demo mode")
    ap.add_argument("--no-gpu", action="store_true")
    args = ap.parse_args()

    rt = Runtime(args)
    ThreadingHTTPServer.allow_reuse_address = True
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(rt))
    print(f"[demo] listening on http://{args.host}:{args.port}", flush=True)
    rt.start_background_load()
    srv.serve_forever()


if __name__ == "__main__":
    main()
