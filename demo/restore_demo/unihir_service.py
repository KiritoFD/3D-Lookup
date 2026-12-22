"""Standalone resident UniHIR HTTP backend service (GPU3 only, port 6006).

Decouples heavy UniHIR model residency (~165s load, ~16-22 GiB VRAM on GPU3) from the
CPU-only Demo/Agent server (port 5000). Agent tools, prompts, frontend HTML, and VLM
routing can be iterated and restarted freely WITHOUT ever reloading UniHIR!

Endpoints:
  GET  /health            -> readiness, uptime, residency, load_s
  POST /api/dgl           -> DGL Draft damage map & mask (PNG base64)
  POST /api/pipeline_ar   -> Render condition + Full AR + M0 / M2 / M4 / M4_stele + metrics
  POST /api/caption       -> BAGEL understanding-expert text generation (caption_only; reuses this resident model)
  POST /api/analysis      -> Native UniHIR DGL+HSR analysis only (analysis_only, stop_before_ar; reuses this resident model)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SERVICE_DIR.parents[1] if (SERVICE_DIR.parents[1] / "benchmarks").exists() else SERVICE_DIR.parents[1].parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "UniHIR") not in sys.path:
    sys.path.append(str(REPO_ROOT / "UniHIR"))

from benchmarks.stele_joint_eval.edge_agent_v8 import build_adaptive_m4_stele_mask  # noqa: E402
from benchmarks.stele_joint_eval.full_mask_protect import apply_mask_protection, compute_image_metrics  # noqa: E402


def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _b64_to_img(b64: str, mode: str = "RGB") -> Image.Image:
    raw = b64.split(",", 1)[-1]
    return Image.open(io.BytesIO(base64.b64decode(raw))).convert(mode)


def _make_vae_transform(max_size: int):
    from data.transforms import ImageTransform
    if max_size >= 2048:
        return ImageTransform(2048, 512, 16, True)
    if max_size >= 1536:
        return ImageTransform(1536, 512, 16, True)
    return ImageTransform(max_size, min(512, max_size), 16, True)


class UniHIRState:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.started_at = time.time()
        self.gpu_lock = threading.Lock()
        self.ready = False
        self.load_s: float | None = None
        self.load_error: str | None = None
        self.inf = None
        self.invert_image = None
        self.jobs_completed = 0

    def load_sync(self) -> None:
        try:
            t0 = time.perf_counter()
            os.environ["UNIHIR_SDPA_BACKENDS"] = "flash,cudnn,math"
            os.environ["UNIHIR_SDPA_QUERY_CHUNK"] = "0"
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            print(f"[unihir_svc] loading UniHIR (residency={self.args.residency}) from {self.args.model_path}...", flush=True)
            from utils import UniHIRInferencer, invert_image, load_model
            model, tok, vae, vt, vtg, vitt, ntid = load_model(self.args.model_path, residency=self.args.residency)
            inf = UniHIRInferencer(model, vae, tok, vt, vtg, vitt, ntid)
            with self.gpu_lock:
                self.inf = inf
                self.invert_image = invert_image
                self.ready = True
            self.load_s = round(time.perf_counter() - t0, 1)
            print(f"[unihir_svc] ready in {self.load_s}s", flush=True)
        except Exception as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"
            print(f"[unihir_svc] LOAD FAILED: {traceback.format_exc()}", flush=True)


def make_handler(st: UniHIRState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/health", "/api/health", "/"):
                self._send_json({
                    "ready": st.ready,
                    "residency": st.args.residency,
                    "load_s": st.load_s,
                    "load_error": st.load_error,
                    "uptime_s": round(time.time() - st.started_at, 1),
                    "jobs_completed": st.jobs_completed,
                })
                return
            self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if not st.ready:
                self._send_json({"error": "UniHIR model still loading", "load_error": st.load_error}, 503)
                return
            try:
                length = int(self.headers.get("Content-Length", "0") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

                if self.path == "/api/dgl":
                    img = _b64_to_img(body["image_b64"], "RGB")
                    steps = int(body.get("num_timesteps", 30))
                    seed = int(body.get("seed", 42))
                    blue_th = float(body.get("blue_threshold", 18.0))
                    t0 = time.perf_counter()
                    with st.gpu_lock:
                        from external_understanding import generate_dgl_draft_artifacts
                        internal = st.invert_image(img)
                        dgl = generate_dgl_draft_artifacts(
                            st.inf, internal, num_timesteps=steps, seed=seed, blue_threshold=blue_th,
                        )
                        mask_img = dgl["draft_mask"]
                        draft_img = st.invert_image(dgl["draft_image"].resize(img.size, Image.Resampling.LANCZOS))
                        n_boxes = len(dgl["boxes"])
                        n_px = int((np.asarray(mask_img) > 127).sum())
                        st.jobs_completed += 1
                    wall_s = round(time.perf_counter() - t0, 2)
                    print(f"[unihir_svc] /api/dgl {img.size} s={steps} boxes={n_boxes} px={n_px:,} ({wall_s}s)", flush=True)
                    self._send_json({
                        "draft_mask_b64": _img_to_b64(mask_img),
                        "draft_image_b64": _img_to_b64(draft_img),
                        "boxes": n_boxes,
                        "pixels": n_px,
                        "wall_s": wall_s,
                    })
                    return

                if self.path == "/api/pipeline_ar":
                    img = _b64_to_img(body["image_b64"], "RGB")
                    slots = body.get("slots") or []
                    dgl_mask_img = _b64_to_img(body["dgl_mask_b64"], "L") if body.get("dgl_mask_b64") else None
                    edge_cols_bbox = body.get("edge_cols_bbox") or []
                    steps = int(body.get("steps", 50))
                    seed = int(body.get("seed", 42))
                    max_size = int(body.get("max_size", 2048))
                    pitch = float(body.get("pitch", 54.0))
                    t0 = time.perf_counter()

                    with st.gpu_lock:
                        from external_understanding import build_text_merge, ledger_to_external_records
                        internal = st.invert_image(img)
                        records = ledger_to_external_records(slots, internal.size)
                        accepted = [
                            r for r in records
                            if r.repair_status == "accepted" and r.recovered_character and len(r.recovered_character.strip()) == 1
                        ]
                        if accepted:
                            ann_items = [
                                (r.glyph_bbox_px[0], r.glyph_bbox_px[1], r.glyph_bbox_px[2], r.glyph_bbox_px[3], r.recovered_character.strip())
                                for r in accepted
                            ]
                            annotations = st.inf.anno_render.parse_pixel_annotations(
                                ann_items, internal.size, pad=0, adjust_overlap=not any(s.get("box_source") for s in slots),
                            )
                            cond_int = st.inf.anno_render.create_comparison_image(internal, annotations)
                        else:
                            annotations = []
                            cond_int = internal.copy()
                        cond_ext = st.invert_image(cond_int)
                        vt = _make_vae_transform(max_size)
                        gen_int = st.inf.run_ar_conditioned_image(cond_int, vae_transform=vt, num_timesteps=steps, seed=seed)
                        raw_out = st.invert_image(gen_int).convert("RGB")
                        if raw_out.size != img.size:
                            raw_out = raw_out.resize(img.size, Image.Resampling.LANCZOS)
                        st.jobs_completed += 1

                    char_boxes = [list(a[:4]) for a in annotations]
                    m2_img, _ = apply_mask_protection(img, raw_out, char_boxes, "M2", dgl_mask=dgl_mask_img, border=2, feather=6)
                    m4_img, m4_mask = apply_mask_protection(img, raw_out, char_boxes, "M4", dgl_mask=dgl_mask_img, border=2, feather=6)
                    m4s_mask = build_adaptive_m4_stele_mask(img, m4_mask, edge_cols_bbox, pitch=pitch) if m4_mask is not None else None
                    if m4s_mask is not None:
                        alpha = (np.asarray(m4s_mask, dtype=np.float32) / 255.0)[:, :, None]
                        comp = np.clip(np.asarray(raw_out, dtype=np.float32) * alpha + np.asarray(img, dtype=np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
                        m4s_img = Image.fromarray(comp, mode="RGB")
                    else:
                        m4s_img = m4_img

                    wall_s = round(time.perf_counter() - t0, 2)
                    print(f"[unihir_svc] /api/pipeline_ar {img.size} boxes={len(char_boxes)} s={steps} ({wall_s}s)", flush=True)
                    self._send_json({
                        "condition_b64": _img_to_b64(cond_ext),
                        "M0_b64": _img_to_b64(raw_out),
                        "M2_b64": _img_to_b64(m2_img),
                        "M4_b64": _img_to_b64(m4_img),
                        "M4_stele_b64": _img_to_b64(m4s_img),
                        "mask_M4_b64": _img_to_b64(m4_mask) if m4_mask is not None else None,
                        "mask_M4_stele_b64": _img_to_b64(m4s_mask) if m4s_mask is not None else None,
                        "metrics": {
                            "M4_stele": compute_image_metrics(m4s_img, img, edit_mask_l=m4s_mask, char_boxes_px=char_boxes),
                            "M4": compute_image_metrics(m4_img, img, edit_mask_l=m4_mask, char_boxes_px=char_boxes),
                        },
                        "wall_s": wall_s,
                    })
                    return

                if self.path == "/api/caption":
                    img = _b64_to_img(body["image_b64"], "RGB")
                    prompt = str(body.get("prompt") or "")
                    max_length = int(body.get("max_length", 512))
                    do_sample = bool(body.get("do_sample", False))
                    temperature = float(body.get("temperature", 0.0))
                    t0 = time.perf_counter()
                    with st.gpu_lock:
                        internal = st.invert_image(img)
                        text = st.inf.caption_only(
                            internal, prompt,
                            max_length=max_length, do_sample=do_sample, temperature=temperature,
                        )
                        st.jobs_completed += 1
                    wall_s = round(time.perf_counter() - t0, 2)
                    print(f"[unihir_svc] /api/caption {img.size} maxlen={max_length} ({wall_s}s, chars={len(text)})", flush=True)
                    self._send_json({"text": text, "wall_s": wall_s})
                    return

                if self.path == "/api/analysis":
                    img = _b64_to_img(body["image_b64"], "RGB")
                    steps = int(body.get("num_timesteps", 50))
                    reflections = int(body.get("reflection_count", 6))
                    t0 = time.perf_counter()
                    with st.gpu_lock:
                        internal = st.invert_image(img)
                        out = st.inf.analysis_only(
                            internal, reflection_count=reflections, num_timesteps=steps,
                        )
                        st.jobs_completed += 1
                    wall_s = round(time.perf_counter() - t0, 2)
                    print(f"[unihir_svc] /api/analysis {img.size} steps={steps} refl={reflections} ({wall_s}s)", flush=True)
                    self._send_json({
                        "text_step1": out.get("text_step1") or "",
                        "text_step2": out.get("text_step2") or "",
                        "text_merge": out.get("text_merge") or "",
                        "wall_s": wall_s,
                    })
                    return

                self._send_json({"error": "not found"}, 404)
            except Exception as exc:
                tb = traceback.format_exc()
                print(f"[unihir_svc] ERROR {self.path}:\n{tb}", flush=True)
                self._send_json({"error": f"{type(exc).__name__}: {exc}", "traceback": tb[-1200:]}, 500)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6006)
    ap.add_argument("--model-path", default="/root/Test/UniHIR/UniHIR")
    ap.add_argument("--residency", default="expert", choices=["expert", "legacy"])
    args = ap.parse_args()

    st = UniHIRState(args)
    ThreadingHTTPServer.allow_reuse_address = True
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(st))
    print(f"[unihir_svc] listening on http://{args.host}:{args.port}", flush=True)
    threading.Thread(target=st.load_sync, daemon=True).start()
    srv.serve_forever()


if __name__ == "__main__":
    main()
