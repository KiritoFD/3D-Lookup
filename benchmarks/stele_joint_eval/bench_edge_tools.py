"""Edge lookup-tool ablation (agentic inner loop, production functions).

T1 colophon tail zoom check: FS159 C29 placed=[施主陳國別] -> expect 駕 recovered;
   negative control FS138 C29 placed=[...天慶元年] -> expect None.
T2 isolated title leaf scan: FS138 C01 placed=[觀佛三昧海經六] -> expect 二 recovered;
   negative control FS159 C01 already-complete -> expect None.
Each tool OFF = skip the call (baseline placed count); ON = production function call.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "/root/Test")
from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8  # noqa: E402

sys.path.insert(0, "/root/Test/UniHIR")
from demo.restore_demo.server import (  # noqa: E402
    _agent_scan_isolated_title_leaf_glyph,
    _agent_zoom_check_colophon_tail,
)

Q4_EP = "http://127.0.0.1:18000/v1"
Q4_MD = "qwen4-35b-a3b"
Q27_EP = "http://127.0.0.1:8004/v1"
Q27_MD = "/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf"


def placed_from_ledger(ledger_path, prefix, n_chars=None):
    d = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
    slots = sorted([s for s in d["slots"] if s["cell_id"].startswith(prefix) and s.get("disposition") == "submit"],
                   key=lambda s: s["bbox"][1])
    if n_chars:
        slots = slots[:n_chars]
    cells_by_id = {c["cell_id"]: c for c in d["cells"]}
    placed = []
    for s in slots:
        # nearest ledger cell by center for the "cell" field
        cx, cy = 0.5 * (s["bbox"][0] + s["bbox"][2]), 0.5 * (s["bbox"][1] + s["bbox"][3])
        nearest = min(d["cells"], key=lambda c: abs(0.5 * (c["bbox_px"][1] + c["bbox_px"][3]) - cy))
        placed.append({
            "cell": nearest,
            "cell_id": s["cell_id"],
            "column": int(s["cell_id"][1:3]),
            "row": int(nearest["row"]),
            "bbox_px": s["bbox"],
            "ch": s["recovered_character"],
            "tier": "ooc_ocr_confirmed",
            "top_k": [],
            "role": "colophon" if "OOC" in s["cell_id"] and s["cell_id"].startswith("C29") else "title",
            "evidence_type": s["evidence_type"],
        })
    col_cells = [c for c in d["cells"] if int(c["column"]) == int(prefix[1:3])]
    col_cells.sort(key=lambda c: int(c["row"]))
    return placed, col_cells


def main():
    q4_key = Path("/root/Test/demo/restore_demo/.qwen4.key").read_text().strip()
    q27_cfg = {"endpoint": Q27_EP, "model": Q27_MD, "api_key": ""}

    # --- T1: FS159 colophon tail (expect 駕) ---
    img159 = Image.open("/root/Test/UniHIR/examples/FS_12_159_2.jpg").convert("RGB")
    g159 = locate_grid_v8("/root/Test/UniHIR/examples/FS_12_159_2.jpg", elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
    gray159 = np.asarray(img159.convert("L"), dtype=np.float32)
    placed5, col_cells159 = placed_from_ledger("/root/Test/results/demo_jobs/fed92f3822/ledger.json", "C29_OOC", n_chars=5)
    print("FS159 C29 placed5:", [p["ch"] for p in placed5], flush=True)
    t0 = time.perf_counter()
    cand = _agent_zoom_check_colophon_tail(
        Q4_EP, Q4_MD, q4_key, img159, col_cells159, placed5, gray159,
        g159["materials"], g159["stats"], prefix_backend=q27_cfg,
    )
    print(f"T1 FS159 tail ON -> {cand} wall={time.perf_counter()-t0:.1f}s", flush=True)
    print("T1 FS159 tail OFF -> None (baseline stays 5 chars 施主陳國別)", flush=True)

    # --- T1 negative: FS138 colophon complete (expect None) ---
    img138 = Image.open("/root/Test/UniHIR/examples/FS_12_138_2.jpg").convert("RGB")
    g138 = locate_grid_v8("/root/Test/UniHIR/examples/FS_12_138_2.jpg", elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
    gray138 = np.asarray(img138.convert("L"), dtype=np.float32)
    placed138, col_cells138 = placed_from_ledger("/root/Test/results/demo_jobs/d9b8786cb2/ledger.json", "C29_OOC")
    print("FS138 C29 placed:", [p["ch"] for p in placed138], flush=True)
    t0 = time.perf_counter()
    cand2 = _agent_zoom_check_colophon_tail(
        Q4_EP, Q4_MD, q4_key, img138, col_cells138, placed138, gray138,
        g138["materials"], g138["stats"], prefix_backend=q27_cfg,
    )
    print(f"T1-negative FS138 tail ON -> {cand2} wall={time.perf_counter()-t0:.1f}s", flush=True)

    # --- T2: FS138 title leaf scan (expect 二) ---
    placed_t, col_t = placed_from_ledger("/root/Test/results/demo_jobs/d9b8786cb2/ledger.json", "C01_R", n_chars=7)
    # placed_from_ledger with C01_R prefix: slots include only submitted (7 chars without 二 in v9.2-style);
    # d9b ledger slots DO include 二 slot (C01_R12) -> take first 7 by y (觀佛三昧海經六)
    print("FS138 C01 placed7:", [p["ch"] for p in placed_t], flush=True)
    t0 = time.perf_counter()
    leaf = _agent_scan_isolated_title_leaf_glyph(
        Q27_EP, Q27_MD, "", img138, col_t, placed_t, gray138, g138["materials"], g138["stats"],
    )
    print(f"T2 FS138 leaf ON -> {leaf} wall={time.perf_counter()-t0:.1f}s", flush=True)
    print("T2 FS138 leaf OFF -> None (title stays 觀佛三昧海經六, missing 二)", flush=True)

    # --- T2 negative: FS159 title already complete (expect None) ---
    placed159t, col159t = placed_from_ledger("/root/Test/results/demo_jobs/fed92f3822/ledger.json", "C01_R")
    print("FS159 C01 placed:", [p["ch"] for p in placed159t], flush=True)
    t0 = time.perf_counter()
    leaf2 = _agent_scan_isolated_title_leaf_glyph(
        Q27_EP, Q27_MD, "", img159, col159t, placed159t, gray159, g159["materials"], g159["stats"],
    )
    print(f"T2-negative FS159 leaf ON -> {leaf2} wall={time.perf_counter()-t0:.1f}s", flush=True)
    print("DONE edge lookup ablation", flush=True)


if __name__ == "__main__":
    main()
