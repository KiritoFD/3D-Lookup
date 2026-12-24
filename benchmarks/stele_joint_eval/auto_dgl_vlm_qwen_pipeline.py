"""End-to-end model-first stele restoration pipeline:
  Stage 1: AutoHDR det_model + AutoHDR DINO damage_detect fusion (single-char boxes)
  Stage 2: Live UniHIR DGL (/api/dgl) damage gating (DINO OR DGL blue fraction)
  Stage 3: Live Qwen3.8-27B column OCR + JointRetriever corpus alignment -> ledger.json
  Stage 4: Qwen-Image-2.1-Turbo LoRA (run4) restoration + 4-stage visual summary

Run on 4094 (where AutoHDR detections, DGL :6006, VLM :8004, corpus, and Qwen21 live).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.agent_v5_core import retrieve_and_align, update_visual_consensus
from benchmarks.stele_joint_eval.chinese_variants import prefer_traditional_glyph
from benchmarks.stele_joint_eval.edge_agent_v9 import (
    bridge_anchored_gaps_v9,
    bridge_cross_col_tails_v9,
    extract_json_tolerant,
)
from benchmarks.stele_joint_eval.edge_ooc_reasoner import infer_doc_juan_context
from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import _add_observation


def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _b64_to_img(b64: str, mode: str = "RGB") -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64.split(",", 1)[-1]))).convert(mode)


def _enhance_col(gray: np.ndarray) -> np.ndarray:
    """Mild percentile contrast stretch for the right half of the column strip."""
    lo, hi = np.percentile(gray, [3, 97])
    if hi <= lo + 1:
        return gray
    return np.clip((gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def _column_strip(img: Image.Image, col_cells: list[dict], pad_x: int = 12) -> Image.Image:
    arr = np.asarray(img.convert("L"))
    h, w = arr.shape
    x0 = max(0, min(c["bbox_px"][0] for c in col_cells) - pad_x)
    x1 = min(w, max(c["bbox_px"][2] for c in col_cells) + pad_x)
    y0 = max(0, min(c["bbox_px"][1] for c in col_cells) - 10)
    y1 = min(h, max(c["bbox_px"][3] for c in col_cells) + 10)
    raw = arr[y0:y1, x0:x1]
    enh = _enhance_col(raw)
    sw = raw.shape[1]
    canvas = Image.new("RGB", (sw * 2 + 12, raw.shape[0]), (24, 24, 24))
    canvas.paste(Image.fromarray(raw, mode="L").convert("RGB"), (0, 0))
    canvas.paste(Image.fromarray(enh, mode="L").convert("RGB"), (sw + 12, 0))
    dr = ImageDraw.Draw(canvas)
    for c in col_cells:
        bx0, by0, bx1, by1 = c["bbox_px"]
        ry0, ry1 = by0 - y0, by1 - y0
        dr.line([(0, ry0), (canvas.width, ry0)], fill=(120, 200, 120), width=1)
        dr.text((2, max(0, ry0 + 2)), str(c["row"]), fill=(255, 220, 80))
    return canvas


def _vlm_chat_json(endpoint: str, model: str, prompt: str, image: Image.Image, max_tokens: int = 1200) -> dict:
    b64 = _img_to_b64(image)
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    decoder = json.JSONDecoder()
    last_err = None
    for attempt in range(2):
        try:
            p = {**payload, "max_tokens": int(max_tokens * (2 if attempt > 0 else 1))}
            req = urllib.request.Request(
                endpoint.rstrip("/") + "/chat/completions",
                data=json.dumps(p).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=150) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            s = (msg.get("content") or msg.get("reasoning_content") or "").strip()
            idx = s.find("{")
            if idx < 0:
                raise ValueError(f"no JSON in VLM reply: {s[:200]!r}")
            try:
                obj, _ = decoder.raw_decode(s, idx)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                rep = extract_json_tolerant(s)
                if isinstance(rep, dict):
                    return rep
                raise
        except Exception as exc:
            last_err = exc
    raise last_err


def fuse_autohdr_and_dino(auto_path: Path, dino_path: Path, dino_thr: float, img_size: tuple[int, int]):
    W, H = img_size
    auto = json.loads(auto_path.read_text(encoding="utf-8"))
    dino_all = json.loads(dino_path.read_text(encoding="utf-8"))
    dino = [x for x in dino_all if float(x["score"]) >= dino_thr]

    ab = np.asarray([x["bbox"] for x in auto], dtype=float)
    db = np.asarray([x["bbox"] for x in dino], dtype=float) if dino else np.zeros((0, 4))
    px = float(np.median(ab[:, 2] - ab[:, 0]))
    py = float(np.median(ab[:, 3] - ab[:, 1]))

    matched_a, matched_d = {}, {}
    if len(ab) and len(db):
        ac = (ab[:, :2] + ab[:, 2:]) / 2.0
        dc = (db[:, :2] + db[:, 2:]) / 2.0
        dist = np.linalg.norm((ac[:, None] - dc[None, :]) / np.array([px, py]), axis=-1)
        ii, jj = linear_sum_assignment(np.where(dist < 0.45, dist, 1e4))
        for i, j in zip(ii, jj):
            if dist[i, j] < 0.45:
                matched_a[int(i)] = int(j)
                matched_d[int(j)] = int(i)

    def _clip(b):
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        return [max(0, min(W - 1, x0)), max(0, min(H - 1, y0)), max(1, min(W, x1)), max(1, min(H, y1))]

    items = []
    for i, x in enumerate(auto):
        if i in matched_a:
            j = matched_a[i]
            d = dino[j]
            use_dino = float(d["score"]) >= 0.45
            box = _clip(d["bbox"] if use_dino else x["bbox"])
            items.append({
                "bbox_px": box,
                "auto_score": round(float(x["score"]), 4),
                "dino_score": round(float(d["score"]), 4),
                "box_source": "auto+dino",
            })
        else:
            items.append({
                "bbox_px": _clip(x["bbox"]),
                "auto_score": round(float(x["score"]), 4),
                "dino_score": 0.0,
                "box_source": "auto",
            })
    for j, d in enumerate(dino):
        if j not in matched_d:
            items.append({
                "bbox_px": _clip(d["bbox"]),
                "auto_score": 0.0,
                "dino_score": round(float(d["score"]), 4),
                "box_source": "dino",
            })

    # Cluster into right-to-left columns by x-center gap > 0.40 * px
    cxs = np.array([(it["bbox_px"][0] + it["bbox_px"][2]) * 0.5 for it in items])
    order_x = np.argsort(cxs)
    groups: list[list[int]] = []
    cur = [int(order_x[0])]
    for idx in order_x[1:]:
        if cxs[idx] - cxs[cur[-1]] > max(20.0, 0.40 * px):
            groups.append(cur)
            cur = [int(idx)]
        else:
            cur.append(int(idx))
    groups.append(cur)
    groups = groups[::-1]  # right-to-left reading order

    cells = []
    for col_id, idxs in enumerate(groups, 1):
        idxs.sort(key=lambda k: (items[k]["bbox_px"][1] + items[k]["bbox_px"][3]) * 0.5)
        for row_id, k in enumerate(idxs, 1):
            it = items[k]
            cells.append({
                "cell_id": f"C{col_id:02d}_R{row_id:02d}",
                "column": col_id,
                "row": row_id,
                "bbox_px": it["bbox_px"],
                "auto_score": it["auto_score"],
                "dino_score": it["dino_score"],
                "box_source": it["box_source"],
                "geometry_version": 10,
                "occupancy": "expected_glyph",
                "observations": [],
                "text_hypotheses": [],
                "alignment": None,
                "disposition": "hold",
            })
    stats = {
        "n_auto": len(auto),
        "n_dino": len(dino),
        "dino_thr": dino_thr,
        "n_overlap": len(matched_a),
        "n_auto_only": len(auto) - len(matched_a),
        "n_dino_only": len(dino) - len(matched_d),
        "n_total_cells": len(cells),
        "n_cols": len(groups),
        "pitch": [round(px, 2), round(py, 2)],
    }
    return cells, stats


def call_dgl(unihir_endpoint: str, img: Image.Image, steps: int = 30, seed: int = 42) -> tuple[Image.Image, Image.Image, dict]:
    req = urllib.request.Request(
        unihir_endpoint.rstrip("/") + "/api/dgl",
        data=json.dumps({
            "image_b64": _img_to_b64(img),
            "num_timesteps": steps,
            "seed": seed,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    mask = _b64_to_img(data["draft_mask_b64"], "L")
    draft = _b64_to_img(data["draft_image_b64"], "RGB")
    return mask, draft, {"boxes": data.get("boxes"), "pixels": data.get("pixels"), "wall_s": data.get("wall_s")}


def read_column_with_vlm(endpoint: str, model: str, img: Image.Image, col_cells: list[dict]) -> list[dict]:
    expected = [c["row"] for c in col_cells]
    strip = _column_strip(img, col_cells)
    prompt = (
        f"左图与右侧增强图是同一竖列古代石碑拓片，共 {len(expected)} 格（从上到下编号 {','.join(map(str, expected))}，见绿色横线与黄字行号）。"
        "请逐行只读可见繁体单字，保留异体字；空白或完全看不出字的格填 null。不要根据上下文猜字。"
        '只输出 JSON：{"rows":[{"row":行号,"char":"单字或null","conf":0到1}]}'
    )
    res = _vlm_chat_json(endpoint, model, prompt, strip, max_tokens=56 * len(expected) + 128)
    rows = res.get("rows")
    if not isinstance(rows, list):
        raise ValueError("missing rows list in VLM reply")
    by_row = {}
    for r in rows:
        if isinstance(r, dict) and isinstance(r.get("row"), int):
            by_row[r["row"]] = r
    out = []
    for c in col_cells:
        r = by_row.get(c["row"], {})
        ch = r.get("char")
        if not isinstance(ch, str) or len(ch.strip()) != 1:
            ch = None
        else:
            ch = ch.strip()
        try:
            conf = max(0.0, min(1.0, float(r.get("conf", 0.5))))
        except Exception:
            conf = 0.5
        out.append({"row": c["row"], "char": ch, "conf": conf})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="/root/Test/UniHIR/examples/FS_12_159_2.jpg")
    ap.add_argument("--auto-json", type=Path, default=Path("/root/bagel_exp/qwen21_lora/boxing97_v3/model_first/auto.json"))
    ap.add_argument("--dino-json", type=Path, default=Path("/root/bagel_exp/qwen21_lora/boxing97_v3/model_first/dino.json"))
    ap.add_argument("--dino-thr", type=float, default=0.30)
    ap.add_argument("--dgl-min-blue", type=float, default=0.25)
    ap.add_argument("--dgl-mask-cache", type=Path, help="Optional cached DGL mask instead of live /api/dgl")
    ap.add_argument("--unihir-endpoint", default="http://127.0.0.1:6006")
    ap.add_argument("--vlm-endpoint", default="http://127.0.0.1:8004/v1")
    ap.add_argument("--vlm-model", default="/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf")
    ap.add_argument("--vlm-workers", type=int, default=2)
    ap.add_argument("--chunks", default="/root/eval_work/results/qwen38_27b/_merged_chunks.jsonl")
    ap.add_argument("--lora-path", default="/root/bagel_exp/qwen21_lora/run4_simkai_v3_512_r16/lora_step_00600.safetensors")
    ap.add_argument("--unihir-compare", default="/root/Test/results/demo_jobs/97bec79166/M4_stele.png")
    ap.add_argument("--out-dir", type=Path, default=Path("/root/bagel_exp/qwen21_lora/auto_dgl_vlm_qwen_fs159"))
    ap.add_argument("--skip-qwen", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = Image.open(args.image).convert("RGB")
    W, H = raw.size
    timings = {}

    # ================= Stage 1: AutoHDR det + DINO fusion =================
    t1 = time.perf_counter()
    cells, box_stats = fuse_autohdr_and_dino(args.auto_json, args.dino_json, args.dino_thr, (W, H))
    timings["stage1_fuse_s"] = round(time.perf_counter() - t1, 2)
    print(f"[Stage 1] AutoHDR+DINO fused: {box_stats}", flush=True)

    ov1 = raw.copy()
    d1 = ImageDraw.Draw(ov1)
    color_map = {"auto": (60, 230, 120), "auto+dino": (60, 210, 255), "dino": (255, 160, 40)}
    for c in cells:
        d1.rectangle(c["bbox_px"], outline=color_map[c["box_source"]], width=2)
    ov1.save(out_dir / "stage1_model_boxes.jpg", quality=92)

    # ================= Stage 2: DGL live mask + gating =================
    t2 = time.perf_counter()
    if args.dgl_mask_cache and args.dgl_mask_cache.exists():
        dgl_mask = Image.open(args.dgl_mask_cache).convert("L").resize((W, H), Image.Resampling.NEAREST)
        dgl_info = {"source": str(args.dgl_mask_cache)}
    else:
        print(f"[Stage 2] Calling live DGL {args.unihir_endpoint}/api/dgl ...", flush=True)
        dgl_mask, dgl_draft, dgl_info = call_dgl(args.unihir_endpoint, raw, steps=30, seed=42)
        dgl_mask = dgl_mask.resize((W, H), Image.Resampling.NEAREST)
        dgl_draft.save(out_dir / "dgl_draft.png")
    dgl_mask.save(out_dir / "dgl_mask.png")
    blue = np.asarray(dgl_mask) > 127

    cand_counts = {"both": 0, "dino_only": 0, "dgl_only": 0, "intact": 0}
    for c in cells:
        x0, y0, x1, y1 = c["bbox_px"]
        bf = float(blue[y0:y1, x0:x1].mean()) if (x1 > x0 and y1 > y0) else 0.0
        c["blue_frac"] = round(bf, 4)
        is_dino = c["dino_score"] >= args.dino_thr
        is_dgl = bf >= args.dgl_min_blue
        c["is_candidate"] = bool(is_dino or is_dgl)
        if is_dino and is_dgl:
            c["gate_source"] = "both"
        elif is_dino:
            c["gate_source"] = "dino_only"
        elif is_dgl:
            c["gate_source"] = "dgl_only"
        else:
            c["gate_source"] = "intact"
        cand_counts[c["gate_source"]] += 1

    timings["stage2_dgl_s"] = round(time.perf_counter() - t2, 2)
    print(f"[Stage 2] DGL done ({timings['stage2_dgl_s']}s) info={dgl_info} gates={cand_counts}", flush=True)

    arr2 = np.asarray(raw, dtype=np.float32).copy()
    arr2[blue, 0] *= 0.35
    arr2[blue, 1] *= 0.35
    arr2[blue, 2] = arr2[blue, 2] * 0.35 + 255 * 0.65
    ov2 = Image.fromarray(np.clip(arr2, 0, 255).astype(np.uint8))
    d2 = ImageDraw.Draw(ov2)
    gcol = {"both": (60, 230, 255), "dino_only": (255, 165, 40), "dgl_only": (255, 70, 210), "intact": (110, 110, 110)}
    for c in cells:
        d2.rectangle(c["bbox_px"], outline=gcol[c["gate_source"]], width=(2 if c["is_candidate"] else 1))
    ov2.save(out_dir / "stage2_dgl_candidates.jpg", quality=92)

    # ================= Stage 3: Live VLM column OCR + Corpus Alignment =================
    t3 = time.perf_counter()
    by_col: dict[int, list[dict]] = {}
    for c in cells:
        by_col.setdefault(c["column"], []).append(c)
    col_ids = sorted(by_col.keys())
    print(f"[Stage 3] Reading {len(col_ids)} columns with live VLM {args.vlm_endpoint} ...", flush=True)

    def _run_col(cid: int):
        cl = by_col[cid]
        rows = read_column_with_vlm(args.vlm_endpoint, args.vlm_model, raw, cl)
        return cid, rows

    vlm_errors = []
    with ThreadPoolExecutor(max_workers=args.vlm_workers) as ex:
        futs = {ex.submit(_run_col, cid): cid for cid in col_ids}
        done = 0
        for fut in as_completed(futs):
            cid = futs[fut]
            try:
                _, rows = fut.result()
                rmap = {r["row"]: r for r in rows}
                txt = []
                for c in by_col[cid]:
                    r = rmap[c["row"]]
                    st = "intact" if (r["char"] and not c["is_candidate"]) else ("partial" if r["char"] else "erased")
                    _add_observation(
                        c,
                        f"col{cid:02d}_r{c['row']:02d}",
                        "column_read",
                        {"char": r["char"], "status": st, "conf": r["conf"]},
                    )
                    txt.append(r["char"] or "□")
                done += 1
                print(f"  Col C{cid:02d} ({done}/{len(col_ids)}): {''.join(txt)}", flush=True)
            except Exception as exc:
                vlm_errors.append((cid, str(exc)))
                print(f"  Col C{cid:02d} ERROR: {exc}", flush=True)
    update_visual_consensus(cells)

    print(f"[Stage 3b] Aligning against corpus {args.chunks} ...", flush=True)
    ret = JointRetriever(Path(args.chunks))
    align_res = retrieve_and_align(cells, ret, extrapolate_boundaries=True)
    best = align_res.get("best")
    juan_ctx = {"title": "未知", "juan_full": None}
    if best:
        anc_off = best.text_offset + (best.pairs[0][1] if best.pairs else 0)
        juan_ctx = infer_doc_juan_context(Path(args.chunks), best.doc_id, anc_off)
        doc_cs = sorted(
            [d for d in ret.docs if d.get("doc_id") == best.doc_id],
            key=lambda d: str(d.get("chunk_id") or ""),
        )
        if doc_cs:
            best_cid = getattr(best, "chunk_id", None)
            c_idx = next((i for i, d in enumerate(doc_cs) if best_cid and d.get("chunk_id") == best_cid), None)
            if c_idx is None:
                aln_probe = "".join(str((c.get("alignment") or {}).get("character") or "") for c in cells)
                c_idx = max(
                    range(len(doc_cs)),
                    key=lambda i: sum(1 for k in range(0, max(1, len(aln_probe) - 3), 2) if aln_probe[k:k + 4] in (doc_cs[i].get("text") or "")),
                )
            win = doc_cs[max(0, c_idx - 2):min(len(doc_cs), c_idx + 6)]
            merged = ""
            for wd in win:
                wt = str(wd.get("text") or "")
                if not merged:
                    merged = wt
                    continue
                ov_len = 0
                for ol in range(min(220, len(merged), len(wt)), 15, -1):
                    if merged.endswith(wt[:ol]):
                        ov_len = ol
                        break
                merged += wt[ov_len:]
            if merged:
                bridge_anchored_gaps_v9(cells, merged, doc_id=best.doc_id, max_gap=12)
                bridge_cross_col_tails_v9(cells, merged, doc_id=best.doc_id, max_gap=10)

        # Protect outermost title columns from body-text hijack
        title_str = str(juan_ctx.get("title") or "")
        max_col_id = max(c["column"] for c in cells)
        for eid in sorted({1, min(2, max_col_id), max(1, max_col_id - 1), max_col_id}):
            ec = [c for c in cells if c["column"] == eid]
            ev = "".join(str(c.get("visual_char") or "") for c in ec)
            hits = sum(1 for ch in set(ev) if ch.strip() and ch in title_str)
            eal = [c for c in ec if (c.get("alignment") or {}).get("character")]
            if hits >= 3 and len(eal) / max(1, len(ec)) < 0.70 and eal:
                for c in ec:
                    c["alignment"] = None

    # Build slots for repair candidates
    slots = []
    for c in cells:
        vis = c.get("visual_char")
        aln = (c.get("alignment") or {}).get("character")
        # Prefer traditional form when VLM observed one or convert via prefer_traditional_glyph
        rec = None
        ev_type = "hold"
        if c["is_candidate"]:
            if aln:
                rec = prefer_traditional_glyph([aln, vis]) or aln
                ev_type = "submit_text_reconstructed" if not vis else "submit_visual_text"
            elif vis and len(vis.strip()) == 1:
                rec = vis.strip()
                ev_type = "submit_visual_only"
        c["recovered_character"] = rec
        if c["is_candidate"] and rec and len(rec) == 1:
            c["disposition"] = "submit"
            c["evidence_type"] = ev_type
            slots.append({
                "cell_id": c["cell_id"],
                "bbox": list(c["bbox_px"]),
                "cell_bbox": list(c["bbox_px"]),
                "glyph_bbox": list(c["bbox_px"]),
                "damage_type": "erased" if not vis else "partial",
                "observed_character": vis,
                "recovered_character": rec,
                "disposition": "submit",
                "evidence_type": ev_type,
                "confidence": round(float(c.get("visual_conf") or 0.9), 3),
                "dino_score": c["dino_score"],
                "blue_frac": c["blue_frac"],
                "box_source": c["box_source"],
                "gate_source": c["gate_source"],
            })
        else:
            c["disposition"] = "hold"
            c["evidence_type"] = "hold_intact" if not c["is_candidate"] else "hold_unresolved"

    ledger = {
        "image": args.image,
        "boxing": {
            "method": "autohdr_det_plus_dino",
            **box_stats,
            "dgl_min_blue": args.dgl_min_blue,
            "gates": cand_counts,
        },
        "alignment": {
            "doc_id": best.doc_id if best else None,
            "title": juan_ctx.get("title"),
            "juan_full": juan_ctx.get("juan_full"),
            "score": round(best.score, 2) if best else 0.0,
        },
        "vlm_errors": vlm_errors,
        "cells": cells,
        "slots": slots,
    }
    ledger_path = out_dir / "ledger.json"
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    timings["stage3_vlm_align_s"] = round(time.perf_counter() - t3, 2)
    print(
        f"[Stage 3] DONE ({timings['stage3_vlm_align_s']}s) doc={ledger['alignment']} "
        f"submit_slots={len(slots)} vlm_errors={len(vlm_errors)}",
        flush=True,
    )

    ov3 = raw.copy()
    d3 = ImageDraw.Draw(ov3)
    for s in slots:
        col = (255, 165, 40) if s["damage_type"] == "erased" else (60, 230, 120)
        d3.rectangle(s["glyph_bbox"], outline=col, width=2)
    ov3.save(out_dir / "stage3_vlm_overlay.jpg", quality=92)

    if args.skip_qwen:
        timings["total_s"] = round(time.perf_counter() - t0, 2)
        (out_dir / "pipeline_meta.json").write_text(json.dumps({"timings": timings, "ledger_summary": ledger["boxing"], "alignment": ledger["alignment"], "n_submit": len(slots)}, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    # ================= Stage 4: Qwen-Image-2.1-Turbo LoRA =================
    t4 = time.perf_counter()
    q_dir = out_dir / "qwen_outputs"
    q_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u",
        str(REPO_ROOT / "benchmarks/stele_joint_eval/degradation_sim/qwen21_pipeline_restore.py"),
        "--image", args.image,
        "--ledger", str(ledger_path),
        "--gate-mode", "as_saved",
        "--lora-path", args.lora_path,
        "--unihir-local", args.unihir_compare,
        "--unihir-full", args.unihir_compare,
        "--out-dir", str(q_dir),
        "--size", "512", "--fov-scale", "3.2", "--alpha", "16.0", "--steps", "8", "--seed", "42",
    ]
    print(f"[Stage 4] Running Qwen-Image-2.1 ({len(slots)} submit slots) ...", flush=True)
    subprocess.run(cmd, check=True)
    timings["stage4_qwen_s"] = round(time.perf_counter() - t4, 2)
    timings["total_s"] = round(time.perf_counter() - t0, 2)

    # Build clean 4-stage summary + zoom compare
    qb = Image.open(q_dir / "fs159_qwen21_boxes_only.png").convert("RGB")
    qn = Image.open(q_dir / "fs159_qwen21_neighborhood_blend.png").convert("RGB")
    m4 = Image.open(args.unihir_compare).convert("RGB").resize((W, H), Image.Resampling.LANCZOS) if Path(args.unihir_compare).exists() else raw

    tw, th = 1100, int(round(1100 * H / W))
    g = Image.new("RGB", (tw * 2, (th + 28) * 2), (16, 16, 16))
    gd = ImageDraw.Draw(g)
    for i, (lbl, im) in enumerate([
        (f"1. AutoHDR({box_stats['n_auto']})+DINO({box_stats['n_dino']})={box_stats['n_total_cells']} glyphs", ov1),
        (f"2. DGL live + DINO OR blue>={args.dgl_min_blue} ({cand_counts['both']+cand_counts['dino_only']+cand_counts['dgl_only']} cands)", ov2),
        (f"3. VLM Qwen3.8-27B + Corpus ({len(slots)} submit: {sum(1 for s in slots if s['damage_type']=='partial')}p/{sum(1 for s in slots if s['damage_type']=='erased')}e)", ov3),
        (f"4. Qwen-Image-2.1 run4 LoRA (edit_bbox feathered, {timings['total_s']:.0f}s total)", qb),
    ]):
        px, py = (i % 2) * tw, (i // 2) * (th + 28)
        gd.text((px + 8, py + 6), lbl, fill=(255, 230, 120))
        g.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (px, py + 28))
    g.save(out_dir / "pipeline_4stage_summary.jpg", quality=92)

    regions = [
        ("left_bot_C24_C29", (50, 440, 560, 990)),
        ("left_top_C20_C28", (100, 30, 680, 460)),
    ]
    cols = [("RAW", raw), ("Auto+DINO+DGL", ov2), ("Qwen21_edit", qb), ("Qwen21_nb", qn), ("Online_M4_stele", m4)]
    zw, zh = 360, 380
    z = Image.new("RGB", (zw * len(cols), (zh + 26) * len(regions)), (16, 16, 16))
    zd = ImageDraw.Draw(z)
    for ri, (rn, bx) in enumerate(regions):
        y0 = ri * (zh + 26)
        for ci, (cn, im) in enumerate(cols):
            x0 = ci * zw
            zd.text((x0 + 6, y0 + 5), f"{rn} | {cn}", fill=(255, 230, 120))
            z.paste(im.crop(bx).resize((zw, zh), Image.Resampling.LANCZOS), (x0, y0 + 26))
    z.save(out_dir / "pipeline_zoom_compare.jpg", quality=92)

    meta = {
        "timings": timings,
        "box_stats": box_stats,
        "dgl_info": dgl_info,
        "gates": cand_counts,
        "alignment": ledger["alignment"],
        "n_submit": len(slots),
        "n_partial": sum(1 for s in slots if s["damage_type"] == "partial"),
        "n_erased": sum(1 for s in slots if s["damage_type"] == "erased"),
        "vlm_errors": vlm_errors,
    }
    (out_dir / "pipeline_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PIPELINE_ALL_DONE:", json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
