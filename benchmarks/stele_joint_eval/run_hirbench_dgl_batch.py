"""Resumable Stage 1 (AutoHDR det_model) + Stage 2 (UniHIR DGL) batch runner for HIRBench.

Saves every intermediate artifact per page so later stages (DINO, AutoHDR reg_model,
JointRetriever, edge VLM, Qwen-Image-2.1, or alternative generators) can consume them
directly without ever re-running DGL.

Directory layout per page:
  <out_root>/<page_id>/
    stage1_boxes/
      det.json            # AutoHDR det_model (:12348) predictions + wall_s
      gt_boxes.json       # Parsed HIRBench <|box_start|> GT boxes (norm + px) + full text
    stage2_dgl/
      dgl_draft.png       # UniHIR DGL RGB draft (resized to input WxH)
      dgl_mask.png        # UniHIR DGL binary mask (L)
      dgl_meta.json       # Timings, box/pixel counts, quick DGL-vs-GT box coverage
      dgl_overlay.jpg     # Side-by-side/overlay QA image (for visual spot checks)
    stage12_done.json     # Completion marker for resumability
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BOX_RE = re.compile(r"<\|box_start\|>\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([^<]+?)\s*<\|box_end\|>")

if "/root/bagel_exp" not in sys.path:
    sys.path.insert(0, "/root/bagel_exp")


def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _b64_to_img(b64: str, mode: str = "RGB") -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64.split(",", 1)[-1]))).convert(mode)


def parse_hir_json(json_path: Path, W: int, H: int) -> dict:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    gpt_val = ""
    for m in data.get("conversations", []):
        if m.get("from") == "gpt":
            gpt_val = str(m.get("value") or "")
            break
    # Split off instruction preamble (first newline)
    text_body = gpt_val.split("\n", 1)[1] if "\n" in gpt_val else gpt_val
    gt_boxes = []
    for match in BOX_RE.finditer(text_body):
        nx1, ny1, nx2, ny2 = (int(match.group(i)) for i in range(1, 5))
        ch = match.group(5).strip()
        px1 = max(0, min(W - 1, int(round(nx1 * W / 1000.0))))
        py1 = max(0, min(H - 1, int(round(ny1 * H / 1000.0))))
        px2 = max(px1 + 1, min(W, int(round(nx2 * W / 1000.0))))
        py2 = max(py1 + 1, min(H, int(round(ny2 * H / 1000.0))))
        gt_boxes.append({
            "norm": [nx1, ny1, nx2, ny2],
            "bbox_px": [px1, py1, px2, py2],
            "char": ch,
        })
    return {
        "json_path": str(json_path),
        "n_gt_boxes": len(gt_boxes),
        "gt_boxes": gt_boxes,
        "text_body": text_body,
        "images": data.get("images", []),
    }


def build_stratified_manifest(
    hir_root: Path,
    target_n: int,
    seed: int,
    out_path: Path,
    must_include: list[str] | None = None,
) -> dict:
    json_dir = hir_root / "HIRBench-DGL/real"
    img_dir = hir_root / "images/DGL/real/inputs"
    tgt_dir = hir_root / "images/DGL/real/targets"
    records = []
    for jf in sorted(json_dir.glob("*_cot.json")):
        pid = jf.name.replace("_cot.json", "")
        ip = img_dir / f"{pid}.jpg"
        tp = tgt_dir / f"{pid}_mask.jpg"
        if not ip.exists():
            continue
        raw = jf.read_text(encoding="utf-8")
        bc = raw.count("<|box_start|>")
        series = "_".join(pid.split("_")[:2])
        records.append({
            "page_id": pid,
            "series": series,
            "gt_box_count": bc,
            "image_path": str(ip),
            "json_path": str(jf),
            "target_mask_path": str(tp) if tp.exists() else None,
        })

    # Assign damage tertiles across full pool
    sorted_bc = sorted(r["gt_box_count"] for r in records)
    n_all = len(sorted_bc)
    q1 = sorted_bc[n_all // 3]
    q2 = sorted_bc[(2 * n_all) // 3]
    for r in records:
        if r["gt_box_count"] <= q1:
            r["damage_bin"] = "light"
        elif r["gt_box_count"] <= q2:
            r["damage_bin"] = "medium"
        else:
            r["damage_bin"] = "severe"

    if target_n <= 0 or target_n >= len(records):
        selected = records
    else:
        rng = random.Random(seed)
        must = set(must_include or [])
        chosen = [r for r in records if r["page_id"] in must]
        chosen_ids = {r["page_id"] for r in chosen}
        remaining = [r for r in records if r["page_id"] not in chosen_ids]
        # Stratified by (damage_bin, series)
        buckets: dict[tuple[str, str], list[dict]] = {}
        for r in remaining:
            buckets.setdefault((r["damage_bin"], r["series"]), []).append(r)
        for v in buckets.values():
            rng.shuffle(v)
        need = target_n - len(chosen)
        # Proportional quota with largest-remainder rounding
        quotas = {}
        fracs = []
        tot_rem = len(remaining)
        used = 0
        for k, v in buckets.items():
            exact = need * (len(v) / tot_rem)
            q = int(exact)
            quotas[k] = q
            used += q
            fracs.append((exact - q, k))
        fracs.sort(reverse=True)
        for _, k in fracs[:max(0, need - used)]:
            quotas[k] += 1
        for k, v in sorted(buckets.items()):
            chosen.extend(v[:quotas[k]])
        chosen.sort(key=lambda r: r["page_id"])
        selected = chosen

    # Sort processing order: put must_include first so smoke checks show up immediately
    must_set = set(must_include or [])
    selected.sort(key=lambda r: (0 if r["page_id"] in must_set else 1, r["page_id"]))

    manifest = {
        "source": "HIRBench-DGL/real",
        "is_official_hirbench_test": False,
        "note": (
            "Official HIRBench-Test (490 held-out real images) is not present on 4094. "
            "This is a deterministic stratified subset of HIRBench-DGL/real (UniHIR train real split)."
        ),
        "pool_total": len(records),
        "selected_total": len(selected),
        "tertile_cutoffs": {"light_max": q1, "medium_max": q2},
        "seed": seed,
        "bin_counts": {
            b: sum(1 for r in selected if r["damage_bin"] == b)
            for b in ("light", "medium", "severe")
        },
        "pages": selected,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def call_dgl(endpoint: str, img: Image.Image, steps: int = 30, seed: int = 42, blue_thr: float = 18.0,
             *, timeout: int = 300) -> tuple[Image.Image, Image.Image, dict]:
    payload = {
        "image_b64": _img_to_b64(img),
        "num_timesteps": steps,
        "seed": seed,
        "blue_threshold": blue_thr,
    }
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/api/dgl",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    mask = _b64_to_img(data["draft_mask_b64"], "L")
    draft = _b64_to_img(data["draft_image_b64"], "RGB")
    meta = {
        "boxes": data.get("boxes"),
        "pixels": data.get("pixels"),
        "wall_s": data.get("wall_s"),
        "num_timesteps": steps,
        "seed": seed,
        "blue_threshold": blue_thr,
    }
    return mask, draft, meta


def dgl_box_coverage(mask_arr: np.ndarray, gt_boxes: list[dict], thr: float = 0.15) -> dict:
    if not gt_boxes:
        return {"n_gt": 0, "hit": 0, "recall": None, "mean_blue": None}
    h, w = mask_arr.shape
    m_bin = mask_arr > 127
    fracs = []
    hits = 0
    for b in gt_boxes:
        x0, y0, x1, y1 = b["bbox_px"]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            fracs.append(0.0)
            continue
        f = float(m_bin[y0:y1, x0:x1].mean())
        fracs.append(f)
        if f >= thr:
            hits += 1
    return {
        "n_gt": len(gt_boxes),
        "hit_thr": thr,
        "hit": hits,
        "recall": round(hits / len(gt_boxes), 4),
        "mean_blue": round(float(np.mean(fracs)), 4),
        "mask_area_frac": round(float(m_bin.mean()), 4),
    }


def make_overlay(raw_rgb: Image.Image, mask_l: Image.Image, gt_boxes: list[dict], det_boxes: list[dict]) -> Image.Image:
    W, H = raw_rgb.size
    arr = np.asarray(raw_rgb).astype(np.float32)
    m = (np.asarray(mask_l) > 127).astype(np.float32)
    # Tint DGL mask translucent blue
    arr[:, :, 0] = arr[:, :, 0] * (1 - 0.35 * m) + 40 * 0.35 * m
    arr[:, :, 1] = arr[:, :, 1] * (1 - 0.35 * m) + 120 * 0.35 * m
    arr[:, :, 2] = arr[:, :, 2] * (1 - 0.35 * m) + 255 * 0.35 * m
    ov = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    dr = ImageDraw.Draw(ov)
    for b in det_boxes:
        dr.rectangle(b["bbox"], outline=(60, 230, 120), width=1)
    for b in gt_boxes:
        dr.rectangle(b["bbox_px"], outline=(255, 80, 80), width=2)
    # Shrink slightly to save disk
    if W > 1200:
        ov = ov.resize((1200, int(round(1200 * H / W))), Image.Resampling.LANCZOS)
    return ov


def _normalize_to_black_bg(img_path: Path, norm_out_path: Path, invert_mode: str = "always") -> tuple[Image.Image, dict]:
    """Ensure image is standard rubbing polarity (black background, white text).

    ALL HIRBench-DGL/real inputs are pre-inverted (white paper / black ink, including
    12 heavily damaged pages whose median luminance dips to 110-126 because of dark noise,
    verified against UniHIR/examples/FS_12_138_2.jpg with mean pixel diff = 0.04).
    """
    raw = Image.open(img_path).convert("RGB")
    arr = np.asarray(raw)
    med_l = float(np.median(np.asarray(raw.convert("L"))))
    if invert_mode == "always":
        was_inverted = True
    elif invert_mode == "never":
        was_inverted = False
    else:
        was_inverted = med_l > 127.0
    norm_rgb = Image.fromarray(255 - arr, mode="RGB") if was_inverted else raw
    norm_out_path.parent.mkdir(parents=True, exist_ok=True)
    if not norm_out_path.exists():
        norm_rgb.save(norm_out_path, quality=96)
    return norm_rgb, {"orig_median_L": round(med_l, 2), "was_inverted": was_inverted, "invert_mode": invert_mode, "norm_image_path": str(norm_out_path)}


def extract_target_blue_mask(tgt_path: str | None, size: tuple[int, int]) -> np.ndarray | None:
    if not tgt_path:
        return None
    p = Path(tgt_path)
    if not p.exists():
        return None
    im = Image.open(p).convert("RGB")
    if im.size != size:
        im = im.resize(size, Image.Resampling.BILINEAR)
    arr = np.asarray(im).astype(np.int16)
    blue = arr[:, :, 2] - np.maximum(arr[:, :, 0], arr[:, :, 1])
    return blue > 18


def mask_iou_dice(pred_bin: np.ndarray, gt_bin: np.ndarray | None) -> dict | None:
    if gt_bin is None:
        return None
    p = pred_bin > 0
    g = gt_bin > 0
    inter = int((p & g).sum())
    union = int((p | g).sum())
    p_sum = int(p.sum())
    g_sum = int(g.sum())
    return {
        "iou": round(inter / union, 4) if union > 0 else 1.0,
        "dice": round(2 * inter / (p_sum + g_sum), 4) if (p_sum + g_sum) > 0 else 1.0,
        "pred_px": p_sum,
        "gt_px": g_sum,
    }


def run_det_stage(rec: dict, out_dir: Path, det_port: int, img_size: int, conf: float, iou_thr: float, invert_mode: str = "always") -> dict:
    from run_autohdr_det import run_detector

    s1 = out_dir / "stage1_boxes"
    s1.mkdir(parents=True, exist_ok=True)
    det_p = s1 / "det.json"
    gt_p = s1 / "gt_boxes.json"
    norm_p = s1 / "input_norm.jpg"

    img_path = Path(rec["image_path"])
    norm_rgb, pol_meta = _normalize_to_black_bg(img_path, norm_p, invert_mode=invert_mode)
    W, H = norm_rgb.size

    if det_p.exists():
        det_obj = json.loads(det_p.read_text(encoding="utf-8"))
    else:
        t0 = time.perf_counter()
        boxes, scores, stride = run_detector(str(norm_p), det_port, img_size, conf, iou_thr)
        wall = round(time.perf_counter() - t0, 2)
        det_obj = {
            "page_id": rec["page_id"],
            "image_path": str(img_path),
            "norm_image_path": str(norm_p),
            "polarity": pol_meta,
            "width": W,
            "height": H,
            "stride": int(stride),
            "conf": conf,
            "iou_thr": iou_thr,
            "img_size": img_size,
            "n_det": len(boxes),
            "wall_s": wall,
            "detections": [
                {"bbox": [round(float(v), 1) for v in b], "score": round(float(s), 4)}
                for b, s in zip(boxes, scores)
            ],
        }
        det_p.write_text(json.dumps(det_obj, ensure_ascii=False), encoding="utf-8")

    if gt_p.exists():
        gt_obj = json.loads(gt_p.read_text(encoding="utf-8"))
    else:
        gt_obj = parse_hir_json(Path(rec["json_path"]), W, H)
        gt_obj["page_id"] = rec["page_id"]
        gt_obj["width"] = W
        gt_obj["height"] = H
        gt_p.write_text(json.dumps(gt_obj, ensure_ascii=False), encoding="utf-8")

    return {"det": det_obj, "gt": gt_obj, "norm_path": str(norm_p), "polarity": pol_meta}


def wait_for_health(endpoint: str, timeout_s: int = 180) -> None:
    t0 = time.perf_counter()
    url = endpoint.rstrip("/") + "/health"
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                if obj.get("ready"):
                    print(f"[health] {url} ready: {obj}", flush=True)
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise RuntimeError(f"Timed out waiting for {url} after {timeout_s}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hir-root", type=Path, default=Path("/root/Downloads/1099604651778_KiritiFD/HIR"))
    ap.add_argument("--out-root", type=Path, default=Path("/root/bagel_exp/hirbench_pass1_runs/dgl_real_490"))
    ap.add_argument("--manifest", type=Path, help="Optional existing manifest JSON")
    ap.add_argument("--target-n", type=int, default=490)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=0, help="Process at most N pages (for smoke test)")
    ap.add_argument("--unihir-endpoint", default="http://127.0.0.1:6006")
    ap.add_argument("--det-port", type=int, default=12348)
    ap.add_argument("--det-img-size", type=int, default=2048)
    ap.add_argument("--det-conf", type=float, default=0.45)
    ap.add_argument("--det-iou", type=float, default=0.2)
    ap.add_argument("--dgl-steps", type=int, default=30)
    ap.add_argument("--dgl-seed", type=int, default=42)
    ap.add_argument("--blue-thr", type=float, default=18.0)
    ap.add_argument("--invert-mode", choices=("always", "auto", "never"), default="always")
    ap.add_argument("--save-overlay-all", action="store_true")
    args = ap.parse_args()

    out_root = args.out_root
    pages_root = out_root / "pages"
    pages_root.mkdir(parents=True, exist_ok=True)
    manifest_p = args.manifest or (out_root / "manifest_490.json")
    if manifest_p.exists():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    else:
        manifest = build_stratified_manifest(
            args.hir_root,
            target_n=args.target_n,
            seed=args.seed,
            out_path=manifest_p,
            must_include=["FS_12_138_2"],
        )
    pages = manifest["pages"]
    if args.limit > 0:
        pages = pages[:args.limit]
    print(
        f"[init] source={manifest['source']} selected={manifest['selected_total']} "
        f"run_limit={len(pages)} bins={manifest['bin_counts']} out={out_root}",
        flush=True,
    )

    wait_for_health(args.unihir_endpoint, timeout_s=180)

    summary_p = out_root / "stage12_summary.jsonl"
    progress_p = out_root / "progress.json"
    det_lock = threading.Lock()
    t_all = time.perf_counter()

    # Load already-done page IDs
    todo = [r for r in pages if not (pages_root / r["page_id"] / "stage12_done.json").exists()]
    done_prev = len(pages) - len(todo)
    print(f"[resume] already_done={done_prev}, todo={len(todo)}", flush=True)
    if not todo:
        print("[done] nothing left to run.", flush=True)
        return

    def _det_worker(rec: dict) -> dict:
        with det_lock:
            return run_det_stage(
                rec,
                pages_root / rec["page_id"],
                args.det_port,
                args.det_img_size,
                args.det_conf,
                args.det_iou,
                invert_mode=args.invert_mode,
            )

    recalls, dgl_walls, det_walls = [], [], []
    errors = []
    n_done_now = 0

    with ThreadPoolExecutor(max_workers=1) as det_pool:
        # Pre-submit first det task so GPU1 overlaps with GPU2 DGL
        pending_det = det_pool.submit(_det_worker, todo[0])
        for idx, rec in enumerate(todo):
            pid = rec["page_id"]
            pdir = pages_root / pid
            s2 = pdir / "stage2_dgl"
            s2.mkdir(parents=True, exist_ok=True)
            t_page = time.perf_counter()

            # Start next det call while current DGL runs
            next_det = det_pool.submit(_det_worker, todo[idx + 1]) if idx + 1 < len(todo) else None
            try:
                det_res = pending_det.result()
                norm_rgb = Image.open(det_res["norm_path"]).convert("RGB")
                mask_p = s2 / "dgl_mask.png"
                draft_p = s2 / "dgl_draft.png"
                meta_p = s2 / "dgl_meta.json"
                if mask_p.exists() and draft_p.exists() and meta_p.exists():
                    mask_l = Image.open(mask_p).convert("L")
                    dgl_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                else:
                    mask_l, draft_rgb, dgl_meta = call_dgl(
                        args.unihir_endpoint,
                        norm_rgb,
                        steps=args.dgl_steps,
                        seed=args.dgl_seed,
                        blue_thr=args.blue_thr,
                    )
                    mask_l.save(mask_p)
                    draft_rgb.save(draft_p)
                    mask_arr = np.asarray(mask_l)
                    cov = dgl_box_coverage(mask_arr, det_res["gt"]["gt_boxes"], thr=0.15)
                    gt_blue = extract_target_blue_mask(rec.get("target_mask_path"), norm_rgb.size)
                    dgl_meta["coverage_vs_gt"] = cov
                    dgl_meta["mask_vs_target"] = mask_iou_dice(mask_arr > 127, gt_blue)
                    dgl_meta["polarity"] = det_res["polarity"]
                    dgl_meta["page_id"] = pid
                    dgl_meta["damage_bin"] = rec["damage_bin"]
                    meta_p.write_text(json.dumps(dgl_meta, ensure_ascii=False, indent=2), encoding="utf-8")

                if args.save_overlay_all or idx < 20 or pid == "FS_12_138_2":
                    ov = make_overlay(norm_rgb, mask_l, det_res["gt"]["gt_boxes"], det_res["det"]["detections"])
                    ov.save(s2 / "dgl_overlay.jpg", quality=85)

                row = {
                    "page_id": pid,
                    "damage_bin": rec["damage_bin"],
                    "series": rec["series"],
                    "width": det_res["det"]["width"],
                    "height": det_res["det"]["height"],
                    "was_inverted": det_res["polarity"]["was_inverted"],
                    "n_gt_boxes": det_res["gt"]["n_gt_boxes"],
                    "n_det": det_res["det"]["n_det"],
                    "det_wall_s": det_res["det"]["wall_s"],
                    "dgl_boxes": dgl_meta.get("boxes"),
                    "dgl_pixels": dgl_meta.get("pixels"),
                    "dgl_wall_s": dgl_meta.get("wall_s"),
                    "dgl_gt_recall_015": (dgl_meta.get("coverage_vs_gt") or {}).get("recall"),
                    "dgl_gt_mean_blue": (dgl_meta.get("coverage_vs_gt") or {}).get("mean_blue"),
                    "dgl_target_iou": (dgl_meta.get("mask_vs_target") or {}).get("iou"),
                    "dgl_target_dice": (dgl_meta.get("mask_vs_target") or {}).get("dice"),
                    "page_wall_s": round(time.perf_counter() - t_page, 2),
                }
                (pdir / "stage12_done.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
                with summary_p.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(row, ensure_ascii=False) + "\n")

                n_done_now += 1
                if row["dgl_gt_recall_015"] is not None:
                    recalls.append(row["dgl_gt_recall_015"])
                if row["dgl_wall_s"] is not None:
                    dgl_walls.append(float(row["dgl_wall_s"]))
                det_walls.append(float(row["det_wall_s"]))

                elapsed = time.perf_counter() - t_all
                rate = elapsed / n_done_now
                eta_min = (len(todo) - (idx + 1)) * rate / 60.0
                prog = {
                    "done_total": done_prev + n_done_now,
                    "target_total": len(pages),
                    "done_this_run": n_done_now,
                    "errors": len(errors),
                    "elapsed_s": round(elapsed, 1),
                    "avg_s_per_page": round(rate, 2),
                    "eta_min": round(eta_min, 1),
                    "last_page": pid,
                    "mean_dgl_gt_recall_015": round(float(np.mean(recalls)), 4) if recalls else None,
                    "mean_dgl_wall_s": round(float(np.mean(dgl_walls)), 2) if dgl_walls else None,
                    "mean_det_wall_s": round(float(np.mean(det_walls)), 2) if det_walls else None,
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                progress_p.write_text(json.dumps(prog, ensure_ascii=False, indent=2), encoding="utf-8")
                if n_done_now == 1 or n_done_now % 10 == 0 or (idx + 1) == len(todo):
                    print(
                        f"[{done_prev + n_done_now}/{len(pages)}] {pid} ({rec['damage_bin']}) "
                        f"gt={row['n_gt_boxes']} det={row['n_det']}({row['det_wall_s']}s) "
                        f"dgl={row['dgl_boxes']}({row['dgl_wall_s']}s) rec@0.15={row['dgl_gt_recall_015']} "
                        f"avg={rate:.1f}s/pg ETA={eta_min:.1f}m",
                        flush=True,
                    )
            except Exception as e:
                err = {"page_id": pid, "error": repr(e), "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
                errors.append(err)
                print(f"[ERR] {pid}: {e!r}", flush=True)
                with (out_root / "stage12_errors.jsonl").open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps(err, ensure_ascii=False) + "\n")
            pending_det = next_det

    print(
        f"ALL_STAGE12_DONE: done={done_prev + n_done_now}/{len(pages)} "
        f"errors={len(errors)} elapsed={(time.perf_counter()-t_all)/60:.1f}m",
        flush=True,
    )


if __name__ == "__main__":
    main()
