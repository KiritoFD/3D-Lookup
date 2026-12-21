"""Execute Qwen-Image-2.1-Turbo / CV / UniHIR-B0 repair arms with resume support.

Usage (on 4094):
  cd /root/Test && PYTHONPATH=/root/Test python3 -m benchmarks.stele_joint_eval.turbo_repair.run_turbo \
      --run-root /root/bagel_exp/qwen21_turbo_24h/run01 --arms L1,L0,F0 --split dev
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .common import (
    adapt_prompt_polarity,
    arm_image_plan,
    build_direct_prompt,
    build_edit_prompt,
    compose_full_to_full,
    compose_roi_to_full,
    crop_roi,
    make_locator_image,
    sha256_bytes,
    sha256_file,
)

MODEL_DIR = "/root/models/Qwen-Image-2.1-Turbo"
ROI_SIZE = 640
FULL_OUTPUT_RES = 1024
BAGEL_SVC = "http://127.0.0.1:6006"


def _log(msg: str, log_path: Path | None = None) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def model_revision() -> str:
    mi = Path(MODEL_DIR) / "model_index.json"
    if mi.exists():
        return "modelscope:master@" + sha256_file(mi)[:12]
    return "unknown"


def code_revision() -> str:
    return os.environ.get("CODE_COMMIT", "working-tree")


def load_manifest(run_root: Path) -> list[dict]:
    return [json.loads(l) for l in open(run_root / "manifest.jsonl", encoding="utf-8") if l.strip()]


def _alpha_to_rgb(im: Image.Image) -> tuple[Image.Image, dict]:
    meta: dict[str, Any] = {"mode": im.mode, "size": list(im.size)}
    if im.mode == "RGBA":
        a = np.asarray(im.getchannel("A"), dtype=np.float32)
        meta.update({"alpha_min": int(a.min()), "alpha_max": int(a.max()),
                     "alpha_mean": round(float(a.mean()), 3)})
        # transparent output is a failure; still convert for inspection
        rgb = Image.alpha_composite(Image.new("RGBA", im.size, (0, 0, 0, 255)), im).convert("RGB")
    else:
        rgb = im.convert("RGB")
        meta.update({"alpha_min": 255, "alpha_max": 255, "alpha_mean": 255.0})
    arr = np.asarray(rgb.convert("L"), dtype=np.float32)
    meta.update({"mean": round(float(arr.mean()), 2), "std": round(float(arr.std()), 2)})
    return rgb, meta


def load_case_images(run_root: Path, case: dict, arm: str, base_arm: str | None = None,
                     invert_io: bool = False):
    plan = arm_image_plan(arm, case, base_arm)
    cid = case["case_id"]
    full = Image.open(run_root / case["source_path"]).convert("RGB")
    roi = Image.open(run_root / f"cases/{cid}/roi.png").convert("RGB")
    mask_roi = np.asarray(Image.open(run_root / case["edit_mask_path"]).convert("L"))
    refs = [Image.open(run_root / p).convert("RGB") for p in (case.get("reference_paths") or [])]
    if invert_io:
        full = ImageOps.invert(full)
        roi = ImageOps.invert(roi)
        refs = [ImageOps.invert(im) for im in refs]
    locator = None
    locator_name = "locator_inv.png" if invert_io else "locator.png"
    if "locator" in plan["images"]:
        locator = make_locator_image(full, case["target_bbox_xyxy"], mask_roi, case["roi_xyxy"])

    images: list[Image.Image] = []
    roles: list[str] = []
    paths: list[str] = []
    for r in plan["images"]:
        if r == "full":
            images.append(full)
            roles.append("full")
            paths.append(case["source_path"])
        elif r == "roi":
            images.append(roi)
            roles.append("roi")
            paths.append(f"cases/{cid}/roi.png")
        elif r == "locator":
            images.append(locator)
            roles.append("locator")
            paths.append(f"cases/{cid}/{locator_name}")
            (run_root / f"cases/{cid}/{locator_name}").parent.mkdir(parents=True, exist_ok=True)
            locator.save(run_root / f"cases/{cid}/{locator_name}")
        elif r == "refs":
            for p, im in zip(case.get("reference_paths") or [], refs):
                images.append(im)
                roles.append("reference")
                paths.append(p)
        else:
            raise ValueError(r)
    return images, roles, paths, plan


def _prepare_job(run_root: Path, case: dict, arm: str, seed: int, base_arm: str | None,
                 caption_instruction: str | None = None, retry_note: str | None = None,
                 force_prompt: str | None = None, invert_io: bool = False,
                 prompt_style: str = "fixed") -> dict:
    images, roles, paths, plan = load_case_images(run_root, case, arm, base_arm, invert_io=invert_io)
    if force_prompt is not None:
        prompt = adapt_prompt_polarity(force_prompt) if invert_io else force_prompt
    else:
        use_cap = arm in ("C1", "C2", "T1", "T2", "L4")
        if prompt_style == "direct":
            prompt = build_direct_prompt(arm, case, base_arm=base_arm, instruction=caption_instruction,
                                         retry_note=retry_note, use_caption_instruction=use_cap,
                                         polarity="inverted" if invert_io else "normal")
        else:
            prompt = build_edit_prompt(arm, case, base_arm=base_arm,
                                       instruction=caption_instruction,
                                       retry_note=retry_note,
                                       use_caption_instruction=use_cap)
            if invert_io:
                prompt = adapt_prompt_polarity(prompt)
    return {
        "images": images,
        "roles": roles,
        "paths": paths,
        "plan": plan,
        "prompt": prompt,
        "context_mode": plan["context_mode"],
        "output_kind": plan["output"],
    }


def _run_b1(run_root: Path, case: dict, out_dir: Path) -> dict:
    full = Image.open(run_root / case["source_path"]).convert("RGB")
    roi = Image.open(run_root / f"cases/{case['case_id']}/roi.png").convert("RGB")
    raw = roi.copy()
    registered = roi.copy()
    mask_roi = np.asarray(Image.open(run_root / case["edit_mask_path"]).convert("L"))
    protect = np.asarray(Image.open(run_root / case["protect_mask_path"]).convert("L"))
    composite, meta = compose_roi_to_full(full, registered, case["roi_xyxy"], mask_roi, protect,
                                          feather=0, apply_tone_match=False)
    return {
        "raw": raw, "registered": registered, "composite": composite,
        "actual_steps": 0, "resolution": list(roi.size), "time_s": 0.0,
        "peak_gpu_gib": 0.0, "peak_reserved_gib": 0.0, "compose_meta": meta,
        "alpha_meta": {"mode": "RGB", "size": list(roi.size), "alpha_min": 255, "alpha_max": 255, "alpha_mean": 255.0},
        "input_roles": ["roi"], "input_paths": [f"cases/{case['case_id']}/roi.png"],
        "input_sizes": [list(roi.size)], "context_mode": "no_edit",
        "prompt": "", "plan": {"images": ["roi"], "output": "roi", "context_mode": "no_edit"},
    }


def _run_b2(run_root: Path, case: dict, out_dir: Path) -> dict:
    import cv2
    full = Image.open(run_root / case["source_path"]).convert("RGB")
    roi = Image.open(run_root / f"cases/{case['case_id']}/roi.png").convert("RGB")
    mask_roi = np.asarray(Image.open(run_root / case["edit_mask_path"]).convert("L"))
    protect = np.asarray(Image.open(run_root / case["protect_mask_path"]).convert("L"))
    bgr = cv2.cvtColor(np.asarray(roi), cv2.COLOR_RGB2BGR)
    # Telea needs a 8-bit single-channel mask, non-zero where inpainted
    m = (mask_roi > 0).astype(np.uint8) * 255
    t0 = time.perf_counter()
    inp = cv2.inpaint(bgr, m, 3, cv2.INPAINT_TELEA)
    dt = time.perf_counter() - t0
    raw = Image.fromarray(cv2.cvtColor(inp, cv2.COLOR_BGR2RGB))
    registered = raw.copy()
    composite, meta = compose_roi_to_full(full, registered, case["roi_xyxy"], mask_roi, protect,
                                          feather=4, apply_tone_match=True)
    return {
        "raw": raw, "registered": registered, "composite": composite,
        "actual_steps": 0, "resolution": list(roi.size), "time_s": round(dt, 3),
        "peak_gpu_gib": 0.0, "peak_reserved_gib": 0.0, "compose_meta": meta,
        "alpha_meta": {"mode": "RGB", "size": list(roi.size), "alpha_min": 255, "alpha_max": 255, "alpha_mean": 255.0},
        "input_roles": ["roi", "mask"], "input_paths": [f"cases/{case['case_id']}/roi.png", case["edit_mask_path"]],
        "input_sizes": [list(roi.size)], "context_mode": "cv_telea",
        "prompt": "", "plan": {"images": ["roi"], "output": "roi", "context_mode": "cv_telea"},
    }


def _run_b0(run_root: Path, case: dict, out_dir: Path) -> dict:
    if not case.get("target_char"):
        raise RuntimeError("not_applicable_background")
    full = Image.open(run_root / case["source_path"]).convert("RGB")
    buf = io.BytesIO()
    full.save(buf, format="PNG")
    bbox = [int(v) for v in case["target_bbox_xyxy"]]
    slots = [{
        "disposition": "submit",
        "damage_type": case.get("damage_type") or "partial_stroke",
        "observed_character": case["target_char"],
        "recovered_character": case["target_char"],
        "cell_bbox": bbox,
        "glyph_bbox": bbox,
        "document_id": case.get("page_id"),
        "alignment_id": case.get("cell_id"),
    }]
    body = {
        "image_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "slots": slots,
        "steps": 50,
        "seed": 42,
        "max_size": 2048,
        "pitch": 54.0,
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(BAGEL_SVC + "/api/pipeline_ar", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=1800) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall = time.perf_counter() - t0
    def dec(key):
        im = Image.open(io.BytesIO(base64.b64decode(data[key]))).convert("RGB")
        return im
    cond = dec("condition_b64")
    raw_full = dec("M0_b64")
    mask_roi = np.asarray(Image.open(run_root / case["edit_mask_path"]).convert("L"))
    protect = np.asarray(Image.open(run_root / case["protect_mask_path"]).convert("L"))
    registered_full = raw_full.resize(full.size, Image.Resampling.LANCZOS)
    rx0, ry0, rx1, ry1 = case["roi_xyxy"]
    raw_roi = registered_full.crop((rx0, ry0, rx1, ry1))
    composite, meta = compose_full_to_full(full, raw_full, case["roi_xyxy"], mask_roi, protect,
                                           feather=4, apply_tone_match=True)
    return {
        "raw": raw_full, "registered": registered_full, "composite": composite,
        "condition": cond,
        "raw_roi": raw_roi,
        "actual_steps": 50, "resolution": list(raw_full.size), "time_s": round(wall, 2),
        "peak_gpu_gib": float(data.get("peak_gpu_gib") or 0.0), "peak_reserved_gib": 0.0,
        "compose_meta": meta,
        "alpha_meta": {"mode": raw_full.mode, "size": list(raw_full.size),
                       "alpha_min": 255, "alpha_max": 255, "alpha_mean": 255.0},
        "input_roles": ["full_b0_condition"], "input_paths": [case["source_path"]],
        "input_sizes": [list(full.size)], "context_mode": "full_page_blue_box_ttf",
        "prompt": "UniHIR native AR condition: blue box + TTF standard glyph",
        "plan": {"images": ["full_b0_condition"], "output": "full", "context_mode": "full_page_blue_box_ttf"},
        "b0_wall_s": float(data.get("wall_s") or wall),
        "b0_metrics": data.get("metrics"),
    }


def run_turbo_job(pipe, run_root: Path, case: dict, arm: str, seed: int, base_arm: str | None,
                  caption_instruction: str | None = None, retry_note: str | None = None,
                  force_prompt: str | None = None, out_arm: str | None = None,
                  roi_size: int = ROI_SIZE, full_res: int = FULL_OUTPUT_RES,
                  invert_io: bool = False, prompt_style: str = "fixed",
                  feather: int = 4, apply_tone_match: bool = True) -> dict:
    import torch
    prep = _prepare_job(run_root, case, arm, seed, base_arm, caption_instruction, retry_note,
                        force_prompt, invert_io=invert_io, prompt_style=prompt_style)
    images = prep["images"]
    prompt = prep["prompt"]
    plan = prep["plan"]
    cid = case["case_id"]
    out_arm_name = out_arm or arm
    # Persist transformed model inputs (e.g. inverted polarity) for audit/reproducibility.
    if invert_io:
        input_dir = run_root / "outputs" / cid / out_arm_name / str(seed) / "inputs"
        input_dir.mkdir(parents=True, exist_ok=True)
        new_paths = []
        for i, (im, role, _p) in enumerate(zip(images, prep["roles"], prep["paths"])):
            fn = f"input_{i}_{role}.png"
            im.save(input_dir / fn)
            new_paths.append(str((input_dir / fn).relative_to(run_root)).replace("\\", "/"))
        prep["paths"] = new_paths
    t_prep = time.perf_counter()
    step_count = {"n": 0}

    def cb(_pipe, step_index, timestep, callback_kwargs):
        step_count["n"] += 1
        return callback_kwargs

    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "image": images,
        "true_cfg_scale": 1.0,
        "use_kv_cache": True,
        "generator": torch.Generator("cpu").manual_seed(int(seed)),
        "output_type": "pil",
        "callback_on_step_end": cb,
    }
    if plan["output"] == "full":
        kwargs["output_resolution"] = int(full_res)
    else:
        kwargs["height"] = int(roi_size)
        kwargs["width"] = int(roi_size)
        kwargs["output_resolution"] = int(roi_size)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    res = pipe(**kwargs)
    dt = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / (2 ** 30)
    peak_res = torch.cuda.max_memory_reserved() / (2 ** 30)
    out = res.images[0]
    raw_model, alpha_meta = _alpha_to_rgb(out)
    if invert_io:
        raw = ImageOps.invert(raw_model)
    else:
        raw = raw_model.copy()

    full = Image.open(run_root / case["source_path"]).convert("RGB")
    roi = Image.open(run_root / f"cases/{case['case_id']}/roi.png").convert("RGB")
    mask_roi = np.asarray(Image.open(run_root / case["edit_mask_path"]).convert("L"))
    protect = np.asarray(Image.open(run_root / case["protect_mask_path"]).convert("L"))
    if plan["output"] == "full":
        registered = raw.resize(full.size, Image.Resampling.LANCZOS)
        raw_roi = registered.crop(tuple(case["roi_xyxy"]))
        composite, comp_meta = compose_full_to_full(full, raw, case["roi_xyxy"], mask_roi, protect,
                                                    feather=feather, apply_tone_match=apply_tone_match)
    else:
        registered = raw.resize(roi.size, Image.Resampling.LANCZOS) if raw.size != roi.size else raw.copy()
        raw_roi = registered
        composite, comp_meta = compose_roi_to_full(full, registered, case["roi_xyxy"], mask_roi, protect,
                                                   feather=feather, apply_tone_match=apply_tone_match)
    return {
        "raw": raw, "raw_model": raw_model, "registered": registered, "composite": composite,
        "raw_roi": raw_roi,
        "actual_steps": step_count["n"],
        "resolution": list(raw.size),
        "time_s": round(dt, 3),
        "peak_gpu_gib": round(peak_alloc, 3),
        "peak_reserved_gib": round(peak_res, 3),
        "compose_meta": comp_meta,
        "alpha_meta": alpha_meta,
        "input_roles": prep["roles"],
        "input_paths": prep["paths"],
        "input_sizes": [list(im.size) for im in images],
        "context_mode": prep["context_mode"],
        "prompt": prompt,
        "plan": plan,
        "requested_roi_size": int(roi_size),
        "requested_full_res": int(full_res),
        "invert_io": bool(invert_io),
        "prompt_style": prompt_style,
    }


def save_job_result(run_root: Path, case: dict, arm: str, seed: int, result: dict,
                    base_arm: str | None, caption: dict | None = None,
                    reused_from: str | None = None, extra_meta: dict | None = None) -> dict:
    cid = case["case_id"]
    out_dir = run_root / "outputs" / cid / arm / str(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = result["raw"]
    raw.save(out_dir / "raw.png")
    if result.get("raw_model") is not None:
        result["raw_model"].save(out_dir / "raw_model.png")
    result["registered"].save(out_dir / "registered.png")
    comp = result["composite"]
    comp.save(out_dir / "composite.png")
    if result.get("raw_roi") is not None:
        result["raw_roi"].save(out_dir / "raw_roi.png")
    if result.get("condition") is not None:
        result["condition"].save(out_dir / "condition.png")
    # diff visualization: amplified absolute diff between source and composite
    src = np.asarray(Image.open(run_root / case["source_path"]).convert("RGB"), dtype=np.int16)
    comp_arr = np.asarray(comp.convert("RGB"), dtype=np.int16)
    diff = np.abs(comp_arr - src).max(axis=2)
    Image.fromarray(np.clip(diff * 4, 0, 255).astype(np.uint8), mode="L").convert("RGB").save(out_dir / "diff.png")
    # also save ROI-level raw vs source diff for inspection
    roi_src = Image.open(run_root / f"cases/{cid}/roi.png").convert("RGB")
    if result.get("raw_roi") is not None:
        rraw = result["raw_roi"]
        if rraw.size != roi_src.size:
            rraw = rraw.resize(roi_src.size, Image.Resampling.LANCZOS)
        rd = np.abs(np.asarray(rraw, dtype=np.int16) - np.asarray(roi_src, dtype=np.int16)).max(axis=2)
        Image.fromarray(np.clip(rd * 3, 0, 255).astype(np.uint8), mode="L").convert("RGB").save(out_dir / "roi_diff.png")

    prompt = result.get("prompt") or ""
    (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    cap = caption or {}
    if cap:
        (out_dir / "caption.json").write_text(json.dumps(cap, ensure_ascii=False, indent=2), encoding="utf-8")
    input_meta = []
    for role, path, sz in zip(result["input_roles"], result["input_paths"], result["input_sizes"]):
        p = run_root / path
        input_meta.append({
            "role": role, "path": path, "size": sz,
            "sha256": sha256_file(p) if p.exists() else None,
        })
    (out_dir / "input_images.json").write_text(json.dumps(input_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    mask_hash = sha256_file(run_root / case["edit_mask_path"])
    timing = {
        "time_s": result["time_s"],
        "actual_steps": result["actual_steps"],
        "resolution": result["resolution"],
        "peak_gpu_gib": result["peak_gpu_gib"],
        "peak_reserved_gib": result["peak_reserved_gib"],
        "input_roles": result["input_roles"],
        "input_sizes": result["input_sizes"],
        "context_mode": result["context_mode"],
    }
    (out_dir / "timing.json").write_text(json.dumps(timing, ensure_ascii=False, indent=2), encoding="utf-8")

    alpha = result["alpha_meta"]
    err = result.get("error")
    if err is None:
        if alpha.get("alpha_mean", 255) < 128:
            err = "transparent_output"
        elif alpha.get("mean", 128) > 250 and alpha.get("std", 10) < 3:
            err = "all_white_output"
        elif alpha.get("mean", 128) < 5 and alpha.get("std", 10) < 3:
            err = "all_black_output"
    metrics = {
        "status": "error" if err else "ok",
        "error": err,
        "model": "Qwen/Qwen-Image-2.1-Turbo" if arm not in ("B0", "B1", "B2") else {"B0": "UniHIR-BAGEL-AR", "B1": "identity", "B2": "cv2.Telea"}[arm],
        "model_revision": model_revision() if arm not in ("B0", "B1", "B2") else ("unihir_service" if arm == "B0" else "n/a"),
        "code_commit": code_revision(),
        "arm": arm,
        "base_arm": base_arm,
        "case_id": cid,
        "page_id": case.get("page_id"),
        "cell_id": case.get("cell_id"),
        "target_char": case.get("target_char"),
        "category": case.get("category"),
        "damage_type": case.get("damage_type"),
        "split": case.get("split"),
        "is_real": bool(case.get("is_real")),
        "seed": int(seed) if str(seed).isdigit() else seed,
        "actual_steps": int(result["actual_steps"]),
        "resolution": result["resolution"],
        "input_image_sizes": result["input_sizes"],
        "input_roles": result["input_roles"],
        "context_mode": result["context_mode"],
        "prompt_hash": sha256_bytes(prompt.encode("utf-8")),
        "mask_hash": mask_hash,
        "output_sha256": sha256_file(out_dir / "composite.png"),
        "raw_sha256": sha256_file(out_dir / "raw.png"),
        "time_s": result["time_s"],
        "peak_gpu_gib": result["peak_gpu_gib"],
        "peak_reserved_gib": result["peak_reserved_gib"],
        "alpha_meta": alpha,
        "compose_meta": result["compose_meta"],
        "reused_from": reused_from,
        "prompt_preview": prompt[:400],
        "invert_io": bool(result.get("invert_io", False)),
        "polarity_mode": "invert_io" if result.get("invert_io") else "native_rubbing",
        "prompt_style": result.get("prompt_style", "fixed"),
        "requested_roi_size": result.get("requested_roi_size"),
        "requested_full_res": result.get("requested_full_res"),
    }
    if extra_meta:
        metrics.update(extra_meta)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def copy_result(src_dir: Path, dst_dir: Path, arm: str, seed: int, reused_from: str) -> dict:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fn in ["raw.png", "raw_model.png", "registered.png", "composite.png", "diff.png", "roi_diff.png", "raw_roi.png",
               "prompt.txt", "caption.json", "input_images.json", "timing.json", "metrics.json", "condition.png"]:
        if (src_dir / fn).exists():
            shutil.copy2(src_dir / fn, dst_dir / fn)
    if (src_dir / "inputs").is_dir():
        if (dst_dir / "inputs").exists():
            shutil.rmtree(dst_dir / "inputs")
        shutil.copytree(src_dir / "inputs", dst_dir / "inputs")
    m = json.loads((dst_dir / "metrics.json").read_text(encoding="utf-8"))
    m["arm"] = arm
    m["seed"] = int(seed) if str(seed).isdigit() else seed
    m["reused_from"] = reused_from
    (dst_dir / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    return m


def load_caption(run_root: Path, case_id: str) -> dict | None:
    p = run_root / "captions" / f"{case_id}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default="/root/bagel_exp/qwen21_turbo_24h/run01")
    ap.add_argument("--arms", default="L1")
    ap.add_argument("--split", default="all", choices=["all", "dev", "eval"])
    ap.add_argument("--cases", default="")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--base-arm", default="L1")
    ap.add_argument("--roi-size", type=int, default=ROI_SIZE)
    ap.add_argument("--full-res", type=int, default=FULL_OUTPUT_RES)
    ap.add_argument("--arm-suffix", default="")
    ap.add_argument("--invert-io", action="store_true")
    ap.add_argument("--prompt-style", default="fixed", choices=["fixed", "direct"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-load-if-none", action="store_true")
    args = ap.parse_args()

    run_root = Path(args.run_root)
    log_path = run_root / "run.log"
    manifest = load_manifest(run_root)
    if args.split != "all":
        manifest = [c for c in manifest if c.get("split") == args.split]
    if args.cases:
        wanted = {s.strip() for s in args.cases.split(",") if s.strip()}
        manifest = [c for c in manifest if c["case_id"] in wanted]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    suffix = args.arm_suffix or ""

    needs_turbo = any(a not in ("B0", "B1", "B2") for a in arms)
    pipe = None
    load_s = 0.0
    if needs_turbo:
        import torch
        from diffusers import QwenImage21Pipeline
        t0 = time.perf_counter()
        _log(f"loading {MODEL_DIR} (sequential_cpu_offload)...", log_path)
        pipe = QwenImage21Pipeline.from_pretrained(MODEL_DIR, dtype=torch.bfloat16)
        pipe.enable_sequential_cpu_offload()
        load_s = time.perf_counter() - t0
        _log(f"model loaded in {load_s:.1f}s rev={model_revision()}", log_path)
        (run_root / "model_load.json").write_text(json.dumps({"load_s": round(load_s, 2), "model_revision": model_revision(),
                                                              "offload": "sequential_cpu_offload"}, indent=2), encoding="utf-8")

    for case in manifest:
        cid = case["case_id"]
        cap = load_caption(run_root, cid)
        cap_instruction = None
        if cap:
            cap_instruction = (cap.get("structured") or {}).get("instruction") or cap.get("instruction")
        for arm in arms:
            if arm in ("B0", "B1", "B2"):
                job_seeds = [42]
            elif arm in ("C2", "T2"):
                job_seeds = [s for s in seeds if s != 42] or [123]
                # first candidate (seed 42) is C1; handled by judge/tool controller
                if not job_seeds:
                    continue
            else:
                job_seeds = seeds
            for seed in job_seeds:
                out_arm = arm + suffix
                out_dir = run_root / "outputs" / cid / out_arm / str(seed)
                metrics_path = out_dir / "metrics.json"
                if metrics_path.exists() and not args.force:
                    _log(f"skip existing {cid}/{out_arm}/{seed}", log_path)
                    continue
                # L3 without any clean reference is identical to L1; reuse L1 result
                if arm == "L3" and not case.get("reference_paths") and seed == 42:
                    src = run_root / "outputs" / cid / "L1" / "42"
                    if (src / "metrics.json").exists():
                        m = copy_result(src, out_dir, out_arm, seed, reused_from=f"{cid}/L1/42")
                        _log(f"L3 no-ref fallback reused L1 -> {cid}/{out_arm}/42", log_path)
                        continue
                # reuse C1 seed 42 for C2/T2 seed 42 if requested
                if arm in ("C2", "T2") and seed == 42:
                    src = run_root / "outputs" / cid / "C1" / "42"
                    if (src / "metrics.json").exists():
                        m = copy_result(src, out_dir, out_arm, seed, reused_from=f"{cid}/C1/42")
                        _log(f"reused C1 -> {cid}/{out_arm}/42", log_path)
                        continue
                t0 = time.perf_counter()
                try:
                    if arm == "B1":
                        res = _run_b1(run_root, case, out_dir)
                    elif arm == "B2":
                        res = _run_b2(run_root, case, out_dir)
                    elif arm == "B0":
                        res = _run_b0(run_root, case, out_dir)
                    else:
                        if arm in ("C1", "C2", "T1", "T2", "L4") and not cap_instruction:
                            raise RuntimeError(f"missing_caption:{cid}")
                        res = run_turbo_job(pipe, run_root, case, arm, seed, args.base_arm,
                                            caption_instruction=cap_instruction,
                                            roi_size=args.roi_size, full_res=args.full_res,
                                            out_arm=out_arm, invert_io=args.invert_io,
                                            prompt_style=args.prompt_style)
                    m = save_job_result(run_root, case, out_arm, seed, res, args.base_arm,
                                        caption=cap if arm in ("C1", "C2", "T1", "T2", "L4") else None)
                    _log(f"done {cid}/{out_arm}/{seed} status={m['status']} time={m['time_s']}s steps={m['actual_steps']} peak={m['peak_gpu_gib']}GiB", log_path)
                except Exception as e:
                    import traceback
                    tb = traceback.format_exc()
                    out_dir.mkdir(parents=True, exist_ok=True)
                    m = {
                        "status": "error", "error": f"{type(e).__name__}: {e}", "traceback": tb[-2000:],
                        "model": "Qwen/Qwen-Image-2.1-Turbo" if arm not in ("B0", "B1", "B2") else arm,
                        "model_revision": model_revision() if arm not in ("B0", "B1", "B2") else "n/a",
                        "code_commit": code_revision(), "arm": out_arm, "case_id": cid, "seed": int(seed),
                        "time_s": round(time.perf_counter() - t0, 2), "peak_gpu_gib": 0.0,
                        "actual_steps": 0, "resolution": None, "input_image_sizes": [],
                        "context_mode": None, "prompt_hash": None,
                        "mask_hash": sha256_file(run_root / case["edit_mask_path"]),
                        "output_sha256": None,
                    }
                    metrics_path.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
                    _log(f"ERROR {cid}/{arm}/{seed}: {type(e).__name__}: {e}", log_path)
    _log("run_turbo finished", log_path)


if __name__ == "__main__":
    main()
