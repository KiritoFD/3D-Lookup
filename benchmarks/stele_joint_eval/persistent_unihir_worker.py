"""Persistent UniHIR GPU worker for P0-P4 Full/DGL/HSR/Local experiments.

Loads the frozen BAGEL model once and executes a JSONL manifest of jobs with
per-job SDPA backend / query chunk / resolution / timestep overrides, timing,
peak VRAM, M0-M4 mask protection outputs, and structured metrics logging.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "UniHIR") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "UniHIR"))

from benchmarks.stele_joint_eval.full_mask_protect import (  # noqa: E402
    apply_mask_protection,
    compute_image_metrics,
)


def _load_slots_from_job(job: dict, image_size: tuple[int, int], renderer) -> tuple[list[dict], list[list[int]]]:
    if "slots" in job:
        slots = job["slots"]
    elif job.get("ledger_path"):
        data = json.loads(Path(job["ledger_path"]).read_text(encoding="utf-8"))
        slots = data["slots"] if isinstance(data, dict) else data
    elif job.get("text_merge_path"):
        text = Path(job["text_merge_path"]).read_text(encoding="utf-8")
        anns = renderer.parse_stepref_annotations(text, image_size)
        slots = [
            {
                "bbox": [a[0], a[1], a[2], a[3]],
                "glyph_bbox": [a[0], a[1], a[2], a[3]],
                "damage_type": "partial",
                "observed_character": a[4],
                "recovered_character": a[4],
                "disposition": "submit",
                "evidence_type": "frozen_text_merge",
            }
            for a in anns
        ]
    else:
        slots = []
    boxes = [
        list(s.get("glyph_bbox") or s.get("bbox"))
        for s in slots
        if s.get("disposition") == "submit" and (s.get("glyph_bbox") or s.get("bbox"))
    ]
    return slots, boxes


def _make_vae_transform(max_size: int):
    from data.transforms import ImageTransform

    if max_size >= 2048:
        return ImageTransform(2048, 512, 16, True)
    if max_size >= 1536:
        return ImageTransform(1536, 512, 16, True)
    return ImageTransform(max_size, min(512, max_size), 16, True)


def _render_condition(inf, internal_img: Image.Image, slots: list[dict], exact_glyph_boxes: bool = True):
    from external_understanding import build_text_merge, ledger_to_external_records

    records = ledger_to_external_records(slots, internal_img.size)
    text_merge = build_text_merge(records)
    accepted = [
        r for r in records
        if r.repair_status == "accepted" and r.recovered_character and len(r.recovered_character.strip()) == 1
    ]
    if not accepted:
        return internal_img.copy(), [], text_merge, []
    unsupported = []
    if hasattr(inf.anno_render, "unsupported_chars"):
        unsupported = inf.anno_render.unsupported_chars(r.recovered_character.strip() for r in accepted)
    if exact_glyph_boxes and all(len(r.glyph_bbox_px) == 4 for r in accepted) and hasattr(
        inf.anno_render, "parse_pixel_annotations"
    ):
        annotations = inf.anno_render.parse_pixel_annotations(
            [
                (
                    r.glyph_bbox_px[0], r.glyph_bbox_px[1], r.glyph_bbox_px[2], r.glyph_bbox_px[3],
                    r.recovered_character.strip(),
                )
                for r in accepted
            ],
            internal_img.size,
            pad=0,
            adjust_overlap=True,
        )
    else:
        annotations = inf.anno_render.parse_stepref_annotations(text_merge, internal_img.size)
    condition_img = inf.anno_render.create_comparison_image(internal_img, annotations)
    return condition_img, annotations, text_merge, unsupported


def _run_job(inf, job: dict, invert_image) -> dict:
    job_id = job["job_id"]
    kind = job["kind"]
    out_dir = Path(job["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    sdpa = str(job.get("sdpa_backends", "flash,cudnn,math"))
    qchunk = str(job.get("query_chunk", "0"))
    prev_sdpa = os.environ.get("UNIHIR_SDPA_BACKENDS")
    prev_qchunk = os.environ.get("UNIHIR_SDPA_QUERY_CHUNK")
    os.environ["UNIHIR_SDPA_BACKENDS"] = sdpa
    os.environ["UNIHIR_SDPA_QUERY_CHUNK"] = qchunk

    src = Image.open(job["image"]).convert("RGB")
    internal = invert_image(src)
    clean_img = Image.open(job["clean_image"]).convert("RGB") if job.get("clean_image") else None
    dmg_mask = Image.open(job["damage_mask"]).convert("L") if job.get("damage_mask") else None
    stroke_mask = Image.open(job["stroke_mask"]).convert("L") if job.get("stroke_mask") else None
    dgl_mask = Image.open(job["dgl_mask"]).convert("L") if job.get("dgl_mask") else None

    num_timesteps = int(job.get("num_timesteps", 50))
    seed = int(job.get("seed", 42))
    max_size = int(job.get("max_size", 2048))

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    rec = {
        "job_id": job_id,
        "kind": kind,
        "image": job["image"],
        "output_dir": str(out_dir),
        "sdpa_backends": sdpa,
        "query_chunk": qchunk,
        "num_timesteps": num_timesteps,
        "max_size": max_size,
        "seed": seed,
        "status": "ok",
    }

    try:
        if kind == "dgl_draft":
            from external_understanding import generate_dgl_draft_artifacts

            dgl = generate_dgl_draft_artifacts(
                inf, internal, num_timesteps=num_timesteps, seed=seed,
                blue_threshold=float(job.get("blue_threshold", 18.0)),
            )
            dgl["draft_image"].save(out_dir / "dgl_draft_internal.png")
            invert_image(dgl["draft_image"].resize(src.size, Image.Resampling.LANCZOS)).save(out_dir / "dgl_draft.png")
            dgl["draft_mask"].save(out_dir / "dgl_mask.png")
            (out_dir / "dgl_boxes.json").write_text(
                json.dumps({"image_size": list(src.size), "boxes": dgl["boxes"]}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            rec["dgl_boxes"] = len(dgl["boxes"])
            rec["dgl_mask_pixels"] = int((np.asarray(dgl["draft_mask"]) > 127).sum())

        elif kind == "native_dgl_hsr":
            prompt = "请对图中破损位置进行定位，并输出破损定位图。"
            res = inf(
                image=internal,
                text=prompt,
                reflection_count=int(job.get("reflection_count", 6)),
                early_stop_unchanged=int(job.get("early_stop_unchanged", 0)),
                stop_before_ar=bool(job.get("stop_before_ar", False)),
                debug_hsr_images=False,
                think=False,
                max_think_token_n=int(job.get("max_new_tokens", 10000)),
                do_sample=False,
                cfg_text_scale=1.0,
                cfg_img_scale=1.0,
                cfg_interval=[0.0, 1.0],
                timestep_shift=3.0,
                num_timesteps=num_timesteps,
                cfg_renorm_min=0.0,
                cfg_renorm_type="global",
            )
            if res.get("draft") is not None:
                res["draft"].save(out_dir / "draft_internal.png")
                invert_image(res["draft"].resize(src.size, Image.Resampling.LANCZOS)).save(out_dir / "draft.png")
            (out_dir / "text_step1.txt").write_text(res.get("text_step1") or "", encoding="utf-8")
            (out_dir / "text_step2.txt").write_text(res.get("text_step2") or "", encoding="utf-8")
            (out_dir / "text_merge.txt").write_text(res.get("text_merge") or "", encoding="utf-8")
            anns = inf.anno_render.parse_stepref_annotations(res.get("text_merge") or "", src.size)
            (out_dir / "hsr_boxes.json").write_text(
                json.dumps(
                    {
                        "image_size": list(src.size),
                        "boxes": [{"bbox": [a[0], a[1], a[2], a[3]], "char": a[4]} for a in anns],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            rec["hsr_boxes"] = len(anns)
            if res.get("final_image") is not None:
                raw_out = invert_image(res["final_image"]).convert("RGB")
                if raw_out.size != src.size:
                    raw_out = raw_out.resize(src.size, Image.Resampling.LANCZOS)
                raw_out.save(out_dir / "raw_generated.png")
                rec["metrics_M0"] = compute_image_metrics(
                    raw_out, src, clean_rgb=clean_img, damage_mask_l=dmg_mask, stroke_mask_l=stroke_mask,
                    char_boxes_px=[a[:4] for a in anns],
                )

        elif kind == "full_ar":
            exact_boxes = bool(job.get("exact_glyph_boxes", True))
            slots, _ = _load_slots_from_job(job, src.size, inf.anno_render)
            condition_img, annotations, text_merge, unsupported = _render_condition(
                inf, internal, slots, exact_glyph_boxes=exact_boxes
            )
            rec["accepted_count"] = len(annotations)
            rec["unsupported_chars"] = unsupported
            if not annotations:
                raw_out = src.copy()
                condition_img.save(out_dir / "condition_internal.png")
                raw_out.save(out_dir / "raw_generated.png")
                rec["status"] = "skipped_empty_slots"
            else:
                src.save(out_dir / "input.png")
                invert_image(condition_img).save(out_dir / "condition.png")
                condition_img.save(out_dir / "condition_internal.png")
                (out_dir / "text_merge.txt").write_text(text_merge, encoding="utf-8")
                t_flow = time.perf_counter()
                vt = _make_vae_transform(max_size)
                gen_int = inf.run_ar_conditioned_image(
                    condition_img,
                    vae_transform=vt,
                    num_timesteps=num_timesteps,
                    seed=seed,
                )
                rec["flow_wall_seconds"] = round(time.perf_counter() - t_flow, 2)
                raw_out = invert_image(gen_int).convert("RGB")
                if raw_out.size != src.size:
                    raw_out = raw_out.resize(src.size, Image.Resampling.LANCZOS)
                raw_out.save(out_dir / "raw_generated.png")
                char_boxes = [list(a[:4]) for a in annotations]
                mask_strategies = job.get("mask_strategies") or ["M0", "M2"]
                rec["masks"] = {}
                for strat in mask_strategies:
                    comp, em = apply_mask_protection(
                        src, raw_out, char_boxes, strat,
                        dgl_mask=dgl_mask,
                        border=int(job.get("mask_border", 2)),
                        feather=int(job.get("mask_feather", 6)),
                    )
                    comp.save(out_dir / f"{strat}.png")
                    if em is not None and strat in ("M2", "M3", "M4"):
                        em.save(out_dir / f"mask_{strat}.png")
                    rec["masks"][strat] = compute_image_metrics(
                        comp, src,
                        edit_mask_l=em,
                        clean_rgb=clean_img,
                        damage_mask_l=dmg_mask,
                        stroke_mask_l=stroke_mask,
                        char_boxes_px=char_boxes,
                    )

        elif kind == "local_ar":
            from external_understanding import run_external_ar

            slots, boxes = _load_slots_from_job(job, src.size, inf.anno_render)
            res = run_external_ar(
                inf, internal, slots,
                mode="local_phase_b",
                num_timesteps=num_timesteps,
                seed=seed,
                output_dir=str(out_dir / "roi_debug"),
                roi_size=int(job.get("roi_size", 768)),
                context=int(job.get("context", 96)),
                latent_inpaint=bool(job.get("latent_inpaint", True)),
                mask_border=int(job.get("mask_border", 2)),
                mask_feather=int(job.get("mask_feather", 6)),
            )
            repaired = invert_image(res["repaired_image"]).convert("RGB")
            if repaired.size != src.size:
                repaired = repaired.resize(src.size, Image.Resampling.LANCZOS)
            repaired.save(out_dir / "local_result.png")
            plan = res.get("plan")
            rec["accepted_count"] = res["accepted_count"]
            rec["roi_count"] = len(getattr(plan, "tasks", ())) if plan else 0
            rec["estimated_tokens"] = getattr(plan, "estimated_tokens", None) if plan else None
            rec["metrics"] = compute_image_metrics(
                repaired, src, clean_rgb=clean_img, damage_mask_l=dmg_mask, stroke_mask_l=stroke_mask,
                char_boxes_px=boxes,
            )

        elif kind == "full_draft_local_hd":
            # L4: Low-res Full AR global style draft -> Local Phase B HD refinement conditioned on draft.
            from local_ar import run_cached_ar

            slots, boxes = _load_slots_from_job(job, src.size, inf.anno_render)
            condition_img, annotations, text_merge, unsupported = _render_condition(
                inf, internal, slots, exact_glyph_boxes=True
            )
            rec["accepted_count"] = len(annotations)
            rec["unsupported_chars"] = unsupported
            if not annotations:
                src.save(out_dir / "result.png")
                rec["status"] = "skipped_empty_slots"
            else:
                draft_size = int(job.get("draft_max_size", 1024))
                draft_steps = int(job.get("draft_steps", 20))
                t_draft = time.perf_counter()
                draft_int = inf.run_ar_conditioned_image(
                    condition_img,
                    vae_transform=_make_vae_transform(draft_size),
                    num_timesteps=draft_steps,
                    seed=seed,
                )
                draft_full_int = draft_int.resize(internal.size, Image.Resampling.LANCZOS)
                invert_image(draft_full_int).save(out_dir / "full_draft.png")
                rec["draft_wall_seconds"] = round(time.perf_counter() - t_draft, 2)

                # Blend draft inside char boxes as color/texture initialization while letting local Phase B sharpen strokes.
                draft_ext = invert_image(draft_full_int).convert("RGB")
                blended_ext, _ = apply_mask_protection(
                    src, draft_ext, [a[:4] for a in annotations], "M2", border=2, feather=4
                )
                blended_int = invert_image(blended_ext)
                t_loc = time.perf_counter()
                repaired_int, plan = run_cached_ar(
                    inf,
                    blended_int,
                    text_merge,
                    output_dir=str(out_dir / "roi_debug"),
                    mode="local",
                    roi_size=int(job.get("roi_size", 768)),
                    num_timesteps=num_timesteps,
                    seed=seed,
                    mask_hint=True,
                    context=int(job.get("context", 96)),
                    latent_inpaint=True,
                    tone_align=True,
                )
                rec["local_wall_seconds"] = round(time.perf_counter() - t_loc, 2)
                rec["roi_count"] = len(plan.tasks)
                rec["estimated_tokens"] = plan.estimated_tokens
                repaired_ext = invert_image(repaired_int).convert("RGB")
                if repaired_ext.size != src.size:
                    repaired_ext = repaired_ext.resize(src.size, Image.Resampling.LANCZOS)
                # Strict outside-mask protection back onto original src.
                final_ext, em = apply_mask_protection(src, repaired_ext, [a[:4] for a in annotations], "M2", border=2, feather=6)
                final_ext.save(out_dir / "result.png")
                rec["metrics"] = compute_image_metrics(
                    final_ext, src, edit_mask_l=em, clean_rgb=clean_img, damage_mask_l=dmg_mask,
                    stroke_mask_l=stroke_mask, char_boxes_px=[a[:4] for a in annotations],
                )
        else:
            raise ValueError(f"Unknown job kind: {kind!r}")

    except Exception as exc:
        rec["status"] = "failed"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        (out_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        rec["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / (1 << 30), 2)
        rec["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / (1 << 30), 2)
    rec["wall_seconds"] = round(time.perf_counter() - t0, 2)
    (out_dir / "job_result.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

    if prev_sdpa is None:
        os.environ.pop("UNIHIR_SDPA_BACKENDS", None)
    else:
        os.environ["UNIHIR_SDPA_BACKENDS"] = prev_sdpa
    if prev_qchunk is None:
        os.environ.pop("UNIHIR_SDPA_QUERY_CHUNK", None)
    else:
        os.environ["UNIHIR_SDPA_QUERY_CHUNK"] = prev_qchunk

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", required=True, help="JSONL file of jobs")
    ap.add_argument("--metrics-out", required=True, help="Output JSONL metrics log")
    ap.add_argument("--model-path", default="/root/Test/UniHIR/UniHIR")
    ap.add_argument("--residency", default="expert", choices=["expert", "legacy"])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    from utils import UniHIRInferencer, invert_image, load_model

    jobs = [json.loads(line) for line in Path(args.jobs).read_text(encoding="utf-8").splitlines() if line.strip()]
    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if args.resume and metrics_path.exists():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") in ("ok", "skipped_empty_slots"):
                done_ids.add(r["job_id"])

    t_load = time.perf_counter()
    model, tok, vae, vt, vtg, vitt, ntid = load_model(args.model_path, residency=args.residency)
    inf = UniHIRInferencer(model, vae, tok, vt, vtg, vitt, ntid)
    print(f"[worker] model loaded in {time.perf_counter() - t_load:.1f}s jobs={len(jobs)} skipped={len(done_ids)}", flush=True)

    with metrics_path.open("a", encoding="utf-8") as fh:
        for idx, job in enumerate(jobs, 1):
            if job["job_id"] in done_ids:
                print(f"[worker] [{idx}/{len(jobs)}] SKIP {job['job_id']}", flush=True)
                continue
            print(f"[worker] [{idx}/{len(jobs)}] START {job['job_id']} kind={job['kind']} size={job.get('max_size',2048)} steps={job.get('num_timesteps',50)} sdpa={job.get('sdpa_backends','flash,cudnn,math')} chunk={job.get('query_chunk',0)}", flush=True)
            rec = _run_job(inf, job, invert_image)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[worker] [{idx}/{len(jobs)}] DONE {job['job_id']} status={rec['status']} wall={rec['wall_seconds']}s peak={rec.get('peak_allocated_gib')}GiB", flush=True)


if __name__ == "__main__":
    main()
