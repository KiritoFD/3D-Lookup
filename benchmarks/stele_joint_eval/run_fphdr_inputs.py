"""Process image-only FPHDR manifests using the resident AutoHDR and UniHIR services."""

import argparse
import json
import os
import shutil
import time
import traceback
from pathlib import Path

from PIL import Image, ImageOps

from benchmarks.stele_joint_eval.run_hirbench_dgl_batch import call_dgl


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def process(rec, root, synthetic, endpoint):
    from run_autohdr_det import run_detector

    start = time.monotonic()
    pid = rec["page_id"]
    source = Path(rec["image_path"])
    if source.stem != pid or not source.is_file():
        raise ValueError(f"invalid input {source}")
    page = root / "pages" / pid
    s1, s2 = page / "stage1_boxes", page / "stage2_dgl"
    s1.mkdir(parents=True, exist_ok=True)
    s2.mkdir(exist_ok=True)
    image = Image.open(source).convert("RGB")
    if synthetic:
        image = ImageOps.invert(image)
    old_size = image.size
    image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    norm = s1 / "input_norm.png"
    detfile = s1 / "det.json"
    if not detfile.exists():
        image.save(norm)
        t = time.monotonic()
        boxes, scores, stride = run_detector(str(norm), port=12348, img_size=2048, conf=0.45, iou_thr=0.2)
        det = {
            "page_id": pid,
            "image_path": str(source),
            "norm_image_path": str(norm),
            "width": image.width,
            "height": image.height,
            "original_size": old_size,
            "inverted": synthetic,
            "stride": int(stride),
            "n_det": len(boxes),
            "wall_s": round(time.monotonic() - t, 2),
            "detections": [
                {"bbox": [round(float(v), 1) for v in b], "score": round(float(sc), 4)}
                for b, sc in zip(boxes, scores, strict=True)
            ],
        }
        save_json(detfile, det)
    else:
        det = json.loads(detfile.read_text())
    print(f"[det] {pid} boxes={det['n_det']} image={image.size} submitting DGL", flush=True)
    # The shared service may first need to finish a six-reflection UniHIR request.
    mask, draft, meta = call_dgl(endpoint, image, steps=30, seed=42, timeout=1200)
    if mask.size != image.size:
        raise ValueError(f"{pid}: DGL size {mask.size} != {image.size}")
    mask.save(s2 / "dgl_mask.png")
    draft.save(s2 / "dgl_draft.png")
    save_json(s2 / "dgl_meta.json", meta)
    row = {
        "page_id": pid,
        "n_det": det["n_det"],
        "dgl_boxes": meta["boxes"],
        "page_wall_s": round(time.monotonic() - start, 2),
    }
    save_json(page / "stage12_done.json", row)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_root", type=Path)
    ap.add_argument("--endpoint", default="http://127.0.0.1:6006")
    ap.add_argument("--endpoint-file", type=Path, help="Re-read a local DGL endpoint between pages")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    root = args.out_root.resolve()
    records = json.loads((root / "inputs.json").read_text())
    if not records or len({r["page_id"] for r in records}) != len(records):
        raise ValueError("empty or duplicate page IDs")
    print(
        "images",
        len(records),
        "inverted",
        args.synthetic,
        "device",
        os.getenv("CUDA_VISIBLE_DEVICES"),
        flush=True,
    )
    for i, rec in enumerate(records, 1):
        if (root / "pages" / rec["page_id"] / "stage12_done.json").exists():
            continue
        if shutil.disk_usage(root).free < 40 * 1024**3:
            raise RuntimeError("less than 40 GiB free")
        for attempt in range(3):
            try:
                endpoint = args.endpoint
                if args.endpoint_file and args.endpoint_file.exists():
                    endpoint = args.endpoint_file.read_text().strip()
                    if endpoint not in ("http://127.0.0.1:6006", "http://127.0.0.1:16063"):
                        raise ValueError(f"Unexpected DGL endpoint: {endpoint}")
                row = process(rec, root, args.synthetic, endpoint)
                break
            except Exception:
                traceback.print_exc()
                if attempt == 2:
                    raise
                time.sleep(15 * (attempt + 1))
        save_json(root / "progress.json", {"done_total": i, "target_total": len(records), "last": row})
        print(f"[{i}/{len(records)}]", row, flush=True)


if __name__ == "__main__":
    main()
