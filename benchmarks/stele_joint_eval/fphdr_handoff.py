"""Freeze and verify portable, image-generator-independent Pass 1 inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks.stele_joint_eval.repair_boxes import window_weights


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_page(folder):
    manifest = read(folder / "page.json")
    for rel, digest in manifest["sha256"].items():
        if sha(folder / rel) != digest:
            raise ValueError(f"{folder.name}: checksum mismatch for {rel}")
    return manifest


def freeze(page, output):
    """Write into a sibling directory so a crash cannot publish a partial page."""
    final = output / page.name
    if final.is_dir():
        return check_page(final)
    qi = page / "qwen_input"
    meta = read(qi / "meta.json")
    det = read(page / "stage1_boxes" / "det.json")
    slots = read(qi / "conditions.json")
    geometry = read(qi / "crops_info.json")
    stage = read(page / "stage3_done.json")
    if not (meta["page_id"] == stage["page_id"] == det["page_id"] == page.name):
        raise ValueError("page ID mismatch")
    if not (len(slots) == len(geometry) == meta["n_slots"] == stage["n_submit"] == len(meta["slots"])):
        raise ValueError(f"{page.name}: inconsistent slot counts")
    tmp = output / (".partial-" + page.name)
    for name in ("crops", "masks", "alpha"):
        (tmp / name).mkdir(parents=True, exist_ok=True)
    for source, rel in [
        (Path(det["image_path"]), "original.jpg"),
        (Path(meta["image_path"]), "page.png"),
        (page / "stage2_dgl" / "dgl_mask.png", "dgl_mask.png"),
        (page / "stage3_ocr_align" / "full_text.txt", "full_text.txt"),
        (qi / "conditions.json", "conditions.json"),
        (qi / "crops_info.json", "crops_info.json"),
    ]:
        shutil.copyfile(source, tmp / rel)
    width, height = meta["width"], meta["height"]
    with Image.open(tmp / "page.png") as image:
        image.load()
        if image.size != (width, height):
            raise ValueError("normalized page size mismatch")
    with Image.open(tmp / "original.jpg") as image:
        image.load()
        orig_size = list(image.size)
    meta["image_path"] = "page.png"
    write(tmp / "meta.json", meta)
    assets = [
        "original.jpg",
        "page.png",
        "dgl_mask.png",
        "full_text.txt",
        "conditions.json",
        "crops_info.json",
        "meta.json",
    ]
    records = []
    seen = set()
    for c, g, m in zip(slots, geometry, meta["slots"], strict=True):
        cid = c["cell_id"]
        if not (
            cid == g["cell_id"] == m["cell_id"]
            and cid not in seen
            and Path(cid).name == cid
            and c["char"] == m["char"]
            and len(c["char"]) == 1
            and c["prompt"].strip()
        ):
            raise ValueError(f"bad slot {cid}")
        seen.add(cid)
        x, y, u, v = c["glyph_bbox"]
        l, t, r, b = c["edit_bbox"]
        side = g["side"]
        if not (
            0 <= l <= x < u <= r <= width
            and 0 <= t <= y < v <= b <= height
            and g["gx1"] <= l
            and g["gy1"] <= t
            and g["gx2"] >= r
            and g["gy2"] >= b
            and g["gx2"] - g["gx1"] == g["gy2"] - g["gy1"] == side == c["crop_side"]
        ):
            raise ValueError(f"bad crop geometry {cid}")
        for key, subdir in (("crop_rel", "crops"), ("mask_rel", "masks")):
            rel = c[key]
            if rel != f"{subdir}/{cid}.png":
                raise ValueError(f"bad relative path {rel}")
            shutil.copyfile(qi / rel, tmp / rel)
            assets.append(rel)
            with Image.open(tmp / rel) as patch:
                patch.load()
                if patch.size != (meta["size"], meta["size"]) or patch.mode != "L":
                    raise ValueError(f"invalid patch {rel}")
                if key == "mask_rel":
                    mask = np.asarray(patch)
                    if not np.any(mask == 255) or not np.isin(mask, [0, 128, 255]).all():
                        raise ValueError(f"bad mask {rel}")
        alpha = f"alpha/{cid}.npy"
        np.save(tmp / alpha, window_weights(c["glyph_bbox"], c["edit_bbox"]), allow_pickle=False)
        assets.append(alpha)
        records.append({**c, "crop_geometry": g, "blend_alpha": alpha})
    manifest = {
        "format": "fphdr-input-v1",
        "page_id": page.name,
        "n_slots": len(slots),
        "original_size": orig_size,
        "page_size": [width, height],
        "model_input_size": meta["size"],
        "source": "original.jpg",
        "page": "page.png",
        "slots": records,
        "sha256": {a: sha(tmp / a) for a in assets},
    }
    write(tmp / "page.json", manifest)
    check_page(tmp)
    tmp.rename(final)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / "image_inputs"
    output.mkdir(exist_ok=True)
    pages = [i["page_id"] for i in read(root / "inputs.json")]
    if len(set(pages)) != len(pages):
        raise ValueError("duplicate pages")
    done = {}
    errors = {}
    while True:
        for pid in pages:
            p = root / "pages" / pid
            if pid in done or not (p / "stage3_done.json").exists() or errors.get(pid, 0) >= 3:
                continue
            if shutil.disk_usage(root).free < 40 * 1024**3:
                raise RuntimeError("low disk space")
            try:
                result = freeze(p, output)
            except (ValueError, OSError, KeyError) as exc:
                errors[pid] = errors.get(pid, 0) + 1
                print(f"[handoff ERROR] {pid} {exc}", flush=True)
                continue
            done[pid] = {
                "page_id": pid,
                "manifest": f"{pid}/page.json",
                "n_slots": result["n_slots"],
                "sha256": sha(output / pid / "page.json"),
            }
            write(
                output / "index.json",
                {
                    "total": len(pages),
                    "verified": len(done),
                    "slots": sum(x["n_slots"] for x in done.values()),
                    "pages": [done[k] for k in pages if k in done],
                },
            )
            print(f"[handoff {len(done)}/{len(pages)}] {pid} slots={result['n_slots']}", flush=True)
        if not args.watch or len(done) == len(pages):
            break
        if len(done) + sum(v >= 3 for v in errors.values()) == len(pages):
            raise RuntimeError("some pages failed validation")
        time.sleep(10)


if __name__ == "__main__":
    main()
