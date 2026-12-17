"""Extract character bounding boxes from a clean/intact stele image for P2 training."""

import argparse
import json
import os
import re
from pathlib import Path

import torch
from PIL import Image

from utils import UniHIRInferencer, invert_image, load_model

BOX_RE = re.compile(r"<\|box_start\|>(\d+),(\d+),(\d+),(\d+),(.)<\|box_end\|>")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="UniHIR")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    model, tok, vae, vt, vtg, vitt, ntid = load_model(args.model, residency="expert")
    inf = UniHIRInferencer(model, vae, tok, vt, vtg, vitt, ntid)
    src = Image.open(args.image).convert("RGB")
    img = invert_image(src)
    w, h = src.size

    prompt = (
        "请按从右到左、从上到下的竖排阅读顺序逐字转写图中全部文字，"
        "每个字输出为 <|box_start|>x1,y1,x2,y2,字符<|box_end|>，"
        "坐标按 0-1000 归一化。只输出转写结果，不要解释。"
    )
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        ctx = inf.init_gen_context()
        ctx = inf.update_context_image(vt.resize_transform(img), ctx, vae=True, vit=True)
        ctx = inf.update_context_text(prompt, ctx)
        txt = inf.gen_text(ctx, max_length=6000, do_sample=False)

    boxes = []
    for x1, y1, x2, y2, ch in BOX_RE.findall(txt):
        px1 = max(0, min(w, int(int(x1) * w / 1000)))
        py1 = max(0, min(h, int(int(y1) * h / 1000)))
        px2 = max(0, min(w, int(int(x2) * w / 1000)))
        py2 = max(0, min(h, int(int(y2) * h / 1000)))
        if px2 > px1 + 8 and py2 > py1 + 8 and ch.strip():
            boxes.append({"x1": px1, "y1": py1, "x2": px2, "y2": py2, "char": ch})

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"image": args.image, "size": [w, h], "boxes": boxes, "raw": txt}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Extracted {len(boxes)} boxes -> {out}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("UNIHIR_SDPA_BACKENDS", "efficient,math")
    os.environ.setdefault("UNIHIR_SDPA_QUERY_CHUNK", "128")
    main()
