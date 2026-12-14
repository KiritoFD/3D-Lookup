"""Apply a trained RestoreNet checkpoint to single-character images."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from defects import binary_metrics, read_gray
from train import load_restore_model, restore_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="One image or a directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    model, _ = load_restore_model(args.checkpoint, args.device)
    paths = [args.input] if args.input.is_file() else sorted(path for path in args.input.iterdir() if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))
    if not paths:
        raise ValueError(f"No images found in {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    report = []
    for path in paths:
        image = read_gray(path)
        restored = restore_image(model, image, args.device, args.threshold)
        output = args.output / f"{path.stem}.png"
        cv2.imwrite(str(output), restored)
        metrics = binary_metrics(restored, image)
        report.append({
            "input": str(path), "output": str(output),
            "changed_pixel_ratio": float((np.abs(restored.astype(np.int16) - image.astype(np.int16)) > 2).mean()),
            "ink_delta": float((restored < 128).mean() - (image < 128).mean()),
            "input_ink_iou": metrics["iou"], "input_skeleton_recall": metrics["skeleton_recall"],
        })
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ok", "images": len(report), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
