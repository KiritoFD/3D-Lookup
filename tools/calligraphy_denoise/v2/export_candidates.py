"""Export shadow-mode edits with explicit remove/add/uncertainty evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from contracts import apply_edit, candidate_masks, dump, fields
from model import RestoreNetV2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--remove-threshold", type=float, default=0.9)
    parser.add_argument("--add-threshold", type=float, default=0.9)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = RestoreNetV2(checkpoint["arm"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    rows = [row for row in json.loads(args.manifest.read_text()) if row["split"] == "test"][:args.limit]
    output_root = args.output / "images"
    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    for row in rows:
        arrays = np.load(row["cache_path"])
        binary, raw = arrays["binary"], arrays["raw"]
        allow_remove, allow_add = candidate_masks(binary, raw)
        allow_add &= raw >= 0.18
        value = torch.from_numpy(fields(binary.astype(np.float32), raw, arrays["std"], arrays["red"], checkpoint["arm"]))[None].to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(value).float()[0]
        remove_probability = logits[0].sigmoid().cpu().numpy()
        add_probability = logits[1].sigmoid().cpu().numpy()
        uncertainty = logits[2].sigmoid().cpu().numpy()
        output, remove, add = apply_edit(binary, remove_probability, add_probability, allow_remove, allow_add,
                                         np.zeros_like(binary, bool), uncertainty >= 0.98,
                                         args.remove_threshold, args.add_threshold)
        image_path = output_root / f"{row['img_id']}.png"
        cv2.imwrite(str(image_path), np.where(output, 0, 255).astype(np.uint8))
        np.savez_compressed(args.output / f"{row['img_id']}_masks.npz", remove=remove, add=add,
                            uncertainty=uncertainty, allow_remove=allow_remove, allow_add=allow_add)
        records.append({"img_id": row["img_id"], "slot_name": row["slot_name"], "source_group_id": row["group_id"],
                        "output_path": str(image_path), "remove_pixels": int(remove.sum()), "add_pixels": int(add.sum()),
                        "uncertain_pixels": int((uncertainty >= 0.98).sum()), "candidate_remove_pixels": int(allow_remove.sum()),
                        "candidate_add_pixels": int(allow_add.sum()), "input_version": "raw_binary_v2",
                        "evidence_level": "cpu_candidate_plus_model", "human_reviewed": False})
    dump(args.output / "accepted_candidates.json", {"checkpoint": str(args.checkpoint), "arm": checkpoint["arm"],
                                                     "step": checkpoint["step"], "count": len(records), "records": records})


if __name__ == "__main__":
    main()
