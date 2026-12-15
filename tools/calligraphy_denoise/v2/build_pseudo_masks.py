"""Turn accepted VLM region decisions into local weak masks, never full-image GT."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from contracts import dump


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rois", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rois = {row["roi_id"]: row for row in json.loads(args.rois.read_text())["rois"]}
    decisions = {}
    for line in args.responses.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("status") == "ok":
            decisions[record["roi_id"]] = record["response"]
    by_image = defaultdict(lambda: {"remove": np.zeros((256, 256), np.uint8),
                                    "add": np.zeros((256, 256), np.uint8),
                                    "protect": np.zeros((256, 256), np.uint8),
                                    "unknown": np.zeros((256, 256), np.uint8), "roi_ids": []})
    accepted = {"remove": 0, "add": 0, "protect": 0, "unknown": 0, "conflict": 0}
    for roi_id, response in decisions.items():
        roi = rois[roi_id]
        mask = np.zeros(256 * 256, np.uint8)
        mask[np.asarray(roi["mask_pixels"], dtype=np.uint32)] = 1
        mask = mask.reshape(256, 256)
        item = by_image[roi["img_id"]]
        kind, action = response["kind"], response["action"]
        key = "remove" if kind == "foreign" and action == "remove" else \
              "add" if kind == "observed_ink_loss" and action == "add" else \
              "protect" if kind == "legitimate_stroke" and action in ("keep", "abstain") else "unknown"
        if np.any(item[key] & mask):
            accepted["conflict"] += 1
            continue
        item[key] |= mask
        item["roi_ids"].append(roi_id)
        accepted[key] += 1
    output = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for img_id, item in by_image.items():
        if (np.any(item["remove"] & item["protect"]) or np.any(item["add"] & item["unknown"])
                or np.any(item["remove"] & item["add"])):
            raise ValueError(f"Conflicting pseudo masks for {img_id}")
        path = args.out / f"{img_id}.npz"
        np.savez_compressed(path, remove=item["remove"], add=item["add"], protect=item["protect"],
                            unknown=item["unknown"])
        output[img_id] = {"path": str(path), "roi_ids": item["roi_ids"],
                          "counts": {name: int(item[name].sum()) for name in ("remove", "add", "protect", "unknown")}}
    dump(args.out / "manifest.json", {"version": "vlm_pseudo_v2", "images": output, "accepted": accepted,
                                       "response_count": len(decisions)})


if __name__ == "__main__":
    main()
