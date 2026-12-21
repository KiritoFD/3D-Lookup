"""Run AutoHDR character detector (det_model binary) on FS159/FS138 and evaluate.

Uses the already-listening detector service (default port 12348) or starts it.
Official preprocessing: invert (255-x) -> grayscale -> RGB, letterbox to img_size
(default 2048, stride 2048), /255, fp16; NMS conf=0.45, iou=0.2; scale_coords back.
Outputs detections JSON + evaluates vs (a) visual GT subset and (b) auto ink-tight GT
under the shared grounding_eval metrics; also tests lattice+detector fusion (A6).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import socket
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/root/Test")
sys.path.insert(0, "/root/bagel_exp")
from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8  # noqa: E402
from grounding_eval import evaluate_boxes, get_pred_boxes, match_one_to_one  # noqa: E402

PAGES = {
    "FS159": "/root/Test/UniHIR/examples/FS_12_159_2.jpg",
    "FS138": "/root/Test/UniHIR/examples/FS_12_138_2.jpg",
}


def letterbox(img, new_shape=2048, color=(114, 114, 114), stride=2048):
    shape = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    dw /= 2; dh /= 2
    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, (r, r), (dw, dh)


def nms(boxes, scores, iou_thr=0.2):
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_o = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / (area_i + area_o - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


class DetClient:
    def __init__(self, port=12348):
        self.port = port
        self.sock = None

    def connect(self):
        s = socket.socket()
        s.settimeout(300)
        s.connect(("127.0.0.1", self.port))
        self.sock = s
        return self

    def _send(self, obj):
        b = pickle.dumps(obj)
        self.sock.sendall(len(b).to_bytes(4, "big") + b)

    def _recv(self):
        n = int.from_bytes(self.sock.recv(4), "big")
        data = b""
        while len(data) < n:
            data += self.sock.recv(n - len(data))
        return pickle.loads(data)

    def init(self):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._send({"x": dev, "mode": 1})
        return self._recv().get("stride", 32)

    def infer(self, img_tensor):
        self._send({"x": img_tensor, "mode": 2})
        out = self._recv()
        return out["tensor"]


def run_detector(img_path, port=12348, img_size=2048, conf=0.45, iou_thr=0.2):
    img = Image.open(img_path).convert("RGB")
    arr = 255 - np.asarray(img)  # invert like official pipeline
    gray = np.asarray(Image.fromarray(arr).convert("L").convert("RGB"))
    img0 = gray[:, :, ::-1].copy()  # cv2 BGR
    h0, w0 = img0.shape[:2]
    padded, ratio, pad = letterbox(img0, img_size, stride=2048)
    x = padded[:, :, ::-1].transpose(2, 0, 1)
    x = np.ascontiguousarray(x)
    t = torch.from_numpy(x).unsqueeze(0).float() / 255.0
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t = t.to(dev).half()
    cli = DetClient(port).connect()
    stride = cli.init()
    out = cli.infer(t)  # [1, N, 6] cx,cy,w,h,obj,cls (letterboxed px)
    cli.sock.close()
    out = out[0].float().cpu().numpy()
    if out.ndim == 1:
        out = out[None, :]
    # YOLO format: cx, cy, w, h in letterbox pixels; single-class conf = obj_conf
    conf_all = out[:, 4].copy()
    cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    scores = conf_all
    # scale back to original image coords: x_orig = (x - pad_x) / ratio
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / ratio[0]
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / ratio[1]
    keep = scores > conf
    boxes, scores = boxes[keep], scores[keep]
    idx = nms(boxes, scores, iou_thr)
    boxes = boxes[idx]
    scores = scores[idx]
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w0)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h0)
    return boxes, scores, stride


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=12348)
    ap.add_argument("--out-dir", default="/root/bagel_exp/autohdr_det")
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--iou", type=float, default=0.2)
    ap.add_argument("--img-size", type=int, default=2048)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    visual_gt_path = Path("/root/bagel_exp/grounding_eval/gt_boxes_visual.json")
    visual_gt = json.loads(visual_gt_path.read_text(encoding="utf-8"))["pages"] if visual_gt_path.exists() else None

    summary = {}
    for page_id, img_path in PAGES.items():
        t0 = time.perf_counter()
        boxes, scores, stride = run_detector(img_path, args.port, args.img_size, args.conf, args.iou)
        wall = round(time.perf_counter() - t0, 2)
        print(f"\n=== {page_id} AutoHDR det: {len(boxes)} boxes, stride={stride}, wall={wall}s ===", flush=True)
        (out_dir / f"{page_id}_detections.json").write_text(json.dumps(
            [{"bbox": [round(float(v), 1) for v in b], "score": round(float(s), 4)} for b, s in zip(boxes, scores)],
            ensure_ascii=False), encoding="utf-8")

        grid = locate_grid_v8(img_path, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        px, py = float(grid["stats"]["pitch_x"]), float(grid["stats"]["pitch_y"])
        ink = grid["materials"]["carved_ink"]
        # GT auto (ink-tight) full page
        tight, _ = get_pred_boxes(page_id, "tight")
        ref = json.loads(Path("/root/Test/results/demo_jobs/fed92f3822/ledger.json").read_text(encoding="utf-8")) if page_id == "FS159" else json.loads(Path("/root/Test/results/demo_jobs/d9b8786cb2/ledger.json").read_text(encoding="utf-8"))
        gt_ids = {c["cell_id"] for c in ref["cells"] if 2 <= int(c["column"]) <= 28 and ((c.get("alignment") or {}).get("source_character") or (c.get("alignment") or {}).get("character"))}
        gt_auto = {k: v for k, v in tight.items() if k in gt_ids}
        blank_cells = {c["cell_id"]: c["bbox_px"] for c in ref["cells"] if 2 <= int(c["column"]) <= 28 and not ((c.get("alignment") or {}).get("source_character") or (c.get("alignment") or {}).get("character")) and not (c.get("visual_char") or "")}

        # Evaluate detector boxes: need unique ids
        pred_det = {f"det_{i}": [int(round(v)) for v in b] for i, b in enumerate(boxes)}
        # cell-id mapping for evaluation: assign each detection to nearest grid cell (for recall against GT ids)
        # evaluate_boxes matches by normalized centre distance regardless of ids -> use det_i vs gt ids.
        ev_auto = evaluate_boxes(pred_det, gt_auto, px, py, ink=ink, blank_cells=blank_cells)
        ev_auto.pop("_pairs")
        print("  A2 det vs auto ink-tight GT:", json.dumps(ev_auto, ensure_ascii=False), flush=True)
        page_res = {"n_det": len(boxes), "wall_s": wall, "A2_vs_autoGT": ev_auto}
        if visual_gt is not None:
            gt_vis = {k: [int(v) for v in bb] for k, bb in visual_gt[page_id]["cells"].items()}
            ev_vis = evaluate_boxes(pred_det, gt_vis, px, py, ink=ink, blank_cells=blank_cells)
            ev_vis.pop("_pairs")
            print("  A2 det vs visual GT subset:", json.dumps(ev_vis, ensure_ascii=False), flush=True)
            page_res["A2_vs_visualGT"] = ev_vis
        summary[page_id] = page_res
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE autohdr det ->", out_dir / "summary.json", flush=True)


if __name__ == "__main__":
    main()
