"""Stage3-v4 End-to-End Pipeline: 100% Open-Source CharDetYYD (ZERO AutoHDR det_model, ZERO UniHIR)
   + YD-Reinforced C4 + Top-5 Full Taisho DP + Zero-Leak Same-Stele Variant Consistency
   + Constrained VLM Gates 1&2 + Qwen-Image 256^2 BF16 NoViT + Gate 3 Closed-Loop Retry.

Supports:
  --mode frontend : Runs Stages 1-3 on --gpu-front (e.g. GPU 1, ~1.8 GB VRAM, ~45s for 50p),
                    computing exact HSR50 Detection (P/R/F1/r_L/r_M/r_S), Prompt Acc, and JOINT
                    across variant-consistency policies (none / page_strict_ge2 / vol_strict_ge2).
  --mode full     : Runs Stages 1-3 + Stage 4 Qwen-Image 256^2 BF16 + Gate 3 Retry on --gpu-gen (GPU 0),
                    and scores with official unchanged hsr50_score.py!
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

for p in (
    "/root/Test",
    "/root/bagel_exp/qimg21-pkgs",
    "/root/bagel_exp/hsr50_bf16_1224/code",
    "/root/bagel_exp/ggl_exp/hsr50_e2e_qwen256",
    "/root/bagel_exp/cbeta_taisho_full",
    "/root/bagel_exp/ggl_exp/char_fullres_exp",
    "/root/bagel_exp/ggl_exp/char_fullres_exp/v2",
    "/root/bagel_exp/ggl_exp/yd_plus_vlm_v3",
    "/root/bagel_exp/AutoHDR",
):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

from benchmarks.stele_joint_eval.repair_boxes import apply_image_policy
from benchmarks.stele_joint_eval.run_hirbench_stage3 import (
    _trad_eq,
    fuse_det_and_dgl_boxes,
    write_qwen_inputs,
)
from benchmarks.stele_joint_eval.degradation_sim.qwen21_pipeline_restore import composite_outputs
import build_and_bench_full_taisho as bt
import train_char_dmg_fullres as cf
import train_char_dmg_v2 as cfv2
import os
import subprocess
import cv2
import step2_top5_dp_and_yd_gap_recovery as s2


class ResidentRegModel:
    """Crash-safe AutoHDR reg_model subprocess pinned to a single physical GPU."""

    def __init__(self, executable_path: str, vocab_path: str, gpu_index: int = 1):
        self.executable_path = executable_path
        self.vocab = Path(vocab_path).read_text(encoding="utf-8").splitlines()
        self.gpu_index = gpu_index
        self.process: subprocess.Popen | None = None

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_index)
        self.process = subprocess.Popen(
            [self.executable_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        threading.Thread(target=lambda pipe: [None for _ in pipe], args=(self.process.stderr,), daemon=True).start()

    def cleanup(self) -> None:
        p = self.process
        self.process = None
        if p is not None and p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=3)
            except Exception:
                p.kill()

    def _infer_tensor(self, x_cpu: torch.Tensor) -> torch.Tensor:
        assert self.process and self.process.stdin and self.process.stdout
        data = pickle.dumps({"tensor": x_cpu, "device": "cuda"})
        self.process.stdin.write(len(data).to_bytes(4, "big"))
        self.process.stdin.write(data)
        self.process.stdin.flush()
        hdr = self.process.stdout.read(4)
        n = int.from_bytes(hdr, "big")
        out_b = self.process.stdout.read(n)
        return pickle.loads(out_b)["tensor"].cpu()

    def recognize_crops(self, char_ims: list[np.ndarray], bs: int = 32) -> tuple[list[list[str]], list[list[float]]]:
        if not char_ims:
            return [], []
        imgs_crop = []
        for im in char_ims:
            if im.ndim == 3:
                im = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
            h, w = im.shape[:2]
            if h <= 0 or w <= 0:
                imgs_crop.append(np.full((96, 96), 127, dtype=np.uint8))
                continue
            if h > w:
                nh, nw = 96, max(1, round(w * 96 / h))
            else:
                nh, nw = max(1, round(h * 96 / w)), 96
            rs = cv2.resize(im, (nw, nh))
            x0, y0 = round((96 - nw) / 2), round((96 - nh) / 2)
            crop = cv2.copyMakeBorder(rs, y0, 96 - nh - y0, x0, 96 - nw - x0, cv2.BORDER_CONSTANT, value=127)
            imgs_crop.append(crop)
        arr = np.asarray(imgs_crop, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        t_all = torch.from_numpy(arr[:, None, :, :])
        chars_out, probs_out = [], []
        for i in range(0, len(t_all), bs):
            logits = self._infer_tensor(t_all[i : i + bs])
            pr = torch.softmax(logits.float(), dim=-1)
            vals, idxs = torch.topk(pr, k=10, dim=-1)
            for vv, ii in zip(vals.tolist(), idxs.tolist()):
                chars_out.append([self.vocab[j] if j < len(self.vocab) else "" for j in ii])
                probs_out.append(vv)
        return chars_out, probs_out

HSR_ROOT = Path("/root/bagel_exp/hsr50_bf16_1224")
HSR_IMG = HSR_ROOT / "image_inputs"
LABELS_DIR = Path("/root/Downloads/FPHDR_ACL2025/FPHDR/labels")
S3_OLD = Path("/root/bagel_exp/ggl_exp/stage3_v2_hsr50/pages")
V3_DIR = Path("/root/bagel_exp/ggl_exp/yd_plus_vlm_v3")
V2_FULL_DIR = Path("/root/bagel_exp/ggl_exp/hsr50_e2e_qwen256/out_stage3_v2_full_ep04")
V2_FULL_IN = Path("/root/bagel_exp/ggl_exp/hsr50_e2e_qwen256/stage3_v2_full")
V2_HSR_PROBS = Path("/root/bagel_exp/ggl_exp/region_exp/hsr50_e2e/probs")
YD_NEW_DIR = V3_DIR / "yd_hsr50_p5_new"
AUTO = Path("/root/bagel_exp/AutoHDR")
LORA_256 = Path("/root/bagel_exp/qwen21_compress/run_256_128k_bf16_r32/lora_epoch_04.safetensors")

# Locked zero-leak Stage3-v3 hyperparameters (never tuned on HSR50!)
W_V2D = 0.10
THR_DET = 0.505
GATE1_P1 = 0.55
GATE2_CONF = 0.85


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _pool_map(prob_map: np.ndarray, bbox, orig_hw: tuple[int, int]) -> tuple[float, float]:
    if prob_map.ndim == 3:
        prob_map = prob_map[0]
    H, W = orig_hw
    mh, mw = prob_map.shape
    x1 = max(0, min(mw - 1, int(round(bbox[0] * mw / W))))
    y1 = max(0, min(mh - 1, int(round(bbox[1] * mh / H))))
    x2 = max(x1 + 1, min(mw, int(round(bbox[2] * mw / W))))
    y2 = max(y1 + 1, min(mh, int(round(bbox[3] * mh / H))))
    sub = prob_map[y1:y2, x1:x2]
    return float(sub.mean()), float(sub.max())


def build_variant_map(cell_lists: list[list[dict]], min_obs: int = 2, min_ratio: float = 0.70) -> dict[str, str]:
    """Zero-leak Same-Stele Variant Consistency learned strictly from intact high-conf cells."""
    obs: dict[str, Counter] = defaultdict(Counter)
    for cl in cell_lists:
        for c in cl:
            ct = c.get("taisho_char", "")
            t1 = c.get("top1", "")
            if len(ct) != 1 or len(t1) != 1:
                continue
            if c.get("p1", 0.0) >= 0.85 and c.get("p_fused", 1.0) < 0.30:
                obs[ct][t1] += 1
    vmap = {}
    for ct, cnt in obs.items():
        tot = sum(cnt.values())
        best_ch, best_n = cnt.most_common(1)[0]
        if best_ch != ct and best_n >= min_obs and (best_n / tot) >= min_ratio:
            vmap[ct] = best_ch
    return vmap


def run_frontend(preds_json: Path, out_dir: Path, gpu_front: int = 1, yd_dir: Path = YD_NEW_DIR) -> tuple[dict, dict]:
    """Run Stage 1-3 strictly from standalone CharDetYYD boxes (ZERO AutoHDR det_model!)."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{gpu_front}")
    pids = [r["page_id"] for r in json.loads((HSR_ROOT / "inputs.json").read_text())]
    preds_all = json.loads(preds_json.read_text(encoding="utf-8"))

    # 1. Build column-row grids strictly from standalone CharDetYYD boxes (empty DGL mask!)
    print(f"[Stage3-v4] Building standalone grids from {preds_json.name}...", flush=True)
    pages_cells = {}
    pages_hw = {}
    pages_old_led = {}
    for pid in pids:
        im = Image.open(HSR_IMG / pid / "page.png").convert("L")
        W, H = im.size
        pages_hw[pid] = (H, W)
        dets = [{"bbox": d["bbox"], "score": d["score"]} for d in preds_all[pid]]
        empty_dgl = np.zeros((H, W), dtype=np.uint8)
        cells, _meta = fuse_det_and_dgl_boxes(dets, empty_dgl, (W, H))
        pages_cells[pid] = cells
        pages_old_led[pid] = json.loads((S3_OLD / pid / "ledger_v2.json").read_text())

    # 2. Score C4_convnext_t_y_yd (4xTTA) + V2_D_full (w=0.10) on EVERY standalone cell
    print(f"[Stage3-v4] Running C4 4xTTA on cuda:{gpu_front}...", flush=True)
    c4_model = cfv2.CharDmgV2("convnext_tiny", in_ch=7).to(device).eval()
    c4_model.load_state_dict(
        torch.load("/root/bagel_exp/ggl_exp/char_fullres_exp/v2/models/C4_convnext_t_y_yd.pt", map_location="cpu", weights_only=True)
    )
    pages_mem, pid_to_idx = [], {}
    samples = []
    sample_refs = []
    for pid in pids:
        pid_to_idx[pid] = len(pages_mem)
        pages_mem.append(cf.make_page_entry(pid, HSR_IMG / pid / "page.png", yd_dir / f"{pid}.npz", need_yd=True))
        for ci, c in enumerate(pages_cells[pid]):
            x0, y0, x1, y1 = [int(round(v)) for v in c["bbox_px"]]
            samples.append((pid_to_idx[pid], x0, y0, x1, y1, 0))
            sample_refs.append((pid, ci))

    ds = cf.CharCropDataset(pages_mem, samples, crop_size=128, use_yd=True, train=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=192, shuffle=False, num_workers=4)
    probs_all = []
    with torch.no_grad():
        for x, _g in dl:
            x = x.to(device, dtype=torch.float32)
            pa = 0.0
            for fh, fv in ((False, False), (True, False), (False, True), (True, True)):
                xf = cfv2.apply_flip_with_normals(x, fh, fv, has_yd=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lc, lo = c4_model(xf)
                pa = pa + 0.5 * ((1.0 - torch.softmax(lc.float(), dim=1)[:, 0]) + torch.sigmoid(lo.float()[:, 0]))
            probs_all.append((pa / 4.0).cpu().numpy())
    p_c4_flat = np.concatenate(probs_all, axis=0)
    del c4_model, ds, dl, pages_mem
    torch.cuda.empty_cache()

    for (pid, ci), pc4 in zip(sample_refs, p_c4_flat):
        pages_cells[pid][ci]["c4_prob"] = float(pc4)

    for pid in pids:
        H, W = pages_hw[pid]
        v2d = np.load(V2_HSR_PROBS / f"{pid}_V2_D_full.npy")
        for c in pages_cells[pid]:
            v2m, v2x = _pool_map(v2d, c["bbox_px"], (H, W))
            c["p_fused"] = (1.0 - W_V2D) * c["c4_prob"] + W_V2D * (0.5 * v2m + 0.5 * v2x)

    # 3. Attach AutoHDR reg_model top-10 OCR (reuse matched cached boxes IoU >= 0.65; run reg_model on novel boxes!)
    novel_ocr_jobs = []  # (pid, ci, bbox)
    n_reused_ocr = 0
    b8_by_pid_cell = {}
    for pid in pids:
        old_cells = pages_old_led[pid]["cells"]
        for ci, c in enumerate(pages_cells[pid]):
            bb = c["bbox_px"]
            best_i, best_oc = 0.0, None
            for oc in old_cells:
                v = _iou(bb, oc["bbox_px"])
                if v > best_i:
                    best_i, best_oc = v, oc
            if best_oc is not None and best_i >= 0.60 and best_oc.get("top10_chars"):
                c["top10_chars"] = best_oc["top10_chars"]
                c["top10_probs"] = best_oc["top10_probs"]
                c["matched_old_cid"] = best_oc["cell_id"]
                if best_oc.get("evidence_type") == "b8_forensic_agent" and len((best_oc.get("recovered_character") or "").strip()) == 1:
                    b8_by_pid_cell[(pid, c["cell_id"])] = best_oc["recovered_character"].strip()
                n_reused_ocr += 1
            else:
                c["matched_old_cid"] = None
                novel_ocr_jobs.append((pid, ci, bb))

    print(f"[Stage3-v4] OCR reuse={n_reused_ocr}, novel_boxes_for_reg_model={len(novel_ocr_jobs)}", flush=True)
    if novel_ocr_jobs:
        rm = ResidentRegModel(str(AUTO / "dist/reg_model"), str(AUTO / "ckpt/dic_31524.txt"), gpu_index=gpu_front)
        try:
            rm.start()
            by_pid = defaultdict(list)
            for pid, ci, bb in novel_ocr_jobs:
                by_pid[pid].append((ci, bb))
            for pid, items in by_pid.items():
                gray = np.asarray(Image.open(HSR_IMG / pid / "page.png").convert("L"), dtype=np.uint8)
                H, W = gray.shape
                crops = []
                for _ci, bb in items:
                    x0, y0 = max(0, int(bb[0])), max(0, int(bb[1]))
                    x1, y1 = min(W, max(x0 + 2, int(bb[2]))), min(H, max(y0 + 2, int(bb[3])))
                    crops.append(255 - gray[y0:y1, x0:x1])
                chars, probs = rm.recognize_crops(crops, bs=32)
                for (ci, _bb), tc, tp in zip(items, chars, probs, strict=True):
                    pages_cells[pid][ci]["top10_chars"] = list(tc)
                    pages_cells[pid][ci]["top10_probs"] = [float(v) for v in tp]
        finally:
            rm.cleanup()

    # 4. Run Top-5 prob-weighted Banded SW over Full Taisho T01-T32
    print("[Stage3-v4] Running Top-5 prob-weighted Banded SW over Full Taisho T01-T32...", flush=True)
    idx = pickle.loads(Path("/root/bagel_exp/cbeta_taisho_full/taisho_t01_t32_index.pkl").read_bytes())
    xml_root = Path("/root/bagel_exp/cbeta_taisho_full/xml-p5")
    xml_map = {p.stem: p for p in xml_root.rglob("*.xml")}
    trad_cache: dict[str, str] = {}

    def get_trad_text(doc_id: str, expected_simp: str) -> str:
        if doc_id not in trad_cache:
            root = bt.ET.parse(xml_map[doc_id]).getroot()
            body = next(el for el in root.iter() if bt._localname(el.tag) == "body")
            parts: list[str] = []
            bt._extract_cjk(body, parts)
            comp = bt.compact(bt.CJK_RE.sub("", "".join(parts)))
            if len(comp) == len(expected_simp):
                trad_cache[doc_id] = comp
            else:
                out_c: list[str] = []
                for ch in comp:
                    s_ch = bt.to_simplified(ch)
                    out_c.extend([ch] * max(1, len(s_ch)))
                trad_cache[doc_id] = "".join(out_c[: len(expected_simp)])
        return trad_cache[doc_id]

    # Reuse cached Gate-2 arbiter overrides by matched old cell_id
    g2_data = json.loads((V3_DIR / "gate2_arbiter_results.json").read_text())
    g2_by_old = {
        (r["pid"], r["cell_id"]): r["ocr"]
        for r in g2_data["rows"]
        if r["unanimous_ocr"] and r["min_conf"] >= GATE2_CONF
    }

    doc_ids = {}
    for pid in pids:
        cells = pages_cells[pid]
        c4_map = {c["cell_id"]: c["c4_prob"] for c in cells}
        doc_id, sc, mp, _pairs, _trad, _off = s2.align_page_top5(cells, c4_map, idx, get_trad_text)
        doc_ids[pid] = doc_id
        for c in cells:
            t10c = c.get("top10_chars") or []
            t10p = c.get("top10_probs") or []
            c["top1"] = (t10c[0] if t10c else "").strip()
            c["p1"] = float(t10p[0]) if t10p else 0.0
            c["taisho_char"] = (mp.get(c["cell_id"]) or "").strip()

    # 5. Evaluate detection + prompt + JOINT across variant-consistency policies!
    by_vol = defaultdict(list)
    for pid in pids:
        by_vol["_".join(pid.split("_")[:2])].append(pid)

    page_vmaps = {pid: build_variant_map([pages_cells[pid]], min_obs=2, min_ratio=0.70) for pid in pids}
    vol_vmaps = {
        vol: build_variant_map([pages_cells[p] for p in ps], min_obs=2, min_ratio=0.70)
        for vol, ps in by_vol.items()
    }

    policy_reports = {}
    packed_slots_by_policy = {}

    for pol_name in ("none", "page_strict_ge2", "vol_strict_ge2"):
        tp = fp = n_pred = n_gt = 0
        g_hit = Counter(); g_tot = Counter()
        prompt_hit_trad = prompt_hit_exact = 0
        g_joint = Counter()
        slots_by_pid = {}

        for pid in pids:
            H, W = pages_hw[pid]
            vol = "_".join(pid.split("_")[:2])
            vmap = {} if pol_name == "none" else (page_vmaps[pid] if pol_name == "page_strict_ge2" else vol_vmaps[vol])
            d = json.loads((LABELS_DIR / f"{pid}.json").read_text())
            sx, sy = W / d["width"], H / d["height"]
            gts = []
            for ch in d["chars"]:
                if not ch.get("txt"):
                    continue
                g = ch["grade"] if ch["grade"] not in (None, "None") else "intact"
                if g == "intact":
                    continue
                x, y = max(0, round(ch["x"] * sx)), max(0, round(ch["y"] * sy))
                u, v = min(W, round((ch["x"] + ch["w"]) * sx)), min(H, round((ch["y"] + ch["h"]) * sy))
                if x < u and y < v:
                    gts.append(([x, y, u, v], g, ch["txt"]))
                    g_tot[g] += 1
            n_gt += len(gts)

            slots = []
            for c in pages_cells[pid]:
                if c["p_fused"] < THR_DET:
                    continue
                cid = c["cell_id"]
                o1 = c["top1"] if len(c["top1"]) == 1 else "待"
                p1 = c["p1"]
                tch = c["taisho_char"]
                old_cid = c.get("matched_old_cid")

                if len(tch) == 1:
                    if old_cid and (pid, old_cid) in g2_by_old:
                        pred_ch = g2_by_old[(pid, old_cid)]
                        ev = "gate2_arbiter_ocr"
                    else:
                        pred_ch = vmap.get(tch, tch)
                        ev = "taisho_top5_vmap" if pred_ch != tch else "taisho_top5_dp"
                else:
                    if p1 >= GATE1_P1 and o1 != "待":
                        pred_ch = o1
                        ev = "gate1_keep_autohdr"
                    elif (pid, cid) in b8_by_pid_cell:
                        pred_ch = b8_by_pid_cell[(pid, cid)]
                        ev = "gate1_b8_called"
                    else:
                        pred_ch = o1
                        ev = "autohdr_fallback"

                slots.append({
                    "cell_id": cid,
                    "bbox": [int(round(v)) for v in c["bbox_px"]],
                    "glyph_bbox": [int(round(v)) for v in c["bbox_px"]],
                    "recovered_character": pred_ch,
                    "disposition": "submit",
                    "evidence_type": ev,
                    "c4_prob": round(c["p_fused"], 4),
                })

            slots_by_pid[pid] = slots
            n_pred += len(slots)
            used = set()
            for s in slots:
                pb = s["bbox"]
                bi, bj = 0.0, -1
                for j, (gb, _g, _t) in enumerate(gts):
                    if j in used:
                        continue
                    v_iou = _iou(pb, gb)
                    if v_iou > bi:
                        bi, bj = v_iou, j
                if bi >= 0.50 and bj >= 0:
                    used.add(bj)
                    tp += 1
                    _, gg, gtxt = gts[bj]
                    g_hit[gg] += 1
                    if s["recovered_character"] == gtxt:
                        prompt_hit_exact += 1
                    if _trad_eq(s["recovered_character"], gtxt):
                        prompt_hit_trad += 1
                        g_joint[gg] += 1
                else:
                    fp += 1

        P = tp / max(1, n_pred)
        R = tp / max(1, n_gt)
        F1 = 2 * P * R / max(1e-9, P + R)
        rep = {
            "n_gt": n_gt,
            "n_pred": n_pred,
            "tp": tp,
            "fp": fp,
            "P": round(100 * P, 2),
            "R": round(100 * R, 2),
            "F1": round(100 * F1, 2),
            "r_L": round(100 * g_hit["light"] / max(1, g_tot["light"]), 2),
            "r_M": round(100 * g_hit["medium"] / max(1, g_tot["medium"]), 2),
            "r_S": round(100 * g_hit["severe"] / max(1, g_tot["severe"]), 2),
            "missed_severe": g_tot["severe"] - g_hit["severe"],
            "prompt_acc_trad_on_tp": round(100 * prompt_hit_trad / max(1, tp), 2),
            "prompt_acc_exact_on_tp": round(100 * prompt_hit_exact / max(1, tp), 2),
            "JOINT_trad": round(100 * prompt_hit_trad / max(1, n_gt), 2),
            "JOINT_exact": round(100 * prompt_hit_exact / max(1, n_gt), 2),
            "JOINT_severe_trad": round(100 * g_joint["severe"] / max(1, g_tot["severe"]), 2),
            "aligned_pages": sum(1 for v in doc_ids.values() if v),
        }
        policy_reports[pol_name] = rep
        packed_slots_by_policy[pol_name] = slots_by_pid
        print(
            f"  [Policy={pol_name:16s}] F1={rep['F1']:.2f}% (P={rep['P']:.2f} R={rep['R']:.2f}) "
            f"r_L={rep['r_L']:.2f} r_M={rep['r_M']:.2f} r_S={rep['r_S']:.2f}% (missed_S={rep['missed_severe']}/{g_tot['severe']}) | "
            f"Prompt_trad={rep['prompt_acc_trad_on_tp']:.2f}% | JOINT_trad={rep['JOINT_trad']:.2f}% "
            f"JOINT_exact={rep['JOINT_exact']:.2f}% JOINT_S={rep['JOINT_severe_trad']:.2f}%",
            flush=True,
        )

    summary = {
        "preds_json": str(preds_json),
        "wall_s": round(time.perf_counter() - t0, 1),
        "n_reused_ocr": n_reused_ocr,
        "n_novel_ocr": len(novel_ocr_jobs),
        "policies": policy_reports,
    }
    (out_dir / "frontend_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary, {"pages_cells": pages_cells, "slots_by_policy": packed_slots_by_policy, "pids": pids}


def run_stage4_qwen256(
    fe_state: dict,
    policy_name: str,
    out_dir: Path,
    lora_path: Path = LORA_256,
    gpu_gen: int = 0,
    run_gate3_retry: bool = True,
) -> dict:
    """Run Stage 4 Qwen-Image 256^2 BF16 (delta inference) + Gate 3 Retry + official hsr50_score.py."""
    import run_qwen256_eval as rq

    device = torch.device(f"cuda:{gpu_gen}")
    pids = fe_state["pids"]
    slots_by_pid = fe_state["slots_by_policy"][policy_name]
    pages_cells = fe_state["pages_cells"]
    pack_root = out_dir / f"inputs_{policy_name}"
    out_gen = out_dir / f"out_{policy_name}_v4a"
    out_retry = out_dir / f"out_{policy_name}_v4b_retry"

    bundles = []
    for pid in pids:
        src = HSR_IMG / pid / "page.png"
        gray = np.asarray(Image.open(src).convert("L"), dtype=np.uint8)
        cells_all = [{"cell_id": c["cell_id"], "bbox_px": [int(round(v)) for v in c["bbox_px"]]} for c in pages_cells[pid]]
        slots = slots_by_pid[pid]
        pdir = pack_root / pid
        pdir.mkdir(parents=True, exist_ok=True)
        led = {"page_id": pid, "cells": cells_all, "slots": slots}
        apply_image_policy(led, gray)
        conds = write_qwen_inputs(pdir, src, gray, led)
        cinfo_list = json.loads((pdir / "qwen_input/crops_info.json").read_text())
        ev_by_id = {s["cell_id"]: (s["evidence_type"], s["c4_prob"]) for s in slots}
        b_slots, crop_paths, crops_info, prompts = [], [], [], []
        for c, ci in zip(conds, cinfo_list, strict=True):
            ev_t, c4_p = ev_by_id[c["cell_id"]]
            b_slots.append({
                "cell_id": c["cell_id"], "target_bbox": c["glyph_bbox"], "edit_bbox": c["edit_bbox"],
                "damage_bin": c["damage_bin"], "char": c["char"],
                "evidence_type": ev_t, "c4_prob": c4_p,
            })
            crop_paths.append(pdir / "qwen_input" / c["crop_rel"])
            crops_info.append((ci["gx1"], ci["gy1"], ci["gx2"], ci["gy2"], ci["side"]))
            prompts.append(c["prompt"])
        bundles.append({
            "page_id": pid, "raw_gray": gray, "slots": b_slots,
            "crop_paths": crop_paths, "crops_info": crops_info, "prompts": prompts,
        })

    # Reuse exact unchanged raw_256 crops (by exact (pid, prompt, target_bbox, edit_bbox) match!) from Stage3-v3a
    reuse_map = {}
    v3_in = V3_DIR / "stage3_v3_inputs"
    v3_out = V3_DIR / "out_stage3_v3a_ep04"
    for pid in pids:
        cf_old = v3_in / pid / "qwen_input/conditions.json"
        if cf_old.exists():
            for c in json.loads(cf_old.read_text()):
                for rp in (
                    v3_out / "raw_256" / pid / f"{c['cell_id']}.png",
                    v3_out / "pages" / pid / "raw_256" / f"{c['cell_id']}.png",
                ):
                    if rp.exists():
                        reuse_map[(pid, c["prompt"], tuple(c["glyph_bbox"]), tuple(c["edit_bbox"]))] = rp
                        break

    MODEL_DIR = Path("/root/models/Qwen-Image-2.1-Turbo")
    TE_DIR = Path("/root/models/Qwen3-VL-NoViT")

    def _gen_qwen256(crops_list: list[Path], prompts_list: list[str], seed: int) -> list[Image.Image]:
        prefix_hs, ipm_prefix, suf_hs_list, _ = rq.encode_novit_suffixes(prompts_list, TE_DIR, device)
        torch.cuda.empty_cache()
        cond_all, lh, lw, _ = rq.vae_encode_all(crops_list, MODEL_DIR, device)
        out_all, _ = rq.dit_denoise_all(
            cond_all, lh, lw, prefix_hs, ipm_prefix, suf_hs_list,
            MODEL_DIR, lora_path, 32.0, device, dit_bs=16, seed=seed,
        )
        del cond_all, suf_hs_list
        torch.cuda.empty_cache()
        imgs_out, _ = rq.vae_decode_all(out_all, lh, lw, MODEL_DIR, device)
        del out_all
        torch.cuda.empty_cache()
        return imgs_out

    run_keys, run_prompts, run_crops = [], [], []
    reused_paths = {}
    for b in bundles:
        pid = b["page_id"]
        for s, cp, pr in zip(b["slots"], b["crop_paths"], b["prompts"], strict=True):
            sig = (pid, pr, tuple(s["target_bbox"]), tuple(s["edit_bbox"]))
            if sig in reuse_map:
                reused_paths[(pid, s["cell_id"])] = reuse_map[sig]
            else:
                run_keys.append((pid, s["cell_id"]))
                run_prompts.append(pr)
                run_crops.append(cp)

    print(f"[Stage4 {policy_name}] Total slots={len(reused_paths)+len(run_keys)} | reused={len(reused_paths)} | delta_gen={len(run_keys)}", flush=True)

    # Generate delta crops via Qwen-Image 256^2 BF16 NoViT
    gen_imgs = {}
    if run_keys:
        t_g0 = time.perf_counter()
        gen_list = _gen_qwen256(run_crops, run_prompts, seed=42)
        for k, im in zip(run_keys, gen_list, strict=True):
            gen_imgs[k] = im
        print(f"[Stage4 {policy_name}] Generated {len(run_keys)} delta crops in {time.perf_counter()-t_g0:.1f}s", flush=True)

    # Composite v4a pages
    (out_gen / "pages").mkdir(parents=True, exist_ok=True)
    (out_gen / "raw_256").mkdir(parents=True, exist_ok=True)
    for b in bundles:
        pid = b["page_id"]
        raw_dir = out_gen / "raw_256" / pid
        raw_dir.mkdir(parents=True, exist_ok=True)
        restored_pil = []
        for s in b["slots"]:
            k = (pid, s["cell_id"])
            im = gen_imgs[k] if k in gen_imgs else Image.open(reused_paths[k]).convert("RGB")
            im.save(raw_dir / f"{s['cell_id']}.png")
            restored_pil.append(im)
        p_out = out_gen / "pages" / pid
        p_out.mkdir(parents=True, exist_ok=True)
        out_box, out_nb = composite_outputs(b["raw_gray"], b["slots"], b["crops_info"], restored_pil)
        Image.fromarray(out_box, mode="L").save(p_out / "box_blend.png")
        Image.fromarray(out_nb, mode="L").save(p_out / "nb_blend.png")

    # Official unchanged hsr50_score.py evaluation for v4a
    sc_v4a = rq.score_pages(bundles, out_gen)
    print(
        f"=== [Stage3-v4a {policy_name}] damaged={sc_v4a['ocr']['damaged']['nb_blend_pct']:.2f}% "
        f"(L={sc_v4a['ocr']['light']['nb_blend_pct']:.2f}% M={sc_v4a['ocr']['medium']['nb_blend_pct']:.2f}% "
        f"S={sc_v4a['ocr']['severe']['nb_blend_pct']:.2f}%) | intact={sc_v4a['ocr']['intact']['nb_blend_pct']:.2f}% "
        f"all={sc_v4a['ocr']['all']['nb_blend_pct']:.2f}% ===",
        flush=True,
    )
    res = {"v4a": sc_v4a}

    if run_gate3_retry:
        # Gate 3: Zero-Leak Closed-Loop Severe Self-Check 2-Seed Retry
        rm = ResidentRegModel(str(AUTO / "dist/reg_model"), str(AUTO / "ckpt/dic_31524.txt"), gpu_index=gpu_gen)
        retry_items = []
        try:
            rm.start()
            for bi, b in enumerate(bundles):
                pid = b["page_id"]
                im_nb = np.asarray(Image.open(out_gen / "pages" / pid / "nb_blend.png").convert("L"), dtype=np.uint8)
                h, w = im_nb.shape
                cand_idxs = [si for si, s in enumerate(b["slots"]) if s["damage_bin"] == "severe" or s["c4_prob"] >= 0.90]
                if not cand_idxs:
                    continue
                crops = []
                for si in cand_idxs:
                    x, y, u, v = [int(round(val)) for val in b["slots"][si]["target_bbox"]]
                    x, y, u, v = max(0, x), max(0, y), min(w, u), min(h, v)
                    crops.append(255 - im_nb[y:v, x:u])
                chars, probs = rm.recognize_crops(crops, bs=32)
                for si, c_top, p_top in zip(cand_idxs, chars, probs, strict=True):
                    s = b["slots"][si]
                    tgt = s["char"]
                    if not _trad_eq(c_top[0], tgt):
                        p_tgt = max((float(tp) for tc, tp in zip(c_top, p_top) if _trad_eq(tc, tgt)), default=0.0)
                        retry_items.append({
                            "bi": bi, "si": si, "pid": pid, "cid": s["cell_id"],
                            "tgt": tgt, "orig_p_tgt": p_tgt,
                            "crop_path": b["crop_paths"][si], "prompt": b["prompts"][si],
                        })
        finally:
            rm.cleanup()

        print(f"[Gate 3 {policy_name}] Triggered {len(retry_items)} severe/high-dmg self-check retries...", flush=True)
        upgraded = {}
        if retry_items:
            r_prompts = [r["prompt"] for r in retry_items]
            r_crops = [r["crop_path"] for r in retry_items]
            prefix_hs, ipm_prefix, suf_hs_list, _ = rq.encode_novit_suffixes(r_prompts, TE_DIR, device)
            torch.cuda.empty_cache()
            cond_all, lh, lw, _ = rq.vae_encode_all(r_crops, MODEL_DIR, device)
            cand_seeds = {}
            for sd in (101, 202):
                out_all, _ = rq.dit_denoise_all(
                    cond_all, lh, lw, prefix_hs, ipm_prefix, suf_hs_list,
                    MODEL_DIR, lora_path, 32.0, device, dit_bs=16, seed=sd,
                )
                cand_seeds[sd], _ = rq.vae_decode_all(out_all, lh, lw, MODEL_DIR, device)
                del out_all
                torch.cuda.empty_cache()
            del cond_all, suf_hs_list
            torch.cuda.empty_cache()

            rm = ResidentRegModel(str(AUTO / "dist/reg_model"), str(AUTO / "ckpt/dic_31524.txt"), gpu_index=gpu_gen)
            try:
                rm.start()
                for sd in (101, 202):
                    eval_crops = []
                    for ri, im_256 in zip(retry_items, cand_seeds[sd], strict=True):
                        b = bundles[ri["bi"]]
                        ci = b["crops_info"][ri["si"]]
                        side = ci[4]
                        im_s = im_256.convert("L").resize((side, side), Image.BICUBIC)
                        gx1, gy1, gx2, gy2 = ci[0], ci[1], ci[2], ci[3]
                        bx1, by1, bx2, by2 = [int(round(val)) for val in b["slots"][ri["si"]]["target_bbox"]]
                        lx1, ly1 = max(0, bx1 - gx1), max(0, by1 - gy1)
                        lx2, ly2 = min(side, bx2 - gx1), min(side, by2 - gy1)
                        eval_crops.append(255 - np.asarray(im_s, dtype=np.uint8)[ly1:ly2, lx1:lx2])
                    chars, probs = rm.recognize_crops(eval_crops, bs=32)
                    for ri, im_256, c_top, p_top in zip(retry_items, cand_seeds[sd], chars, probs, strict=True):
                        tgt = ri["tgt"]
                        p_tgt = max((float(tp) for tc, tp in zip(c_top, p_top) if _trad_eq(tc, tgt)), default=0.0)
                        top1_ok = _trad_eq(c_top[0], tgt)
                        k = (ri["pid"], ri["cid"])
                        prev_sc = upgraded[k][0] if k in upgraded else (0, ri["orig_p_tgt"])
                        cur_sc = (1 if top1_ok else 0, p_tgt)
                        if cur_sc > prev_sc and (top1_ok or p_tgt >= ri["orig_p_tgt"] + 0.15):
                            upgraded[k] = (cur_sc, im_256)
            finally:
                rm.cleanup()

        print(f"[Gate 3 {policy_name}] Upgraded {len(upgraded)} / {len(retry_items)} slots!", flush=True)
        (out_retry / "pages").mkdir(parents=True, exist_ok=True)
        for b in bundles:
            pid = b["page_id"]
            restored_pil = []
            for s in b["slots"]:
                k = (pid, s["cell_id"])
                if k in upgraded:
                    im = upgraded[k][1]
                else:
                    im = Image.open(out_gen / "raw_256" / pid / f"{s['cell_id']}.png").convert("RGB")
                restored_pil.append(im)
            p_out = out_retry / "pages" / pid
            p_out.mkdir(parents=True, exist_ok=True)
            out_box, out_nb = composite_outputs(b["raw_gray"], b["slots"], b["crops_info"], restored_pil)
            Image.fromarray(out_box, mode="L").save(p_out / "box_blend.png")
            Image.fromarray(out_nb, mode="L").save(p_out / "nb_blend.png")

        sc_v4b = rq.score_pages(bundles, out_retry)
        print(
            f"=== [Stage3-v4b Retry {policy_name}] damaged={sc_v4b['ocr']['damaged']['nb_blend_pct']:.2f}% "
            f"(L={sc_v4b['ocr']['light']['nb_blend_pct']:.2f}% M={sc_v4b['ocr']['medium']['nb_blend_pct']:.2f}% "
            f"S={sc_v4b['ocr']['severe']['nb_blend_pct']:.2f}%) | intact={sc_v4b['ocr']['intact']['nb_blend_pct']:.2f}% "
            f"all={sc_v4b['ocr']['all']['nb_blend_pct']:.2f}% ===",
            flush=True,
        )
        res["v4b_retry"] = sc_v4b
        res["n_retried"] = len(retry_items)
        res["n_upgraded"] = len(upgraded)

    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["frontend", "full"], default="frontend")
    ap.add_argument("--policy", type=str, default="page_strict_ge2")
    ap.add_argument("--gpu-front", type=int, default=1)
    ap.add_argument("--gpu-gen", type=int, default=0)
    ap.add_argument("--lora", type=Path, default=LORA_256)
    args = ap.parse_args()

    fe_summary, fe_state = run_frontend(args.preds_json, args.out_dir, gpu_front=args.gpu_front)
    if args.mode == "full":
        s4 = run_stage4_qwen256(fe_state, args.policy, args.out_dir, lora_path=args.lora, gpu_gen=args.gpu_gen)
        fe_summary["stage4"] = s4
        (args.out_dir / "full_summary.json").write_text(json.dumps(fe_summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
