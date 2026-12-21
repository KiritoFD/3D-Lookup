"""Uncertainty-triggered lookup ablation (no-search setting).

Uncertain set (deployable trigger, NO GT used for selection):
  body cells whose Q27H column-read consensus has conf < 0.65 OR status != intact
  OR visual char is None (and GT exists, for scoring only).
Lookup arms per uncertain cell:
  L1 production _read_cell crop re-read (Q27)
  L2 zoom_region_view 2-panel (raw+mild, green box) re-read (Q27)
  L3 production _verify_cell_with_candidates (Q27)
Measure subset accuracy before (consensus vis) vs after each lookup, flips correct/corrupt.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

sys.path.insert(0, "/root/Test")
sys.path.insert(0, "/root/bagel_exp/qimg-pkgs")
from benchmarks.stele_joint_eval.agent_grid_tools import zoom_region_view  # noqa: E402
from benchmarks.stele_joint_eval.agent_v5_core import update_visual_consensus  # noqa: E402
from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8  # noqa: E402
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import _add_observation, _read_cell, _read_column_half, _verify_cell_with_candidates  # noqa: E402
from bench_frontend_vlm import chat_text, Q27_EP, Q27_MD  # noqa: E402

CJK_RE = __import__("re").compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


class Recorder:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, row: dict) -> None:
        row["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False)[:420], flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-file", default="/root/bagel_exp/gt_corrected.json")
    ap.add_argument("--out-dir", default="/root/bagel_exp/lookup")
    ap.add_argument("--max-per-page", type=int, default=40)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out_dir / "results.jsonl")
    gt_all = json.loads(Path(args.gt_file).read_text(encoding="utf-8"))["pages"]

    pages = {
        "FS159": "/root/Test/UniHIR/examples/FS_12_159_2.jpg",
        "FS138": "/root/Test/UniHIR/examples/FS_12_138_2.jpg",
    }
    for page_id, img_path in pages.items():
        img = Image.open(img_path).convert("RGB")
        gt_by_cell = gt_all[page_id]["gt"]
        grid = locate_grid_v8(img_path, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        cells = copy.deepcopy(grid["cells"])
        by_col: dict[int, list[dict]] = {}
        for c in cells:
            by_col.setdefault(int(c["column"]), []).append(c)

        def _half(col_id, rs, re_):
            c_list = sorted(by_col[col_id], key=lambda x: int(x["row"]))
            return col_id, rs, _read_column_half(Q27_EP, Q27_MD, img, c_list, rs, re_, tool="edge", api_key="")

        jobs = []
        for col_id in sorted(by_col):
            if not (2 <= col_id <= 28):
                continue
            n = len(by_col[col_id])
            mid = (n + 1) // 2
            for rs, re_ in [(1, mid), (mid + 1, n)]:
                if rs <= re_:
                    jobs.append((col_id, rs, re_))
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(_half, c, rs, re_): (c, rs, re_) for c, rs, re_ in jobs}
            for fut in as_completed(futs):
                col_id, rs, rows = fut.result()
                by_r = {int(r["row"]): r for r in rows if isinstance(r, dict)}
                for c in by_col[col_id]:
                    if rs <= int(c["row"]) <= re_ and int(c["row"]) in by_r:
                        _add_observation(c, f"col{col_id:02d}_r{c['row']:02d}", "column_read", by_r[int(c["row"])])
        update_visual_consensus(cells)
        by_id = {c["cell_id"]: c for c in cells}

        uncertain = []
        for cid, gt in gt_by_cell.items():
            if not gt:
                continue
            c = by_id.get(cid)
            if c is None:
                continue
            conf = float(c.get("visual_conf") or 0)
            st = c.get("visual_status") or ""
            if (not c.get("visual_char")) or st != "intact" or conf < 0.65:
                uncertain.append((conf, cid, c))
        uncertain.sort(key=lambda t: t[0])
        uncertain = uncertain[:args.max_per_page]
        base_ok = sum(1 for _, cid, c in uncertain if (c.get("visual_char") or "") == gt_by_cell[cid])
        print(f"{page_id}: uncertain={len(uncertain)} baseline_correct={base_ok}", flush=True)

        def lookup_L1(c):
            return _read_cell(Q27_EP, Q27_MD, img, c, "adaptive", "", 0.12)

        def lookup_L2(c):
            zi, _ = zoom_region_view(img, c["bbox_px"], zoom=3.0, pad_ratio=0.45,
                                     show_box=True, autocontrast_cutoff=0.2, label=c["cell_id"])
            prompt = (
                "这是单个碑帖字格的局部放大图（左未遮挡原图，右温和增强带绿框），目标字位于中央。"
                "请只根据框内实际可见笔画判断中央的字，尽量保留碑面原繁体/异体字形；完全无可见笔画填 null。"
                '严格只输出单个JSON对象：{"char":"可见字或null","status":"intact|partial|erased","conf":0到1}'
            )
            txt = chat_text(Q27_EP, Q27_MD, "", prompt, zi, max_tokens=300)
            s, e = txt.find("{"), txt.rfind("}")
            if s < 0 or e <= s:
                raise ValueError(f"no JSON: {txt[:120]!r}")
            return json.loads(txt[s:e + 1])

        def lookup_L3(c):
            return _verify_cell_with_candidates(Q27_EP, Q27_MD, img, c, "adaptive", "", 0.12)

        for arm_name, fn in [("L1_readcell", lookup_L1), ("L2_zoom2panel", lookup_L2), ("L3_verify_candidates", lookup_L3)]:
            def _run(item):
                _, cid, c = item
                try:
                    raw = fn(c)
                    ch = raw.get("char") if isinstance(raw, dict) else None
                    if isinstance(ch, str) and len(ch.strip()) == 1 and ch not in ("□", "?", "null"):
                        return cid, ch.strip(), None
                    return cid, (c.get("visual_char") or ""), None
                except Exception as exc:
                    return cid, (c.get("visual_char") or ""), f"{type(exc).__name__}: {exc}"

            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = {ex.submit(_run, it): it[1] for it in uncertain}
                results = {}
                for fut in as_completed(futs):
                    cid, pred, err = fut.result()
                    results[cid] = (pred, err)
            ok = sum(1 for _, cid, _c in uncertain if results.get(cid, ("",))[0] == gt_by_cell[cid])
            flips_fix = sum(1 for _, cid, c in uncertain
                            if (c.get("visual_char") or "") != gt_by_cell[cid] and results.get(cid, ("",))[0] == gt_by_cell[cid])
            flips_corrupt = sum(1 for _, cid, c in uncertain
                                if (c.get("visual_char") or "") == gt_by_cell[cid] and results.get(cid, ("",))[0] != gt_by_cell[cid])
            rec.add({"task": "lookup_uncertain", "page": page_id, "arm": arm_name,
                     "n_uncertain": len(uncertain), "baseline_correct": base_ok,
                     "lookup_correct": ok, "flips_fix": flips_fix, "flips_corrupt": flips_corrupt,
                     "results": {cid: results[cid][0] for _, cid, _ in uncertain}})
    print("DONE lookup ->", out_dir / "results.jsonl", flush=True)


if __name__ == "__main__":
    main()
