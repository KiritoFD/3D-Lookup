"""Two-column-at-once reading granularity (Q27 + Q4), corrected GT.

Presentation: adjacent column pair crop (raw | autocontrast, x2 upscale) — same
plain-strip style as production whole-column, but the pair is read in one call
in reading order (right column first, then left). Pairs are non-overlapping
(C02+C03, C04+C05, ..., C26+C27) plus C28 single whole-column.
Scoring: per-pair sequence accuracy (difflib) aggregated = whole-image ACC contribution.
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, "/root/Test")
sys.path.insert(0, "/root/bagel_exp")
from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8  # noqa: E402
from bench_frontend_vlm import chat_text, Q4_EP, Q4_MD, Q27_EP, Q27_MD  # noqa: E402
from benchmarks.stele_joint_eval.edge_agent_v9 import extract_json_tolerant  # noqa: E402

KEY = Path("/root/Test/demo/restore_demo/.qwen4.key").read_text().strip() if Path("/root/Test/demo/restore_demo/.qwen4.key").exists() else ""


class Recorder:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, row: dict) -> None:
        row["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False)[:420], flush=True)


def pair_strip(img: Image.Image, cells_pair: list[dict]) -> Image.Image:
    w, h = img.size
    x0 = max(0, min(c["bbox_px"][0] for c in cells_pair) - 12)
    x1 = min(w, max(c["bbox_px"][2] for c in cells_pair) + 12)
    y0 = max(0, min(c["bbox_px"][1] for c in cells_pair) - 8)
    y1 = min(h, max(c["bbox_px"][3] for c in cells_pair) + 8)
    raw = img.crop((x0, y0, x1, y1)).convert("RGB")
    enh = ImageOps.autocontrast(raw.convert("L"), cutoff=1).convert("RGB")
    sw, sh = raw.size
    canvas = Image.new("RGB", (sw * 2 + 8, sh), (24, 24, 24))
    canvas.paste(raw, (0, 0))
    canvas.paste(enh, (sw + 8, 0))
    return canvas.resize((canvas.width * 2, canvas.height * 2), Image.Resampling.LANCZOS)


def seq_acc(pred: str, truth: str):
    if not truth:
        return 0, 0
    sm = difflib.SequenceMatcher(a=truth, b=pred, autojunk=False)
    return sum(m.size for m in sm.get_matching_blocks() if m.size), len(truth)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/root/bagel_exp/twocol")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out_dir / "results.jsonl")
    gt_all = json.loads(Path("/root/bagel_exp/gt_corrected.json").read_text(encoding="utf-8"))["pages"]

    pages = {
        "FS159": "/root/Test/UniHIR/examples/FS_12_159_2.jpg",
        "FS138": "/root/Test/UniHIR/examples/FS_12_138_2.jpg",
    }
    backends = {
        "Q27": (Q27_EP, Q27_MD, ""),
        "Q4": (Q4_EP, Q4_MD, KEY),
    }
    for page_id, img_path in pages.items():
        img = Image.open(img_path).convert("RGB")
        gt_by_cell = gt_all[page_id]["gt"]
        grid = locate_grid_v8(img_path, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        by_col: dict[int, list[dict]] = {}
        for c in grid["cells"]:
            by_col.setdefault(int(c["column"]), []).append(c)
        for v in by_col.values():
            v.sort(key=lambda c: int(c["row"]))
        pairs = [(c, c + 1) for c in range(2, 28, 2)]  # (2,3)...(26,27)
        units = [(pa, pb) for pa, pb in pairs] + [(28, None)]

        for var, (ep, md, key) in backends.items():
            def _run(unit):
                ca, cb = unit
                cols = [ca] if cb is None else [ca, cb]
                cells_pair = [c for col in cols for c in by_col[col]]
                strip = pair_strip(img, cells_pair)
                n = len(cells_pair)
                if cb is None:
                    prompt = (
                        "这是古籍碑刻拓片单列竖排图（左原图，右增强图）。"
                        f"请严格只依据图中可见笔画从上到下转写繁体单字（共约 {n} 个字格，看不清或空白填 □），严禁背诵或编造。"
                        '严格只输出单个JSON对象：{"text":"..."}'
                    )
                else:
                    prompt = (
                        "这是古籍碑刻拓片相邻两列竖排图（左原图，右增强图）。"
                        f"请严格只依据图中可见笔画按阅读顺序转写繁体单字：先转写右列从上到下，再转写左列从上到下（共约 {n} 个字格，看不清或空白填 □），严禁背诵或编造。"
                        '严格只输出单个JSON对象：{"text":"..."}'
                    )
                txt = chat_text(ep, md, key, prompt, strip, max_tokens=400)
                obj = extract_json_tolerant(txt) or {}
                pred = str(obj.get("text") or txt)
                pred = "".join(ch for ch in pred if ch not in " \t\r\n□?口")
                truth = "".join(gt_by_cell.get(c["cell_id"], "") for col in cols for c in sorted(by_col[col], key=lambda x: int(x["row"])))
                ok, tot = seq_acc(pred, truth)
                return unit, ok, tot, pred, truth

            t0 = time.perf_counter()
            ok_all, tot_all = 0, 0
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = {ex.submit(_run, u): u for u in units}
                for fut in as_completed(futs):
                    try:
                        unit, ok, tot, pred, truth = fut.result()
                        ok_all += ok; tot_all += tot
                        rec.add({"task": "twocol", "page": page_id, "variant": var, "unit": str(unit),
                                 "correct": ok, "total": tot, "pred": pred[:60], "truth": truth[:60]})
                    except Exception as exc:
                        print(f"twocol fail {futs[fut]}: {exc}", flush=True)
            rec.add({"task": "twocol_agg", "page": page_id, "variant": var,
                     "correct": ok_all, "total": tot_all, "acc": round(ok_all / max(1, tot_all), 4),
                     "wall_s": round(time.perf_counter() - t0, 2)})
    print("DONE twocol ->", out_dir / "results.jsonl", flush=True)


if __name__ == "__main__":
    main()
