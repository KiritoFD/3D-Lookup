"""Reading-granularity test with ONE backend (Qwen27): per-cell vs half-column
vs whole-column vs whole-page. Same corrected GT + scoring (exact sequence acc
for column/page arms; per-cell exact for cell arm). No search/alignment anywhere.
"""
from __future__ import annotations

import difflib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, "/root/Test")
sys.path.insert(0, "/root/bagel_exp")
from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8  # noqa: E402
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import _column_half_image, _read_column_half  # noqa: E402
from bench_frontend_vlm import chat_text, padded_crop, plain_strip, Q27_EP, Q27_MD  # noqa: E402

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


class Recorder:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, row: dict) -> None:
        row["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False)[:420], flush=True)


def seq_acc(pred: str, truth: str) -> tuple[int, int]:
    if not truth:
        return 0, 0
    sm = difflib.SequenceMatcher(a=truth, b=pred, autojunk=False)
    return sum(m.size for m in sm.get_matching_blocks() if m.size), len(truth)


def main() -> None:
    gt_all = json.loads(Path("/root/bagel_exp/gt_corrected.json").read_text(encoding="utf-8"))["pages"]
    out_dir = Path("/root/bagel_exp/granularity")
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out_dir / "results.jsonl")
    pages = {
        "FS159": "/root/Test/UniHIR/examples/FS_12_159_2.jpg",
        "FS138": "/root/Test/UniHIR/examples/FS_12_138_2.jpg",
    }
    CELL_PROMPT = (
        "这是单个碑帖字格的高清裁剪（已增强对比度），目标字位于中央。请只根据图像中实际可见的笔画判断中央字格，不要根据上下文补字，不要猜测缺失笔画。\n"
        "char 只填你能从可见笔画直接认出的字，并尽量保留碑面原繁体/异体字形；完全无可见笔画时填 null。"
        '严格只输出单个JSON对象，不要解释：{"char":"可见字或null","status":"intact|partial|erased","conf":0到1}'
    )
    for page_id, img_path in pages.items():
        img = Image.open(img_path).convert("RGB")
        gt_by_cell = gt_all[page_id]["gt"]
        grid = locate_grid_v8(img_path, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        cells = [c for c in grid["cells"] if 2 <= int(c["column"]) <= 28]
        gt_cells = [c for c in cells if gt_by_cell.get(c["cell_id"])]
        gt_seq = "".join(gt_by_cell[c["cell_id"]] for c in sorted(gt_cells, key=lambda c: (int(c["column"]), int(c["row"]))))
        print(f"{page_id}: gt_cells={len(gt_cells)}", flush=True)

        # G1 per-cell reads (production _read_cell prompt via chat_json-equivalent parse)
        def _cell_read(c):
            crop = padded_crop(img, c["bbox_px"])
            txt = chat_text(Q27_EP, Q27_MD, "", CELL_PROMPT, crop, max_tokens=200)
            s, e = txt.find("{"), txt.rfind("}")
            ch = None
            if s >= 0 and e > s:
                try:
                    obj = json.loads(txt[s:e + 1])
                    v = obj.get("char")
                    if isinstance(v, str) and len(v.strip()) == 1 and v.strip() not in ("□", "?", "null"):
                        ch = v.strip()
                except Exception:
                    pass
            if ch is None:
                m = CJK_RE.search(txt or "")
                ch = m.group(0) if m else ""
            return c["cell_id"], ch

        t0 = time.perf_counter()
        pred_by_cell = {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(_cell_read, c): c["cell_id"] for c in gt_cells}
            for fut in as_completed(futs):
                try:
                    cid, ch = fut.result()
                    pred_by_cell[cid] = ch
                except Exception as exc:
                    pred_by_cell[futs[fut]] = ""
                    print(f"cell read fail {futs[fut]}: {exc}", flush=True)
        ok1 = sum(1 for c in gt_cells if pred_by_cell.get(c["cell_id"], "") == gt_by_cell[c["cell_id"]])
        rec.add({"task": "granularity", "page": page_id, "arm": "G1_percell", "correct": ok1,
                 "total": len(gt_cells), "acc": round(ok1 / max(1, len(gt_cells)), 4),
                 "wall_s": round(time.perf_counter() - t0, 2)})

        # G3 whole-column plain (Q27 with plain strip + production plain prompt, JSON text)
        by_col: dict[int, list[dict]] = {}
        for c in cells:
            by_col.setdefault(int(c["column"]), []).append(c)
        plain_prompt_tmpl = (
            "这是古籍碑刻拓片单列竖排图（左原图，右增强图）。"
            "请严格只依据图中可见笔画从上到下转写繁体单字（共约 {n} 个字格，看不清或空白填 □），严禁背诵或编造。"
            '严格只输出单个JSON对象：{{"text":"..."}}'
        )

        def _whole_col(col_id):
            c_list = sorted(by_col[col_id], key=lambda x: int(x["row"]))
            strip = plain_strip(img, c_list)
            txt = chat_text(Q27_EP, Q27_MD, "", plain_prompt_tmpl.format(n=len(c_list)), strip, max_tokens=300)
            s, e = txt.find("{"), txt.rfind("}")
            pred = txt
            if s >= 0 and e > s:
                try:
                    pred = str(json.loads(txt[s:e + 1]).get("text") or "")
                except Exception:
                    pass
            pred = "".join(ch for ch in pred if ch not in " \t\r\n□?口")
            truth = "".join(gt_by_cell.get(c["cell_id"], "") for c in c_list)
            return col_id, seq_acc(pred, truth), pred, truth

        t0 = time.perf_counter()
        ok3, tot3 = 0, 0
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(_whole_col, cid): cid for cid in sorted(by_col)}
            for fut in as_completed(futs):
                try:
                    _cid, (o, t), _p, _tr = fut.result()
                    ok3 += o; tot3 += t
                except Exception as exc:
                    print(f"whole-col fail {futs[fut]}: {exc}", flush=True)
        rec.add({"task": "granularity", "page": page_id, "arm": "G3_wholecol_Q27",
                 "correct": ok3, "total": tot3, "acc": round(ok3 / max(1, tot3), 4),
                 "wall_s": round(time.perf_counter() - t0, 2)})

        # G4 whole-page transcription (single call)
        t0 = time.perf_counter()
        try:
            txt = chat_text(Q27_EP, Q27_MD, "",
                            "请把这页竖排繁体碑刻拓片的全部文字按从右到左、从上到下的阅读顺序转写出来，只输出转写结果，不要解释：",
                            img, max_tokens=1500)
            pred4 = "".join(CJK_RE.findall(txt or ""))
            err4 = None
        except Exception as exc:
            pred4, err4 = "", f"{type(exc).__name__}: {exc}"
        ok4, tot4 = seq_acc(pred4, gt_seq)
        rec.add({"task": "granularity", "page": page_id, "arm": "G4_wholepage_Q27",
                 "correct": ok4, "total": tot4, "acc": round(ok4 / max(1, tot4), 4),
                 "wall_s": round(time.perf_counter() - t0, 2), "error": err4, "pred_len": len(pred4)})
    print("DONE granularity ->", out_dir / "results.jsonl", flush=True)


if __name__ == "__main__":
    main()
