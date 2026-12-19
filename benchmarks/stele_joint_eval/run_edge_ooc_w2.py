"""Wave 2: Role-gated, zero-poisoning, clean-strip OOC reasoning (S6_role_gated_clean)
across both distinct steles (FS138/USER_IMG juan 6 & FS159 juan 9).

Fixes all 3 failure modes uncovered in Wave 1:
  1. Removes misleading gradient-boxed overlays over chalky stone speckles (uses clean 2x raw+enhanced strip).
  2. Two-step Role Gate: classify column role ('title' vs 'colophon' vs 'margin') BLIND first.
     - Injects doc_title + inferred real 卷第X (NO translator snippet!) ONLY into 'title' columns.
     - NEVER injects sutra text into 'colophon' columns (eliminates context poisoning!).
  3. Structured 3-tier evidence output ('ooc_ocr_confirmed' / 'ooc_history_constrained' / 'ooc_speculative_guess')
     with Top-K candidates per uncertain glyph.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.edge_ooc_reasoner import infer_doc_juan_context  # noqa: E402
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import chat_json  # noqa: E402


def _clean_col_strip(img: Image.Image, col_cells: list[dict[str, Any]], pad_x: int = 16) -> Image.Image:
    w, h = img.size
    x0 = max(0, min(c["bbox_px"][0] for c in col_cells) - pad_x)
    x1 = min(w, max(c["bbox_px"][2] for c in col_cells) + pad_x)
    y0 = max(0, min(c["bbox_px"][1] for c in col_cells) - 8)
    y1 = min(h, max(c["bbox_px"][3] for c in col_cells) + 8)
    raw = img.crop((x0, y0, x1, y1)).convert("RGB")
    enh = ImageOps.autocontrast(raw.convert("L"), cutoff=1).convert("RGB")
    sw, sh = raw.size
    canvas = Image.new("RGB", (sw * 2 + 12, sh), (24, 24, 24))
    canvas.paste(raw, (0, 0))
    canvas.paste(enh, (sw + 12, 0))
    return canvas.resize((canvas.width * 2, canvas.height * 2), Image.Resampling.LANCZOS)


def _step_a_blind_role_and_groups(endpoint: str, model: str, strip: Image.Image) -> dict[str, Any]:
    prompt = (
        "这是古籍碑刻拓片最边缘的一整列竖排图（左为原图，右为对比增强图，无框线干扰）。\n"
        "请完成两件事：\n"
        "1. 判断该列角色 `role`：`title`（经题/卷号/叶号）| `colophon`（施主落款/官职/纪年）| `margin`（空白/杂噪）。\n"
        "2. 从上到下识别该列中**每一段真实刻字**（跳过大块空白或纯白噪点！），"
        "给出每段大约有几个字 `count`、能看清的字（模糊处用 `□` 占位）。\n"
        '严格只输出单个JSON对象：{"role":"title|colophon|margin","groups":[{"text":"可见字或□","count":0,"notes":"简述"}],"conf":0.0}'
    )
    return chat_json(endpoint, model, prompt, strip, max_tokens=600)


def _step_b_title_reason(endpoint: str, model: str, strip: Image.Image, blind: dict[str, Any], juan_ctx: dict[str, Any]) -> dict[str, Any]:
    title = juan_ctx.get("title") or "未知"
    juan_label = juan_ctx.get("juan_label") or "未知"
    chars_in = juan_ctx.get("chars_into_juan")
    blind_groups = json.dumps(blind.get("groups") or [], ensure_ascii=False)
    prompt = (
        "这是古籍碑刻的**经题/卷号/叶号列**（左原图，右增强图）。\n"
        f"【盲识初读】：{blind_groups}\n"
        "【正文匹配锚点（仅经名与卷号，非译者信息）】：\n"
        f"- 经名：《{title}》\n"
        f"- 正文真实卷号：**{juan_label}**（当前页大致位于该卷第 {chars_in} 字附近）\n\n"
        "请结合**图中真实可见笔画与字间距/字数**以及上方**经名+真实卷号**，"
        "按从上到下的文字段恢复繁体结果；若末尾有叶号或千字文编号（如「二」「器」），"
        "务必严格保留图中真实刻字，**不要删除或编造额外字**。\n"
        "为每个字标注 `tier`：`ooc_ocr_confirmed`（笔画清晰）| `ooc_history_constrained`（由卷号/经名唯一锁死）| `ooc_speculative_guess`（候选不唯一，给 `top_k`）。\n"
        '严格只输出单个JSON对象：{"groups":[{"text":"...","chars":[{"ch":"字","tier":"...","top_k":[],"reason":"..."}]}],"summary":"简要说明"}'
    )
    return chat_json(endpoint, model, prompt, strip, max_tokens=1000)


def _step_c_colophon_reason(endpoint: str, model: str, strip: Image.Image, blind: dict[str, Any]) -> dict[str, Any]:
    blind_groups = json.dumps(blind.get("groups") or [], ensure_ascii=False)
    prompt = (
        "这是古籍碑刻的**施主落款/纪年列**（左原图，右增强图；**不提供经文内容，请只专注落款**）。\n"
        f"【盲识初读】：{blind_groups}\n\n"
        "请结合**图中真实可见笔画、小字紧凑间距与每段真实字数**，以及**中国古代刻经（唐/辽/金/宋）常见施主官职与年号体例**：\n"
        "1. 严格按每段真实有刻字的位置恢复（**严禁在空白石面编造姓名/亲属关系**！）。\n"
        "2. 若某个字能由常见官职/年号模板高度锁定（如「別駕」），标 `ooc_history_constrained`。\n"
        "3. 若某个字存在多个历史等价候选（如具体纪年数字 `元/二/三/...`），标 `ooc_speculative_guess` 并给出 `top_k`。\n"
        "4. 若看不出任何刻字痕的空白位置，忽略或标 `null`。\n"
        '严格只输出单个JSON对象：{"groups":[{"text":"...","chars":[{"ch":"字或null","tier":"ooc_ocr_confirmed|ooc_history_constrained|ooc_speculative_guess","top_k":[],"reason":"..."}]}],"summary":"简要说明"}'
    )
    return chat_json(endpoint, model, prompt, strip, max_tokens=1200)


def _flatten_text(res: dict[str, Any]) -> str:
    parts = []
    for g in (res.get("groups") or []):
        if isinstance(g, dict) and g.get("text"):
            parts.append(str(g["text"]))
    return " ".join(parts)


def main() -> None:
    chunks = Path("/root/eval_work/results/qwen38_27b/_merged_chunks.jsonl")
    out_dir = Path("/root/Test/results/user_infer_gpu3_20261219/edge_ooc_rollout_w2")
    out_dir.mkdir(parents=True, exist_ok=True)
    endpoint = "http://127.0.0.1:8004/v1"
    model = "/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf"

    targets = [
        ("FS138_USER", "/root/Test/results/user_infer_gpu3_20261219/input.png", "/root/Test/results/user_infer_gpu3_20261219/agent_v5_ooc/ledger.json", [1, 29]),
        ("FS159", "/root/Test/UniHIR/examples/FS_12_159_2.jpg", "/root/Test/results/full_pipeline_16h/agent_rollouts/fs159_wave1/fs159_U2_dgl_full/ledger.json", [1, 29]),
    ]

    doc_cache: dict[str, dict[str, Any]] = {}
    t0 = time.perf_counter()
    results = {}

    def _run_col(name: str, img_p: str, led_p: str, col: int) -> tuple[str, dict[str, Any]]:
        tc = time.perf_counter()
        img = Image.open(img_p).convert("RGB")
        led = json.loads(Path(led_p).read_text(encoding="utf-8"))
        cells = led["cells"]
        col_cells = [c for c in cells if int(c["column"]) == col]
        strip = _clean_col_strip(img, col_cells)
        al = [i for i, c in enumerate(cells) if (c.get("alignment") or {}).get("character")]
        doc_id = (cells[al[0]].get("alignment") or {}).get("document_id") if al else "guanfo287"
        anc_off = 0
        for c in cells:
            hyps = [h for h in (c.get("text_hypotheses") or []) if h.get("document_id") == doc_id and h.get("rank", 0) == 0]
            if hyps and int(hyps[0].get("document_offset", -1)) >= 0:
                anc_off = int(hyps[0]["document_offset"])
                break
        juan_ctx = infer_doc_juan_context(chunks, doc_id, anc_off, doc_cache=doc_cache)

        blind = _step_a_blind_role_and_groups(endpoint, model, strip)
        role = str(blind.get("role", "margin")) if isinstance(blind, dict) else "margin"
        blind_flat = _flatten_text(blind)
        title_str = str(juan_ctx.get("title") or "")
        # Deterministic title-anchor override: prevents VLM misrouting a sutra title to margin/colophon.
        title_overlap = sum(1 for ch in set(blind_flat) if ch != "□" and ch.strip() and ch in title_str)
        if title_overlap >= 3:
            role = "title"
        if role == "title":
            final = _step_b_title_reason(endpoint, model, strip, blind, juan_ctx)
        elif role == "colophon":
            final = _step_c_colophon_reason(endpoint, model, strip, blind)
        else:
            final = {"groups": blind.get("groups") or [], "summary": "margin/blank"}

        # Count tiers
        tier_cnt: dict[str, int] = {}
        speculative = []
        for g in (final.get("groups") or []):
            for ch in (g.get("chars") or []):
                t = str(ch.get("tier") or "untagged")
                tier_cnt[t] = tier_cnt.get(t, 0) + 1
                if t == "ooc_speculative_guess":
                    speculative.append({"ch": ch.get("ch"), "top_k": ch.get("top_k"), "reason": ch.get("reason")})

        rec = {
            "wall_s": round(time.perf_counter() - tc, 2),
            "juan_inferred": juan_ctx["juan_full"],
            "blind_role": role,
            "blind_text": _flatten_text(blind),
            "final_text": _flatten_text(final),
            "tier_counts": tier_cnt,
            "speculative": speculative,
            "blind": blind,
            "final": final,
        }
        return f"{name}_C{col:02d}", rec

    jobs = [(n, ip, lp, c) for n, ip, lp, cs in targets for c in cs]
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run_col, *j) for j in jobs]
        for fut in as_completed(futs):
            k, rec = fut.result()
            results[k] = rec
            print(
                f"DONE {k:14s} role={rec['blind_role']:8s} juan={rec['juan_inferred']} wall={rec['wall_s']:5.2f}s "
                f"| blind=[{rec['blind_text']}] -> final=[{rec['final_text']}] | tiers={rec['tier_counts']}",
                flush=True,
            )
            if rec["speculative"]:
                print(f"     speculative={rec['speculative']}", flush=True)

    payload = {"total_wall_s": round(time.perf_counter() - t0, 2), "results": results}
    (out_dir / "wave2_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WAVE2_ALL_DONE total_wall={payload['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
