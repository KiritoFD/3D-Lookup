"""Track A (A0-A5 local 2D/3D lookup) & Track B (B0-B4 retrieval) + work-queue Agent."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import time

from PIL import Image

from benchmarks.stele_joint_eval.lookup_tools import (
    img_to_b64_part,
    inspect_2d,
    inspect_3d,
    inspect_column,
    inspect_stroke,
    locate_slots,
)
from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever
from benchmarks.stele_joint_eval.run_text_eval import chat_completion
from benchmarks.stele_joint_eval.run_visual_eval import _build_query_from_ledger, _parse_json_obj, score_stele
from stele3d.retrieval import compact


def _read_column(
    endpoint: str,
    model: str,
    stele_dir: Path,
    slot_boxes: list[dict],
    rows: int,
    col_rtl: int,
    *,
    api_key: str = "",
    disable_thinking: bool = True,
) -> dict[int, dict]:
    crop, col_slots = inspect_column(stele_dir, slot_boxes, rows, col_rtl)
    sids = [s["slot_id"] for s in col_slots]
    prompt = (
        f"这是碑刻第 {col_rtl} 竖列的高清局部图（从上到下共 {len(col_slots)} 个字位，slot_id={sids[0]}..{sids[-1]}）。\n"
        "请逐字位识读并判断损伤，严格输出单个 JSON 对象：\n"
        '{"slots":[{"slot_id":0,"observed_character":"字或null","damage_type":"intact|abrasion|ink_obscured|spall|erased"}]}\n'
        "若完全不可见请填 null，不要猜测。"
    )
    raw = chat_completion(
        endpoint, model, [{"role": "user", "content": [{"type": "text", "text": prompt}, img_to_b64_part(crop)]}],
        max_tokens=768, api_key=api_key, disable_thinking=disable_thinking,
    )
    obj = _parse_json_obj(raw)
    out = {}
    for s in obj.get("slots", []):
        if isinstance(s, dict) and "slot_id" in s:
            out[int(s["slot_id"])] = s
    return out


def _read_local_slot(
    endpoint: str,
    model: str,
    stele_dir: Path,
    slot: dict,
    *,
    use_2d: bool,
    use_3d: bool,
    use_stroke: bool,
    api_key: str = "",
    disable_thinking: bool = True,
) -> dict:
    bbox = slot["bbox"]
    content: list[dict] = []
    parts_desc = []
    if use_2d:
        c2d, _ = inspect_2d(stele_dir, bbox)
        content.append(img_to_b64_part(c2d))
        parts_desc.append("局部高清2D拓片")
    if use_3d:
        for c3 in inspect_3d(stele_dir, bbox, mode="all"):
            content.append(img_to_b64_part(c3))
        parts_desc.append("局部3D深度/法线/侧光图")
    if use_stroke:
        content.append(img_to_b64_part(inspect_stroke(stele_dir, bbox)))
        parts_desc.append("局部对比度增强与刻槽边缘图")

    prompt = (
        f"请结合{'、'.join(parts_desc)}，判断字位 slot_id={slot['slot_id']} 的可见文字与损伤类型。\n"
        '严格输出 JSON：{"observed_character":"单字或null","damage_type":"intact|abrasion|ink_obscured|spall|erased","remaining_strokes":"简述残笔"}\n'
        "若完全无可见笔画，observed_character 填 null。"
    )
    content.insert(0, {"type": "text", "text": prompt})
    raw = chat_completion(
        endpoint, model, [{"role": "user", "content": content}],
        max_tokens=256, api_key=api_key, disable_thinking=disable_thinking,
    )
    obj = _parse_json_obj(raw)
    return obj if obj else {"observed_character": None, "damage_type": "erased"}


def _disambiguate_with_ret(
    endpoint: str,
    model: str,
    stele_dir: Path,
    slot: dict,
    query: str,
    ret: dict,
    use_3d: bool,
    *,
    api_key: str = "",
    disable_thinking: bool = True,
) -> tuple[str | None, str, list[str]]:
    if ret["status"] == "unique" and ret["unique_answer"]:
        return ret["unique_answer"][:1], "text_unique", ret.get("source_ids", [])
    if ret["status"] == "no_match":
        return None, "no_match", []

    content: list[dict] = [
        {
            "type": "text",
            "text": (
                f"字位 slot_id={slot['slot_id']} 上下文：{query}\n"
                f"检索状态：{ret['status']}，候选：{ret['candidates']}\n"
                + "\n".join(f"[{i+1}] 《{h['title']}》: {h['snippet']}" for i, h in enumerate(ret["hits"][:3]))
                + "\n请结合局部图像与候选文献判断该字。若完全擦除且存在多个等价候选无法消歧，"
                '输出 {"recovered_character":null,"evidence_type":"ambiguous_hold"}；'
                '否则输出 {"recovered_character":"单字","evidence_type":"geometry_and_text"}。'
            ),
        },
        img_to_b64_part(inspect_2d(stele_dir, slot["bbox"])[0]),
    ]
    if use_3d:
        for c3 in inspect_3d(stele_dir, slot["bbox"], mode="all"):
            content.append(img_to_b64_part(c3))
        content.append(img_to_b64_part(inspect_stroke(stele_dir, slot["bbox"])))

    raw = chat_completion(
        endpoint, model, [{"role": "user", "content": content}],
        max_tokens=256, api_key=api_key, disable_thinking=disable_thinking,
    )
    obj = _parse_json_obj(raw)
    rc = obj.get("recovered_character")
    if isinstance(rc, str) and compact(rc):
        return compact(rc)[0], str(obj.get("evidence_type") or "vlm_joint"), ret.get("source_ids", [])
    return None, "ambiguous_hold", ret.get("source_ids", [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--api-key-file", default="")
    parser.add_argument("--arms", nargs="+", default=["A0", "A1", "A2", "A3", "A4", "A5"])
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--auto-slots", action="store_true", help="Use classical CV locate_slots instead of meta.json boxes")
    parser.add_argument("--no-disable-thinking", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if args.core_only:
        manifest = [m for m in manifest if m["is_core"]]

    retriever = JointRetriever(Path(args.chunks))
    api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip() if args.api_key_file and Path(args.api_key_file).is_file() else ""
    disable_thinking = not args.no_disable_thinking

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_dir = out_dir / "ledgers"
    ledger_dir.mkdir(parents=True, exist_ok=True)

    col_cache: dict[str, dict[int, dict]] = {}
    summaries = []

    for arm in args.arms:
        t0 = time.perf_counter()
        rows_out = []
        total_tool_calls = 0

        for m in manifest:
            sid = m["stele_id"]
            cat = m["category"]
            stele_pub = data_dir / "public" / sid
            gt = json.loads((data_dir / "private_gt" / sid / "gt.json").read_text(encoding="utf-8"))
            slot_boxes = locate_slots(Image.open(stele_pub / "ortho_2d.png")) if args.auto_slots else m["slot_boxes"]

            if arm == "A0":
                prompt = (
                    f"请逐字位识读全页碑刻（共 {len(slot_boxes)} 个字位，rows={m['rows']}, cols={m['cols']}）。\n"
                    '严格输出 JSON：{"slots":[{"slot_id":0,"observed_character":"字或null","damage_type":"intact|abrasion|ink_obscured|spall|erased"}]}'
                )
                raw = chat_completion(
                    args.endpoint, args.model,
                    [{"role": "user", "content": [{"type": "text", "text": prompt}, img_to_b64_part(Image.open(stele_pub / "ortho_2d.png"))]}],
                    max_tokens=1536, api_key=api_key, disable_thinking=disable_thinking,
                )
                obj = _parse_json_obj(raw)
                pred_slots = {int(s["slot_id"]): s for s in obj.get("slots", []) if isinstance(s, dict) and "slot_id" in s}
            else:
                # A1..A5 start with high-res column reading (cached across A1/A2/A4/A5)
                if sid not in col_cache:
                    merged: dict[int, dict] = {}
                    for col_rtl in range(m["cols"]):
                        if not slot_boxes[col_rtl * m["rows"] : (col_rtl + 1) * m["rows"]]:
                            continue
                        total_tool_calls += 1
                        merged.update(
                            _read_column(
                                args.endpoint, args.model, stele_pub, slot_boxes, m["rows"], col_rtl,
                                api_key=api_key, disable_thinking=disable_thinking,
                            )
                        )
                    col_cache[sid] = merged
                pred_slots = {k: dict(v) for k, v in col_cache[sid].items()}

                if arm in ("A2", "A3", "A4", "A5"):
                    # Work-queue over uncertain or damaged slots (no arbitrary 3-call cap!)
                    ordered = [pred_slots.get(i, {"slot_id": i, "observed_character": None, "damage_type": "erased"}) for i in range(len(slot_boxes))]
                    queue = [
                        i for i, s in enumerate(ordered)
                        if not s.get("observed_character") or s.get("damage_type") not in (None, "intact")
                    ]
                    for idx in queue[:12]:
                        total_tool_calls += 1
                        loc = _read_local_slot(
                            args.endpoint, args.model, stele_pub, slot_boxes[idx],
                            use_2d=(arm in ("A2", "A4", "A5")),
                            use_3d=(arm in ("A3", "A4", "A5")),
                            use_stroke=(arm in ("A4", "A5")),
                            api_key=api_key, disable_thinking=disable_thinking,
                        )
                        pred_slots.setdefault(idx, {"slot_id": idx}).update(loc)

                    if arm == "A5":
                        # Active retrieval + joint disambiguation over remaining unresolved slots
                        ordered = [pred_slots.get(i, {"slot_id": i, "observed_character": None, "damage_type": "erased"}) for i in range(len(slot_boxes))]
                        for idx in queue[:12]:
                            s = pred_slots.get(idx, {})
                            if not s.get("observed_character") or s.get("damage_type") not in (None, "intact"):
                                q_str = _build_query_from_ledger(ordered, idx)
                                if q_str.count("□") <= 4:
                                    total_tool_calls += 1
                                    ret = retriever.search_with_status(q_str, top_k=5)
                                    rc, ev, srcs = _disambiguate_with_ret(
                                        args.endpoint, args.model, stele_pub, slot_boxes[idx], q_str, ret, True,
                                        api_key=api_key, disable_thinking=disable_thinking,
                                    )
                                    pred_slots[idx]["recovered_character"] = rc
                                    pred_slots[idx]["evidence_type"] = ev
                                    pred_slots[idx]["source_ids"] = srcs

            # Persist ledger for Track B & Track C
            ledger_rows = []
            for sb in slot_boxes:
                i = sb["slot_id"]
                rec = dict(pred_slots.get(i, {"slot_id": i}))
                rec["bbox"] = sb["bbox"]
                ledger_rows.append(rec)
            (ledger_dir / f"{sid}_{arm}.json").write_text(
                json.dumps({"stele_id": sid, "slots": ledger_rows}, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            sc = score_stele(cat, gt["slots"], pred_slots)
            sc["stele_id"] = sid
            sc["category"] = cat
            rows_out.append(sc)

        wall = round(time.perf_counter() - t0, 2)
        by_cat = defaultdict(list)
        for r in rows_out:
            by_cat[r["category"]].append(r)
            by_cat["ALL"].append(r)

        arm_sum: dict = {
            "arm": arm, "model": args.model, "steles": len(rows_out),
            "wall_seconds": wall, "tool_calls": total_tool_calls,
        }
        for c_key, items in sorted(by_cat.items()):
            in_n = sum(x["intact_n"] for x in items)
            dm_n = sum(x["damaged_n"] for x in items)
            tot_s = sum(x["total_slots"] for x in items)
            arm_sum[c_key] = {
                "intact_acc": round(sum(x["intact_ok"] for x in items) / max(1, in_n), 4),
                "damaged_obs_acc": round(sum(x["damaged_obs_ok"] for x in items) / max(1, dm_n), 4) if dm_n else None,
                "damaged_rec_acc": round(sum(x["damaged_rec_ok"] for x in items) / max(1, dm_n), 4) if dm_n else None,
                "damage_type_acc": round(sum(x["dmg_type_ok"] for x in items) / max(1, tot_s), 4),
                "s5_false_certain": sum(x["false_certain_s5"] for x in items),
            }
        summaries.append(arm_sum)
        print(f"[track-a] {json.dumps(arm_sum, ensure_ascii=False)}", flush=True)

    (out_dir / "track_a_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
