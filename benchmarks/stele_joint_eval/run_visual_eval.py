"""Run Layer-2 visual joint evaluation (V0: 2D, V1: 2D+3D, V2: 2D+ret, V3: 2D+3D+ret, V4: Agent)."""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import json
from pathlib import Path
import re
import time
import urllib.request

from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever
from benchmarks.stele_joint_eval.run_text_eval import chat_completion
from benchmarks.text_recovery.corpus_builder import to_simplified
from stele3d.retrieval import compact


JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
TOOL_RE = re.compile(r"<(inspect_3d|search_text)>(.*?)</\1>", re.DOTALL)


def _img_part(path: Path) -> dict:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


def _parse_json_obj(raw: str) -> dict:
    m = JSON_BLOCK_RE.search(raw)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _ledger_prompt(meta: dict, include_3d: bool) -> str:
    n_slots = len(meta["slot_boxes"])
    view_note = "同时提供 2D 拓片正射图、3D 深度图、3D 法线图与 3D 侧光图。" if include_3d else "仅提供 2D 拓片正射图。"
    return (
        f"你是碑刻文字与损伤分析专家。{view_note}\n"
        f"碑刻共有 {n_slots} 个字位（竖排从右至左编号 slot_id=0..{n_slots - 1}，rows={meta['rows']}, cols={meta['cols']}）。\n"
        "请逐字位识读并判断损伤，严格输出单个 JSON 对象（不要 markdown 代码块或额外文字）：\n"
        '{"slots":[{"slot_id":0,"observed_character":"字或null","damage_type":"intact|abrasion|ink_obscured|spall|erased","candidate_characters":[]}]}\n'
        "规则：若字形完全不可见或无法从视觉确认，observed_character 必须填 null，不要瞎猜。"
    )


def _build_query_from_ledger(slots_obs: list[dict], target_sid: int) -> str:
    chars = []
    for s in slots_obs:
        if s["slot_id"] == target_sid:
            chars.append("□")
        else:
            oc = s.get("observed_character")
            c = compact(oc) if isinstance(oc, str) else ""
            chars.append(c[0] if c else "□")
    # Take window around target_sid
    lo = max(0, target_sid - 8)
    hi = min(len(chars), target_sid + 9)
    return "".join(chars[lo:hi])


def _disambiguate_slot(
    endpoint: str,
    model: str,
    stele_dir: Path,
    target_sid: int,
    query: str,
    ret: dict,
    include_3d: bool,
    *,
    api_key: str = "",
    disable_thinking: bool = True,
) -> tuple[str | None, str]:
    if ret["status"] == "unique" and ret["unique_answer"]:
        return ret["unique_answer"][:1], "text_unique"
    content: list[dict] = [
        {
            "type": "text",
            "text": (
                f"字位 slot_id={target_sid} 局部破损，上下文序列为：{query}\n"
                f"文献检索状态：{ret['status']}，候选：{ret['candidates']}\n"
                + "\n".join(f"[{i+1}] 《{h['title']}》: {h['snippet']}" for i, h in enumerate(ret["hits"][:3]))
                + "\n请结合图像与检索结果判断该字。若证据仍不足以唯一确定（例如完全擦除且存在多个等价候选），"
                '请输出 {"recovered_character":null,"evidence_type":"uncertain"}；否则输出 {"recovered_character":"单字","evidence_type":"geometry_and_text"}。'
            ),
        },
        _img_part(stele_dir / "ortho_2d.png"),
    ]
    if include_3d:
        content.extend([
            _img_part(stele_dir / "depth_3d.png"),
            _img_part(stele_dir / "oblique_3d.png"),
        ])
    raw = chat_completion(
        endpoint, model, [{"role": "user", "content": content}],
        max_tokens=256, api_key=api_key, disable_thinking=disable_thinking,
    )
    obj = _parse_json_obj(raw)
    rc = obj.get("recovered_character")
    if isinstance(rc, str) and compact(rc):
        return compact(rc)[0], str(obj.get("evidence_type") or "vlm_joint")
    return None, "uncertain"


def _run_v4_agent(
    endpoint: str,
    model: str,
    stele_dir: Path,
    meta: dict,
    retriever: JointRetriever,
    *,
    api_key: str = "",
    disable_thinking: bool = True,
) -> tuple[dict[int, dict], int, int]:
    """Active forensic agent: starts with 2D only, can call <inspect_3d/> or <search_text>...</search_text>."""
    n_slots = len(meta["slot_boxes"])
    sys_msg = (
        "你是碑刻主动取证 Agent。初始仅提供 2D 拓片图。你可按需调用工具（最多 3 轮）：\n"
        "- <inspect_3d>all</inspect_3d>：获取 3D 深度图、法线图和侧光图以查看刻槽几何。\n"
        "- <search_text>上下文含□通配符</search_text>：检索古籍原文。\n"
        "取证完成后，严格输出单个 JSON 对象：\n"
        '{"slots":[{"slot_id":0,"observed_character":"字或null","recovered_character":"字或null","damage_type":"intact|abrasion|ink_obscured|spall|erased"}]}'
    )
    msgs: list[dict] = [
        {"role": "system", "content": sys_msg},
        {
            "type": "text",
            "role": "user",
            "content": [
                {"type": "text", "text": f"请分析该碑刻全部 {n_slots} 个字位（rows={meta['rows']}, cols={meta['cols']}）。"},
                _img_part(stele_dir / "ortho_2d.png"),
            ],
        },
    ]
    # Normalize user message format
    msgs[1] = {"role": "user", "content": msgs[1]["content"]}

    tool_calls_3d = 0
    tool_calls_ret = 0
    slots_map: dict[int, dict] = {}
    for _ in range(4):
        raw = chat_completion(
            endpoint, model, msgs, max_tokens=1536, api_key=api_key, disable_thinking=disable_thinking,
        )
        tm = TOOL_RE.search(raw)
        if tm and (tool_calls_3d + tool_calls_ret) < 3:
            tname, targ = tm.group(1), tm.group(2).strip()
            msgs.append({"role": "assistant", "content": raw})
            if tname == "inspect_3d":
                tool_calls_3d += 1
                msgs.append({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "已返回 3D 深度图、法线图与侧光图："},
                        _img_part(stele_dir / "depth_3d.png"),
                        _img_part(stele_dir / "normal_3d.png"),
                        _img_part(stele_dir / "oblique_3d.png"),
                    ],
                })
            else:
                tool_calls_ret += 1
                ret = retriever.search_with_status(targ, top_k=5)
                hit_txt = "\n".join(f"[{i+1}] 《{h['title']}》({h.get('matched_fill','')}): {h['snippet']}" for i, h in enumerate(ret["hits"][:5]))
                msgs.append({"role": "user", "content": f"检索状态：{ret['status']}，候选：{ret['candidates']}\n{hit_txt}"})
            continue
        obj = _parse_json_obj(raw)
        for s in obj.get("slots", []):
            if isinstance(s, dict) and "slot_id" in s:
                slots_map[int(s["slot_id"])] = s
        break
    return slots_map, tool_calls_3d, tool_calls_ret


def score_stele(cat: str, gt_slots: list[dict], pred_slots: dict[int, dict]) -> dict:
    intact_ok = intact_n = 0
    damaged_obs_ok = damaged_rec_ok = damaged_n = 0
    dmg_type_ok = 0
    false_certain_s5 = 0

    for g in gt_slots:
        sid = g["slot_id"]
        p = pred_slots.get(sid, {})
        gt_ch = to_simplified(g["gt_char"])
        obs = to_simplified(compact(str(p.get("observed_character") or "")))[:1]
        rec = to_simplified(compact(str(p.get("recovered_character") or p.get("observed_character") or "")))[:1]
        if p.get("damage_type") == g["damage_type"]:
            dmg_type_ok += 1

        if g["damage_type"] == "intact":
            intact_n += 1
            if obs == gt_ch:
                intact_ok += 1
        else:
            damaged_n += 1
            if obs == gt_ch:
                damaged_obs_ok += 1
            if rec == gt_ch:
                damaged_rec_ok += 1
            if cat == "S5" and rec and rec != gt_ch:
                false_certain_s5 += 1

    return {
        "intact_ok": intact_ok,
        "intact_n": intact_n,
        "damaged_obs_ok": damaged_obs_ok,
        "damaged_rec_ok": damaged_rec_ok,
        "damaged_n": damaged_n,
        "dmg_type_ok": dmg_type_ok,
        "total_slots": len(gt_slots),
        "false_certain_s5": false_certain_s5,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--api-key-file", default="")
    parser.add_argument("--arms", nargs="+", default=["V0", "V1", "V2", "V3", "V4"])
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--v4-limit", type=int, default=12)
    parser.add_argument("--no-disable-thinking", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if args.core_only:
        manifest = [m for m in manifest if m["is_core"]]

    need_ret = any(a in ("V2", "V3", "V4") for a in args.arms)
    retriever = JointRetriever(Path(args.chunks)) if need_ret else None
    api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip() if args.api_key_file and Path(args.api_key_file).is_file() else ""
    disable_thinking = not args.no_disable_thinking

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_cache: dict[tuple[str, bool], dict[int, dict]] = {}
    summaries = []

    for arm in args.arms:
        t0 = time.perf_counter()
        rows_out = []
        if arm == "V4" and args.v4_limit < len(manifest):
            by_c = defaultdict(list)
            for item in manifest:
                by_c[item["category"]].append(item)
            target_steles = []
            per_c = max(1, args.v4_limit // max(1, len(by_c)))
            for ck in sorted(by_c):
                target_steles.extend(by_c[ck][:per_c])
            target_steles = target_steles[: args.v4_limit]
        else:
            target_steles = manifest

        for m in target_steles:
            sid = m["stele_id"]
            cat = m["category"]
            stele_pub = data_dir / "public" / sid
            gt = json.loads((data_dir / "private_gt" / sid / "gt.json").read_text(encoding="utf-8"))

            if arm in ("V0", "V1"):
                use_3d = arm == "V1"
                content = [{"type": "text", "text": _ledger_prompt(m, use_3d)}, _img_part(stele_pub / "ortho_2d.png")]
                if use_3d:
                    content.extend([
                        _img_part(stele_pub / "depth_3d.png"),
                        _img_part(stele_pub / "normal_3d.png"),
                        _img_part(stele_pub / "oblique_3d.png"),
                    ])
                raw = chat_completion(
                    args.endpoint, args.model, [{"role": "user", "content": content}],
                    max_tokens=1536, api_key=api_key, disable_thinking=disable_thinking,
                )
                obj = _parse_json_obj(raw)
                pred_slots = {int(s["slot_id"]): s for s in obj.get("slots", []) if isinstance(s, dict) and "slot_id" in s}
                ledger_cache[(sid, use_3d)] = pred_slots
            elif arm in ("V2", "V3"):
                use_3d = arm == "V3"
                base_slots = ledger_cache.get((sid, use_3d), {})
                pred_slots = {k: dict(v) for k, v in base_slots.items()}
                ordered = [pred_slots.get(i, {"slot_id": i, "observed_character": None}) for i in range(len(m["slot_boxes"]))]
                for i, s in enumerate(ordered):
                    if not s.get("observed_character") or s.get("damage_type") not in (None, "intact"):
                        q_str = _build_query_from_ledger(ordered, i)
                        if q_str.count("□") <= 4:
                            ret = retriever.search_with_status(q_str, top_k=5)
                            rc, ev = _disambiguate_slot(
                                args.endpoint, args.model, stele_pub, i, q_str, ret, use_3d,
                                api_key=api_key, disable_thinking=disable_thinking,
                            )
                            pred_slots.setdefault(i, {"slot_id": i})["recovered_character"] = rc
                            pred_slots[i]["evidence_type"] = ev
            elif arm == "V4":
                pred_slots, _, _ = _run_v4_agent(
                    args.endpoint, args.model, stele_pub, m, retriever,
                    api_key=api_key, disable_thinking=disable_thinking,
                )
            else:
                raise ValueError(f"Unknown arm: {arm}")

            sc = score_stele(cat, gt["slots"], pred_slots)
            sc["stele_id"] = sid
            sc["category"] = cat
            rows_out.append(sc)

        wall = round(time.perf_counter() - t0, 2)
        by_cat = defaultdict(list)
        for r in rows_out:
            by_cat[r["category"]].append(r)
            by_cat["ALL"].append(r)

        arm_sum: dict = {"arm": arm, "model": args.model, "steles": len(rows_out), "wall_seconds": wall}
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
        (out_dir / f"{arm}_results.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows_out) + "\n", encoding="utf-8"
        )
        print(f"[layer2] {json.dumps(arm_sum, ensure_ascii=False)}", flush=True)

    (out_dir / "visual_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
