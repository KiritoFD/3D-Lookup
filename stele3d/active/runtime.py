"""Active Mesh Evidence Agent V2 runtime built on the existing evidence ledger."""
from __future__ import annotations

import copy
import json
import time
from urllib.error import HTTPError

from . import geometry
from .memory import SceneMemory
from .planner import suggest
from ..policy import TOOL_GUIDE, validate


SYSTEM = """你是 Active Mesh Evidence Agent。给定原始三角网格，你自主决定看哪里、看多细、需要什么几何信息、如何验证假说以及何时停止。
模型负责判断需要什么信息，程序负责保证信息是真的。所有空间判断必须来自工具返回的原生几何绑定。
先看概览，再优先调查能区分候选假说的局部，而不是机械遍历。字符太小就重渲染；近形字混淆就查差异笔画；遮挡就换视角；刻痕与裂纹混淆就测截面和拓扑；完全磨平或网格不足时诚实弃答。
已经发出的查询记录在 observed 中：不得重复相同的 region+modes+resolution 组合；已观测但未分类的区域应改用 register_findings 分类，而不是再次渲染。
一次只提交一个动作，严格 JSON：{"tool":"...","args":{...},"purpose":"简短目的"}。不要在 JSON 外输出。
几何事实、语义解释和损伤成因必须分开。未读字符写 null，不得根据上下文补字。任何结论都不授权修改原始 Mesh。
register_findings 每次最多 4 个字位，其余分轮提交；JSON 过长会被截断，宁可分多次。
""" + TOOL_GUIDE


class ActiveMeshAgent:
    def __init__(self, survey, font_path=None):
        self.survey = survey
        self.mesh = survey.mesh
        self.state = survey.state
        self.settings = survey.settings
        self.adapter = survey.adapter
        self.memory = SceneMemory(survey)
        survey.active_font = font_path
        self.state["agent_version"] = "active-mesh-evidence-v2"
        self.state["last"] = self.state.get("last") or {}
        self.state.setdefault("hypotheses", {})
        self.state.setdefault("verifications", {})

    def boot(self):
        self.survey.boot()
        self.memory.sync()
        self.survey.ledger.commit()

    def _loop_state(self):
        state = self.state
        return {
            "n_pending": len(self.survey.pending()),
            "n_glyphs": len(state.get("glyphs", {})),
            "n_unread_glyphs": sum(1 for g in state.get("glyphs", {}).values() if g.get("observed_text") is None),
            "n_hypotheses": len(state.get("hypotheses", {})),
            "n_verifications": len(state.get("verifications", {})),
            "n_retrievals": len(state.get("retrievals", [])),
            "consecutive_errors": state.get("consecutive_errors", 0),
            "repeat_count": state.get("repeat_count", 0),
            "loop_hits": state.get("loop_hits", 0),
        }

    def _record_delivery(self, images):
        state = self.state
        for label, _, _, vid in images:
            if not vid:
                continue
            state["last_seen_step"][vid] = state["steps"] + 1
            if vid not in state["seen_views"]:
                state["seen_views"].append(vid)
            mode = label.split(" mode=", 1)[1].split(" ", 1)[0]
            known = state["seen_modes"].setdefault(vid, [])
            if mode not in known:
                known.append(mode)

    def _focus(self, recommendations):
        """One concrete question plus the two cheapest discriminating actions."""
        pending = self.survey.pending()
        glyphs = [g for g in self.state["glyphs"].values() if g["observed_text"] is None]
        if glyphs:
            glyph = glyphs[0]
            return {
                "kind": "unread_glyph",
                "glyph_id": glyph["id"], "region_id": glyph["region_id"],
                "question": "这个字位的原生刻痕是否足以支持一个具体字形？",
                "options": [
                    "measure_relief 量化刻深与连续性（连续性<0.55 即判为磨平，登记 null）",
                    "propose_hypothesis 提出 2 个候选字，再 verify_hypothesis 反证",
                ],
            }
        if pending:
            region = pending[0]
            return {
                "kind": "unobserved_region",
                "region_id": region["id"], "panel": region["panel"],
                "question": "该面是否有刻字或独立损伤？",
                "options": ["inspect 取 relief_local + rubbing", "inspect 取 neutral 概览后再分类"],
            }
        if self.state.get("hypotheses"):
            return {"kind": "open_hypothesis",
                    "question": "现有假说能否被原生几何排除？",
                    "options": ["verify_hypothesis", "query_topology"]}
        return {"kind": "wrap_up", "question": "证据是否已经足够收尾？",
                "options": ["finish", "query_visibility 找更有区分力的视角"]}

    def _images(self, result):
        state = self.state
        if state["steps"] == 0:
            views = [(vid, "neutral") for vid in state["overview"]]
        else:
            view_id = result.get("view_id") or result.get("recall_id")
            if view_id is None and result.get("plan_results"):
                view_id = result["plan_results"][-1]["result"].get("view_id")
            if view_id is None:
                view_id = state.get("last_view_id")
            views = [(view_id, mode) for mode in state["views"][view_id]["images"]] if view_id in state["views"] else []
        images = []
        for vid, mode in views:
            view = state["views"][vid]
            images.append((f"Evidence {vid} panel={view['panel']} mode={mode} size={view['camera']['width']}x{view['camera']['height']}",
                           self.survey.out / view["images"][mode],
                           view["camera"]["width"] * view["camera"]["height"], vid))
        return images[:self.settings["max_images_turn"]]

    def context(self, result, images):
        state = self.state
        recommendations = suggest(self.survey)
        observed = [
            {"region_id": view["region_id"], "view_id": vid, "panel": view["panel"],
             "modes": sorted(view["images"]),
             "resolution": max(view["camera"]["width"], view["camera"]["height"])}
            for vid, view in state["views"].items() if view.get("region_id")
        ]
        info = {
            "agent_version": state["agent_version"],
            "reasoning_effort": self.settings.get("reasoning_effort", "low"),
            "unit": self.mesh.unit,
            "goal": self.settings.get("active_goal") or "调查该网格上所有可读字位与独立损伤，并保留未解决项。",
            "steps": state["steps"],
            "remaining_calls": self.settings["max_calls"] - state["steps"],
            "observed": observed,
            "id_policy": {
                "glyph_id": "host-assigned; omit it when creating a glyph, include only to update an existing one",
                "view_id": "use ids from observed/available_views only",
                "bbox_1000": "integers [left,top,right,bottom] in 0..1000 of the named view",
            },
            "pending": self.survey.pending()[:16],
            "n_pending": len(self.survey.pending()),
            "open_reviews": [row for row in state.get("reviews", {}).values() if row["status"] == "open"],
            "scene_memory": self.memory.compact(),
            "retrieval_enabled": bool(self.survey.corpus),
            "retrievals": state.get("retrievals", []),
            "focus": self._focus(recommendations),
            "recommended_actions": recommendations,
            "last_result": result,
            "available_views": list(state["views"])[-24:],
            "terminal_statuses": ["resolved", "falsified", "ambiguous", "insufficient_mesh", "unobserved", "budget_exhausted"],
        }
        return info, images

    def _finish(self, args):
        status = args.get("status", "ambiguous" if self.survey.pending() else "resolved")
        if status == "resolved" and (self.survey.pending() or any(
                row["status"] == "open" for row in self.state.get("reviews", {}).values())):
            raise ValueError("resolved requires no pending region or open review")
        self.state["status"] = status
        self.state["summary"] = args.get("summary", "")
        return {"status": status, "summary": self.state["summary"],
                "unresolved_regions": len(self.survey.pending()),
                "repair_authorized": False}

    IDEMPOTENT = {"query_region", "query_surface", "query_topology", "measure_relief",
                  "query_visibility", "compare_regions", "trace_stroke", "profile", "compare"}

    def _guard_repeat(self, tool, args):
        if tool in self.IDEMPOTENT:
            key = tool + ":" + json.dumps(args, ensure_ascii=False, sort_keys=True)
            cache = self.state.setdefault("query_cache", {})
            if key in cache:
                return {**cache[key]["result"], "cached": True, "cached_step": cache[key]["step"],
                        "note": "identical query already answered; reuse this answer, change the target, "
                                "or act on it with register_findings / propose_hypothesis / verify_hypothesis."}
            return None
        if tool != "inspect" or "region_id" not in args:
            return
        signature = (args["region_id"], tuple(sorted(args.get("modes", ["neutral"]))),
                     args.get("resolution", 512))
        for vid, view in self.state["views"].items():
            if view.get("region_id") != args["region_id"]:
                continue
            existing = (view["region_id"], tuple(sorted(view["images"])),
                        max(view["camera"]["width"], view["camera"]["height"]))
            if existing == signature:
                raise ValueError(
                    f"DUPLICATE_REQUEST: {args['region_id']} already observed at "
                    f"{signature[2]}px with {list(signature[1])} as {vid}; choose another "
                    "mode set/resolution, classify it with register_findings, or query geometry."
                )

    def dispatch(self, tool, args):
        if tool == "finish":
            return self._finish(args)
        cached = self._guard_repeat(tool, args)
        if cached is not None:
            return cached
        if tool in {"query_region", "query_surface", "query_topology", "measure_relief",
                    "query_visibility", "compare_regions", "propose_hypothesis",
                    "verify_hypothesis", "trace_stroke", "execute_plan"}:
            return geometry.dispatch(self.survey, tool, args)
        return self.survey.dispatch(tool, args)

    def run(self, stop_after=None):
        self.boot()
        state = self.state
        cfg = self.settings
        origin = time.monotonic()
        prior = state["elapsed"]
        while state["status"] == "running":
            if stop_after is not None and state["steps"] >= stop_after:
                break
            if (state["steps"] >= cfg["max_calls"] or state["pixels_sent"] >= cfg["max_pixels"] or
                    (cfg["max_tokens"] and state["usage"].get("prompt_tokens", 0) >= cfg["max_tokens"]) or
                    time.monotonic() - origin + prior >= cfg["max_seconds"]):
                state["status"] = "budget_exhausted"
                break
            last_result = (state.get("last") or {}).get("result", {})
            images = self._images(last_result)
            if state["pixels_sent"] + sum(item[2] for item in images) > cfg["max_pixels"]:
                state["status"] = "budget_exhausted"
                break
            ctx, images = self.context(last_result, images)
            recent = (self.state.get("last") or {}).get("recent_errors", [])
            if len(recent) >= 2:
                ctx["stalled_on"] = recent[-1]
                ctx["instruction"] = (
                    "同一错误连续出现两次。下一次动作必须改为下面 recommended_actions 中的一项，"
                    "或使用 memory.glyphs 中已存在的 glyph_id 更新而不是新建。"
                )
                if ctx["recommended_actions"]:
                    ctx["next_valid_example"] = {
                        "tool": ctx["recommended_actions"][0]["tool"],
                        "args": ctx["recommended_actions"][0]["args"],
                    }
            if self.state.get("consecutive_errors", 0) >= 3 or self.state.get("loop_hits", 0) >= 2:
                forced = next((row for row in ctx["recommended_actions"]
                               if row["tool"] in {"inspect", "query_region", "query_surface",
                                                  "query_topology", "measure_relief", "query_visibility"}), None)
                recent_host = self.state.get("host_tools", [])
                forced = next((row for row in ctx["recommended_actions"]
                               if row["tool"] in {"inspect", "query_region", "query_surface",
                                                  "query_topology", "measure_relief", "query_visibility"}
                               and row["tool"] not in recent_host[-1:]), forced)
                if forced is not None:
                    started = time.monotonic()
                    result = self.dispatch(forced["tool"], forced["args"])
                    self.state["consecutive_errors"] = 0
                    self.state["stalls"] = 0
                    self.state["repeat_count"] = 0
                    self.state["loop_hits"] = 0
                    self.state["last_signature"] = None
                    self.state.setdefault("host_tools", []).append(forced["tool"])
                    del self.state["host_tools"][:-2]
                    self.state["last"] = {"native": None, "result": result, "recent_errors": []}
                    if result.get("view_id"):
                        self.state["last_view_id"] = result["view_id"]
                    self.memory.sync()
                    self.state["steps"] += 1
                    self.state["elapsed"] = prior + time.monotonic() - origin
                    self.survey.ledger.commit({
                        "step": self.state["steps"], "actor": "host", "action": {"tool": forced["tool"], "args": forced["args"],
                        "purpose": "host escalation after three failed model actions"},
                        "result": result, "observations": [], "latency_seconds": round(time.monotonic() - started, 5),
                        "usage": {}, "reasoning_effort": cfg.get("reasoning_effort", "low"),
                        "recommended_actions": ctx["recommended_actions"],
                        "focus": ctx.get("focus"),
                        "loop_state": self._loop_state(),
                    })
                    continue
            started = time.monotonic()
            action = None
            reply = {}
            result = {}
            try:
                state["pixels_sent"] += sum(item[2] for item in images)
                state["images_sent"] += len(images)
                try:
                    action, reply = self.adapter.next(ctx, [(label, path) for label, path, _, _ in images], state.get("last"))
                except json.JSONDecodeError:
                    # The images reached the model; only its reply was unusable.
                    self._record_delivery(images)
                    ctx["json_retry"] = (
                        "上一次回复被截断，不是合法 JSON。只输出一个完整、可解析的 JSON 动作对象，"
                        "并且只提交一个最小动作（register_findings 每次最多 4 个字位），不要输出任何额外文字。"
                    )
                    action, reply = self.adapter.next(ctx, [(label, path) for label, path, _, _ in images], state.get("last"))
                self._record_delivery(images)
                for key, value in reply.get("usage", {}).items():
                    if isinstance(value, int) and value >= 0:
                        state["usage"][key] = state["usage"].get(key, 0) + value
                tool, args = validate(action)
                signature = tool + ":" + json.dumps(args, ensure_ascii=False, sort_keys=True)
                if signature == state.get("last_signature"):
                    state["repeat_count"] = state.get("repeat_count", 0) + 1
                else:
                    state["last_signature"], state["repeat_count"] = signature, 1
                if state["repeat_count"] >= 3:
                    raise ValueError(
                        "LOOP_DETECTED: this exact action has now been repeated three times; "
                        "choose a different tool or a different target region."
                    )
                old = copy.deepcopy(state)
                try:
                    result = self.dispatch(tool, args)
                except Exception:
                    state.clear(); state.update(old)
                    raise
                state["stalls"] = 0
                state["consecutive_errors"] = 0
                state["last"]["recent_errors"] = []
                if result.get("view_id"):
                    state["last_view_id"] = result["view_id"]
                if tool in self.IDEMPOTENT and not result.get("cached"):
                    key = tool + ":" + json.dumps(args, ensure_ascii=False, sort_keys=True)
                    state.setdefault("query_cache", {})[key] = {"step": state["steps"] + 1, "result": result}
            except (ValueError, KeyError, TypeError) as error:
                state["stalls"] += 1
                result = {"error": str(error)[:320]}
                errors = state.setdefault("last", {}).setdefault("recent_errors", [])
                errors.append(str(error)[:120])
                del errors[:-4]
                state["consecutive_errors"] = state.get("consecutive_errors", 0) + 1
                if str(error).startswith("LOOP_DETECTED"):
                    state["loop_hits"] = state.get("loop_hits", 0) + 1
            except EOFError:
                state["pixels_sent"] -= sum(item[2] for item in images)
                state["images_sent"] -= len(images)
                break
            except (TimeoutError, OSError) as error:
                state["status"] = "paused_transport"
                result = {"error": type(error).__name__}
                if isinstance(error, HTTPError):
                    result["http_status"] = error.code
            self.memory.sync()
            event = {
                "step": state["steps"] + 1, "actor": "model", "action": action, "result": result,
                "observations": [
                    {"view_id": vid, "mode": label.split(" mode=", 1)[1].split(" ", 1)[0] if vid else "proposal", "pixels": pixels}
                    for label, _, pixels, vid in images
                ],
                "latency_seconds": round(time.monotonic() - started, 5),
                "usage": reply.get("usage", {}), "reasoning_effort": cfg.get("reasoning_effort", "low"),
                "reasoning": reply.get("reasoning"),
                "recommended_actions": ctx["recommended_actions"],
                "focus": ctx.get("focus"),
                "loop_state": self._loop_state(),
            }
            state["steps"] += 1
            state["last"] = {"native": reply.get("native"), "result": result}
            state["elapsed"] = prior + time.monotonic() - origin
            self.survey.ledger.commit(event)
        state["elapsed"] = prior + time.monotonic() - origin
        self.memory.sync()
        self.survey.ledger.commit()
        if not self.mesh.intact():
            state["status"] = "source_changed"
            self.survey.ledger.commit()
            raise RuntimeError("Input mesh changed during active survey")
        return state
