"""Active Mesh Evidence Agent V2 runtime built on the existing evidence ledger."""
from __future__ import annotations

import copy
import json
import time
from urllib.error import HTTPError

from . import geometry
from .memory import SceneMemory
from .planner import suggest
from ..policy import validate


SYSTEM = """你是 Active Mesh Evidence Agent。给定原始三角网格，你自主决定看哪里、看多细、需要什么几何信息、如何验证假说以及何时停止。
模型负责判断需要什么信息，程序负责保证信息是真的。所有空间判断必须来自工具返回的原生几何绑定。
先看概览，再优先调查能区分候选假说的局部，而不是机械遍历。字符太小就重渲染；近形字混淆就查差异笔画；遮挡就换视角；刻痕与裂纹混淆就测截面和拓扑；完全磨平或网格不足时诚实弃答。
一次只提交一个动作，严格 JSON：{"tool":"...","args":{...},"purpose":"简短目的"}。不要在 JSON 外输出。
几何事实、语义解释和损伤成因必须分开。未读字符写 null，不得根据上下文补字。任何结论都不授权修改原始 Mesh。
"""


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
        self.state.setdefault("hypotheses", {})
        self.state.setdefault("verifications", {})

    def boot(self):
        self.survey.boot()
        self.memory.sync()
        self.survey.ledger.commit()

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
        info = {
            "agent_version": state["agent_version"],
            "reasoning_effort": self.settings.get("reasoning_effort", "low"),
            "unit": self.mesh.unit,
            "steps": state["steps"],
            "remaining_calls": self.settings["max_calls"] - state["steps"],
            "pending": self.survey.pending()[:16],
            "n_pending": len(self.survey.pending()),
            "open_reviews": [row for row in state.get("reviews", {}).values() if row["status"] == "open"],
            "scene_memory": self.memory.compact(),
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

    def dispatch(self, tool, args):
        if tool == "finish":
            return self._finish(args)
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
            started = time.monotonic()
            action = None
            reply = {}
            result = {}
            try:
                state["pixels_sent"] += sum(item[2] for item in images)
                state["images_sent"] += len(images)
                action, reply = self.adapter.next(ctx, [(label, path) for label, path, _, _ in images], state.get("last"))
                for _, _, _, vid in images:
                    if vid:
                        state["last_seen_step"][vid] = state["steps"] + 1
                        if vid not in state["seen_views"]:
                            state["seen_views"].append(vid)
                for label, _, _, vid in images:
                    if not vid:
                        continue
                    mode = label.split(" mode=", 1)[1].split(" ", 1)[0]
                    known = state["seen_modes"].setdefault(vid, [])
                    if mode not in known:
                        known.append(mode)
                for key, value in reply.get("usage", {}).items():
                    if isinstance(value, int) and value >= 0:
                        state["usage"][key] = state["usage"].get(key, 0) + value
                tool, args = validate(action)
                old = copy.deepcopy(state)
                try:
                    result = self.dispatch(tool, args)
                except Exception:
                    state.clear(); state.update(old)
                    raise
                state["stalls"] = 0
                if result.get("view_id"):
                    state["last_view_id"] = result["view_id"]
            except (ValueError, KeyError, TypeError) as error:
                state["stalls"] += 1
                result = {"error": str(error)[:320]}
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
                "recommended_actions": ctx["recommended_actions"],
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
