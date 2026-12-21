"""Host-side edit_inscription tool wrapper with strict manifest validation and call budget.

The VLM never supplies file paths. The host resolves case_id/cell_id/target_char/context
against the frozen manifest, loads original images and masks, invokes the shared Turbo
executor, and logs every call to tool_calls.jsonl. At most 2 edit calls per (case, session).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from .common import arm_image_plan, build_edit_prompt, sha256_bytes
from .run_turbo import copy_result, load_caption, load_manifest, model_revision, run_turbo_job, save_job_result

CONTEXT_TO_ARM = {
    "full_page": "F0",
    "roi_only": "L0",
    "global_plus_roi": "L1",
    "global_plus_ref_plus_roi": "L3",
}
ALLOWED_ROI_SIZES = (512, 640, 768)
ALLOWED_SEEDS = (42, 123)


class ToolError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class EditTool:
    def __init__(self, run_root: Path, pipe=None, max_calls: int = 2,
                 executor: Callable | None = None):
        self.run_root = Path(run_root)
        self.pipe = pipe
        self.max_calls = int(max_calls)
        self.executor = executor
        self.manifest = {c["case_id"]: c for c in load_manifest(self.run_root)}
        self.calls_path = self.run_root / "tool_calls.jsonl"
        self.calls_path.parent.mkdir(parents=True, exist_ok=True)

    # ---------- logging / budget ----------
    def _iter_calls(self):
        if not self.calls_path.exists():
            return
        with open(self.calls_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except Exception:
                    continue

    def call_count(self, case_id: str, session: str) -> int:
        n = 0
        for rec in self._iter_calls():
            if rec.get("tool") == "edit_inscription" and rec.get("case_id") == case_id and rec.get("session") == session:
                if rec.get("counted_call"):
                    n += 1
        return n

    def _log(self, rec: dict) -> None:
        rec = dict(rec)
        rec["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.calls_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---------- validation ----------
    def validate(self, case_id: str, cell_id: str, target_char, context_mode: str,
                 reference_cell_ids: list[str] | None, roi_size: int, seed: int) -> dict:
        if case_id not in self.manifest:
            raise ToolError("unknown_case_id", f"case_id {case_id!r} not in frozen manifest")
        case = self.manifest[case_id]
        if str(cell_id) != str(case.get("cell_id")):
            raise ToolError("unknown_cell_id", f"cell_id {cell_id!r} does not match manifest {case.get('cell_id')!r}")
        if case.get("category") == "background" or not case.get("target_char"):
            if target_char not in (None, "", "null"):
                raise ToolError("target_mismatch", "background case forbids target_char")
        else:
            if target_char != case.get("target_char"):
                raise ToolError("target_mismatch", f"target_char {target_char!r} != frozen {case.get('target_char')!r}")
        if context_mode not in CONTEXT_TO_ARM:
            raise ToolError("invalid_context_mode", f"context_mode must be one of {sorted(CONTEXT_TO_ARM)}")
        if context_mode == "global_plus_ref_plus_roi" and not (case.get("reference_paths") or []):
            raise ToolError("invalid_reference", "no frozen reference images available for this case")
        allowed_refs = set(case.get("reference_cell_ids") or [])
        for rid in (reference_cell_ids or []):
            if rid not in allowed_refs:
                raise ToolError("invalid_reference", f"reference_cell_id {rid!r} not in frozen manifest refs")
        if int(roi_size) not in ALLOWED_ROI_SIZES:
            raise ToolError("invalid_roi_size", f"roi_size must be one of {ALLOWED_ROI_SIZES}")
        if int(seed) not in ALLOWED_SEEDS:
            raise ToolError("invalid_seed", f"seed must be one of {ALLOWED_SEEDS}")
        return case

    # ---------- main tool ----------
    def edit_inscription(
        self,
        *,
        case_id: str,
        cell_id: str,
        target_char: str | None,
        context_mode: str = "global_plus_roi",
        reference_cell_ids: list[str] | None = None,
        instruction: str | None = None,
        roi_size: int = 640,
        seed: int = 42,
        session: str = "T2",
        out_arm: str = "T2",
        reuse_from: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        args = {
            "case_id": case_id, "cell_id": cell_id, "target_char": target_char,
            "context_mode": context_mode, "reference_cell_ids": reference_cell_ids or [],
            "instruction": instruction, "roi_size": int(roi_size), "seed": int(seed),
        }
        try:
            case = self.validate(case_id, cell_id, target_char, context_mode, reference_cell_ids, roi_size, seed)
        except ToolError as e:
            self._log({"tool": "edit_inscription", "session": session, "case_id": case_id, "cell_id": cell_id,
                       "args": args, "status": "rejected", "error": e.code, "message": e.message, "counted_call": False})
            raise
        count = self.call_count(case_id, session)
        if count >= self.max_calls:
            e = ToolError("max_calls_exceeded", f"session {session} already used {count}/{self.max_calls} calls")
            self._log({"tool": "edit_inscription", "session": session, "case_id": case_id, "cell_id": cell_id,
                       "args": args, "status": "rejected", "error": e.code, "message": e.message, "counted_call": False})
            raise e
        call_index = count + 1
        out_dir = self.run_root / "outputs" / case_id / out_arm / str(seed)
        result_id = f"{case_id}:{out_arm}:{seed}:call{call_index}"
        t0 = time.perf_counter()
        # reuse path (e.g. T1/C2/T2 first candidate = C1 seed 42) still consumes one call slot
        if reuse_from and not force:
            src = self.run_root / "outputs" / case_id / reuse_from
            if not (src / "metrics.json").exists():
                e = ToolError("missing_reuse_result", f"reuse result not found: {reuse_from}")
                self._log({"tool": "edit_inscription", "session": session, "case_id": case_id, "cell_id": cell_id,
                           "args": args, "status": "rejected", "error": e.code, "message": e.message, "counted_call": False})
                raise e
            m = copy_result(src, out_dir, out_arm, seed, reused_from=f"{case_id}/{reuse_from}")
            rec = {
                "tool": "edit_inscription", "session": session, "case_id": case_id, "cell_id": cell_id,
                "args": args, "status": "ok", "error": None, "result_id": result_id, "call_index": call_index,
                "counted_call": True, "reused_from": f"{case_id}/{reuse_from}",
                "output_dir": str(out_dir), "composite_path": str(out_dir / "composite.png"),
                "raw_path": str(out_dir / "raw.png"), "diff_path": str(out_dir / "diff.png"),
                "time_s": 0.0, "peak_gpu_gib": m.get("peak_gpu_gib", 0.0),
                "output_sha256": m.get("output_sha256"), "spec_hash": sha256_bytes(json.dumps(args, sort_keys=True).encode()),
            }
            self._log(rec)
            return rec
        # live execution
        base_arm = CONTEXT_TO_ARM[context_mode]
        cap = load_caption(self.run_root, case_id)
        instr = instruction
        if not instr:
            instr = ((cap or {}).get("structured") or {}).get("instruction") or ""
        if not instr:
            if case.get("category") == "background" or not case.get("target_char"):
                instr = "仅清理红框内白色污染与噪点，延续原有石面拓印纹理，不要补写任何汉字或改变周边笔画。"
            else:
                instr = f"只把红框内残损字补全为繁体汉字「{case['target_char']}」，保留真实残存笔画、相邻完好文字和原有黑底白字拓印纹理。"
        prompt = build_edit_prompt("C1", case, base_arm=base_arm, instruction=instr, use_caption_instruction=True)
        try:
            if self.executor is not None:
                res = self.executor(case=case, prompt=prompt, base_arm=base_arm, seed=int(seed), roi_size=int(roi_size))
            else:
                if self.pipe is None:
                    raise RuntimeError("turbo_pipeline_not_loaded")
                res = run_turbo_job(self.pipe, self.run_root, case, "C1", int(seed), base_arm,
                                    caption_instruction=instr, force_prompt=prompt,
                                    roi_size=int(roi_size), full_res=1024)
            m = save_job_result(self.run_root, case, out_arm, int(seed), res, base_arm,
                                caption=cap, extra_meta={"tool_session": session, "tool_call_index": call_index,
                                                         "tool_context_mode": context_mode})
            rec = {
                "tool": "edit_inscription", "session": session, "case_id": case_id, "cell_id": cell_id,
                "args": args, "status": m.get("status"), "error": m.get("error"), "result_id": result_id,
                "call_index": call_index, "counted_call": True, "reused_from": None,
                "output_dir": str(out_dir), "composite_path": str(out_dir / "composite.png"),
                "raw_path": str(out_dir / "raw.png"), "diff_path": str(out_dir / "diff.png"),
                "time_s": m.get("time_s"), "peak_gpu_gib": m.get("peak_gpu_gib"),
                "output_sha256": m.get("output_sha256"), "spec_hash": sha256_bytes(json.dumps(args, sort_keys=True).encode()),
            }
            self._log(rec)
            return rec
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            self._log({"tool": "edit_inscription", "session": session, "case_id": case_id, "cell_id": cell_id,
                       "args": args, "status": "error", "error": err, "result_id": result_id,
                       "call_index": call_index, "counted_call": True, "reused_from": None,
                       "output_dir": str(out_dir), "time_s": round(time.perf_counter() - t0, 2)})
            return {"status": "error", "error": err, "result_id": result_id, "call_index": call_index,
                    "output_dir": str(out_dir), "counted_call": True}
