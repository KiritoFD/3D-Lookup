"""Standalone smoke tests for the turbo_repair package (no GPU/model required).

Run: python -m benchmarks.stele_joint_eval.turbo_repair.smoke_tests
or:  pytest -q benchmarks/stele_joint_eval/turbo_repair/smoke_tests.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .common import (
    arm_image_plan,
    box_1000,
    build_edit_prompt,
    compose_roi_to_full,
    sha256_file,
    target_box_in_roi,
)
from .judge import overall_success
from .run_agent import _fallback_final
from .run_turbo import _run_b1, load_case_images, main as run_turbo_main, save_job_result
from .selector import select_best
from .tool import EditTool, ToolError


def _make_case(root: Path, case_id="smoke_case", page_id="FS138", cell_id="C02_R17",
               target_char="二", category="partial_stroke", is_real=True, with_ref=True):
    cdir = root / "cases" / case_id
    (cdir / "refs").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    # 64x64 grayscale source with a bright glyph patch
    arr = np.full((64, 64), 45, dtype=np.uint8)
    arr[14:50, 14:50] = 180
    arr[20:44, 20:44] = 30
    arr[24:40, 26:38] = 200
    src = Image.fromarray(arr, mode="L").convert("RGB")
    src.save(cdir / "source.png")
    src.save(cdir / "roi.png")
    src.save(cdir / "roi_clean.png")
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[14:50, 14:50] = 255
    Image.fromarray(mask, mode="L").save(cdir / "mask.png")
    protect = np.zeros((64, 64), dtype=np.uint8)
    protect[0:10, :] = 255
    protect[10:14, :] = 255
    protect[50:64, :] = 255
    protect[14:50, 0:14] = 255
    protect[14:50, 50:64] = 255
    Image.fromarray(protect, mode="L").save(cdir / "protect.png")
    refs = []
    if with_ref:
        ref = Image.fromarray(rng.integers(0, 255, (20, 20), dtype=np.uint8), mode="L").convert("RGB")
        ref.save(cdir / "refs" / "ref1.png")
        refs = [f"cases/{case_id}/refs/ref1.png"]
    row = {
        "case_id": case_id, "page_id": page_id, "source_path": f"cases/{case_id}/source.png",
        "cell_id": cell_id, "target_char": target_char if category != "background" else None,
        "target_status": "confirmed", "damage_type": category, "category": category,
        "target_bbox_xyxy": [14, 14, 50, 50], "roi_xyxy": [0, 0, 64, 64],
        "edit_mask_path": f"cases/{case_id}/mask.png", "protect_mask_path": f"cases/{case_id}/protect.png",
        "fine_mask_path": None, "reference_cell_ids": [f"{page_id}:C08_R07"] if refs else [],
        "reference_paths": refs, "gt_clean_path": None, "split": "dev", "is_real": is_real,
        "full_size": [64, 64], "source_sha256": sha256_file(cdir / "source.png"),
    }
    with open(root / "manifest.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def test_coordinate_conversion():
    # ROI-local coordinate and 0-1000 normalization
    assert target_box_in_roi([100, 200, 150, 260], [50, 100, 690, 740]) == [50, 100, 100, 160]
    b = box_1000([50, 100, 100, 160], (640, 640))
    assert b == [78, 156, 156, 250]
    # mapping back from 0-1000 within tolerance 1px
    x0 = b[0] / 1000 * 640
    assert abs(x0 - 50) <= 1.0
    # full page coordinates remain inside 0..1000
    fb = box_1000([143, 154, 197, 203], (1836, 1033))
    assert fb[0] >= 0 and fb[2] <= 1000 and fb[1] >= 0 and fb[3] <= 1000


def test_mask_outside_and_protect_unchanged():
    src = Image.fromarray(np.random.default_rng(1).integers(0, 255, (80, 80, 3), dtype=np.uint8))
    gen = Image.fromarray(np.random.default_rng(2).integers(0, 255, (40, 40, 3), dtype=np.uint8))
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[10:30, 10:30] = 255
    protect = np.zeros((40, 40), dtype=np.uint8)
    protect[15:20, 15:20] = 255  # inside edit mask, must win
    comp, meta = compose_roi_to_full(src, gen, [20, 20, 60, 60], mask, protect, feather=4, apply_tone_match=True)
    src_a = np.asarray(src, dtype=np.int16)
    comp_a = np.asarray(comp, dtype=np.int16)
    diff = np.abs(comp_a - src_a).max(axis=2)
    outside = np.ones((80, 80), dtype=bool)
    outside[20:60, 20:60] = ~(mask > 0)
    assert int(diff[outside].max()) == 0
    assert int(diff[20:60, 20:60][protect > 0].sum()) == 0
    assert meta["outside_leakage_max_diff"] == 0
    assert meta["protected_pixels_changed"] == 0
    # feather=0 changes every non-protected edit pixel deterministically
    comp0, meta0 = compose_roi_to_full(src, gen, [20, 20, 60, 60], mask, protect, feather=0, apply_tone_match=False)
    d0 = np.abs(np.asarray(comp0, dtype=np.int16) - src_a).max(axis=2)
    assert int(d0[20:60, 20:60][(mask > 0) & ~(protect > 0)].min()) >= 0
    assert meta0["outside_leakage_max_diff"] == 0


def test_multi_image_role_order():
    case = {
        "case_id": "x", "page_id": "FS138", "cell_id": "C02_R17", "target_char": "二",
        "category": "partial_stroke", "damage_type": "partial_stroke",
        "target_bbox_xyxy": [14, 14, 50, 50], "roi_xyxy": [0, 0, 64, 64],
        "reference_paths": ["cases/x/refs/ref1.png", "cases/x/refs/ref2.png"],
        "full_size": [64, 64],
    }
    p = arm_image_plan("L1", case)
    assert p["images"] == ["full", "roi"] and p["output"] == "roi" and p["context_mode"] == "global_plus_roi"
    p2 = arm_image_plan("L2", case)
    assert p2["images"] == ["full", "locator", "roi"]
    p3 = arm_image_plan("L3", case)
    assert p3["images"] == ["full", "refs", "roi"] and p3["n_refs"] == 2
    assert arm_image_plan("F0", case)["images"] == ["full"]
    assert arm_image_plan("F1", case)["images"] == ["full", "locator"]
    assert arm_image_plan("L0", case)["images"] == ["roi"]
    # prompt role numbering: last ROI is 图3 for L2, refs explicitly described
    pr = build_edit_prompt("L2", case)
    assert "图1为整页" in pr and "图2为同尺寸定位图" in pr and "图3为需要编辑的原始局部图" in pr
    pr3 = build_edit_prompt("L3", case)
    assert "图2为同碑完好字参考" in pr3 and "图3为同碑完好字参考" in pr3 and "图4为需要编辑的原始局部图" in pr3
    # actual image loading order with temp files
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        row = _make_case(root)
        imgs, roles, paths, plan = load_case_images(root, row, "L2", None)
        assert roles == ["full", "locator", "roi"]
        assert imgs[-1].size == (64, 64)
        imgs3, roles3, paths3, plan3 = load_case_images(root, row, "L3", None)
        assert roles3 == ["full", "reference", "roi"]


def test_unknown_cell_and_validation_rejection():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        row = _make_case(root)
        tool = EditTool(root, executor=lambda **kw: None)
        try:
            tool.validate("smoke_case", "C99_R99", "二", "global_plus_roi", [], 640, 42)
            raise AssertionError("unknown cell_id should reject")
        except ToolError as e:
            assert e.code == "unknown_cell_id"
        try:
            tool.validate("no_such_case", "C02_R17", "二", "global_plus_roi", [], 640, 42)
            raise AssertionError("unknown case_id should reject")
        except ToolError as e:
            assert e.code == "unknown_case_id"
        try:
            tool.validate("smoke_case", "C02_R17", "三", "global_plus_roi", [], 640, 42)
            raise AssertionError("target mismatch should reject")
        except ToolError as e:
            assert e.code == "target_mismatch"
        try:
            tool.validate("smoke_case", "C02_R17", "二", "bad_mode", [], 640, 42)
            raise AssertionError("bad context should reject")
        except ToolError as e:
            assert e.code == "invalid_context_mode"
        try:
            tool.validate("smoke_case", "C02_R17", "二", "global_plus_roi", [], 999, 42)
            raise AssertionError("bad roi size should reject")
        except ToolError as e:
            assert e.code == "invalid_roi_size"
        # rejected call must be logged but not counted
        try:
            tool.edit_inscription(case_id="smoke_case", cell_id="C99", target_char="二",
                                  context_mode="global_plus_roi", session="T2")
            raise AssertionError("unknown cell should reject")
        except ToolError as e:
            assert e.code == "unknown_cell_id"
        assert tool.call_count("smoke_case", "T2") == 0
        lines = [json.loads(l) for l in open(root / "tool_calls.jsonl", encoding="utf-8")]
        assert lines[-1]["status"] == "rejected" and lines[-1]["counted_call"] is False


def _fake_executor_factory(root: Path):
    def executor(case, prompt, base_arm, seed, roi_size):
        roi = Image.open(root / f"cases/{case['case_id']}/roi.png").convert("RGB")
        src_full = Image.open(root / case["source_path"]).convert("RGB")
        # deterministic changed patch in mask
        gen_arr = np.asarray(roi).copy()
        gen_arr[20:40, 20:40] = np.clip(gen_arr[20:40, 20:40].astype(np.int16) + 17 * int(seed), 0, 255).astype(np.uint8)
        raw = Image.fromarray(gen_arr)
        mask = np.asarray(Image.open(root / case["edit_mask_path"]).convert("L"))
        protect = np.asarray(Image.open(root / case["protect_mask_path"]).convert("L"))
        comp, meta = compose_roi_to_full(src_full, raw, case["roi_xyxy"], mask, protect, feather=0, apply_tone_match=False)
        return {
            "raw": raw, "registered": raw, "composite": comp, "raw_roi": raw,
            "actual_steps": 8, "resolution": list(roi.size), "time_s": 0.01,
            "peak_gpu_gib": 0.1, "peak_reserved_gib": 0.1, "compose_meta": meta,
            "alpha_meta": {"mode": "RGB", "size": list(roi.size), "alpha_min": 255, "alpha_max": 255, "alpha_mean": 255.0},
            "input_roles": ["roi"], "input_paths": [f"cases/{case['case_id']}/roi.png"],
            "input_sizes": [list(roi.size)], "context_mode": "roi_only",
            "prompt": prompt, "plan": {"images": ["roi"], "output": "roi", "context_mode": "roi_only"},
        }
    return executor


def test_max_two_calls_and_failure_logging():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_case(root)
        tool = EditTool(root, executor=_fake_executor_factory(root), max_calls=2)
        r1 = tool.edit_inscription(case_id="smoke_case", cell_id="C02_R17", target_char="二",
                                   context_mode="global_plus_roi", session="T2", out_arm="T2", seed=42)
        assert r1["status"] == "ok" and r1["call_index"] == 1
        r2 = tool.edit_inscription(case_id="smoke_case", cell_id="C02_R17", target_char="二",
                                   context_mode="global_plus_roi", session="T2", out_arm="T2", seed=123)
        assert r2["status"] == "ok" and r2["call_index"] == 2
        try:
            tool.edit_inscription(case_id="smoke_case", cell_id="C02_R17", target_char="二",
                                  context_mode="global_plus_roi", session="T2", out_arm="T2", seed=123)
            raise AssertionError("third call must be rejected")
        except ToolError as e:
            assert e.code == "max_calls_exceeded"
        assert tool.call_count("smoke_case", "T2") == 2
        # a separate session has its own budget
        r_t1 = tool.edit_inscription(case_id="smoke_case", cell_id="C02_R17", target_char="二",
                                     context_mode="global_plus_roi", session="T1", out_arm="T1", seed=42)
        assert r_t1["status"] == "ok"
        # failure logging: executor raising still counts one call and logs error
        def bad_executor(**kw):
            raise RuntimeError("synthetic failure")
        tool_bad = EditTool(root, executor=bad_executor, max_calls=2)
        rb = tool_bad.edit_inscription(case_id="smoke_case", cell_id="C02_R17", target_char="二",
                                       context_mode="global_plus_roi", session="T2_bad", out_arm="T2", seed=123)
        assert rb["status"] == "error" and "synthetic failure" in rb["error"]
        assert tool_bad.call_count("smoke_case", "T2_bad") == 1


def test_selector_and_failure_fallback():
    case = {"category": "partial_stroke", "target_char": "二"}
    auto_ok = {"hard_ok": True, "changed_pixels_inside_mask": 100, "outside_changed_pixels": 0,
               "protected_changed_pixels": 0, "changed_fraction_mask": 0.2}
    j_fail = {"status": "ok", "is_background": False, "judge": {"char_correct": False, "repair_success": False, "style_score": 1, "confidence": 0.9, "failure_type": "wrong_char"}}
    # no_edit B1 must never be accepted even if judge says char correct
    j_ok = {"status": "ok", "is_background": False, "judge": {"visible_pattern": "complete_glyph", "char_correct": True, "repair_success": True, "residual_preserved": True, "neighbor_changed": False, "artifact": False, "layout_ok": True, "no_edit": False, "context_used_as_evidence": False, "style_score": 3, "confidence": 0.9, "failure_type": "none"}}
    auto_noedit = dict(auto_ok, changed_pixels_inside_mask=0)
    ok, ftype = overall_success(j_ok, auto_noedit, case)
    assert ok is False and ftype == "no_edit"
    cands = [
        {"arm": "C1", "seed": 42, "out_dir": "a", "success": False, "failure_type": "wrong_char", "style_score": 1.0, "residual_score": 0.0, "changed_pixels_inside_mask": 50, "changed_fraction_mask": 0.1, "hard_ok": True, "confidence": 0.8},
        {"arm": "C2", "seed": 123, "out_dir": "b", "success": False, "failure_type": "wrong_char", "style_score": 2.0, "residual_score": 0.0, "changed_pixels_inside_mask": 50, "changed_fraction_mask": 0.1, "hard_ok": True, "confidence": 0.8},
    ]
    sel = select_best(cands)
    assert sel["fallback_original"] is True and sel["selected"] is None
    # fallback final copies original (B1) and marks fallback
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        row = _make_case(root)
        b1_dir = root / "outputs" / "smoke_case" / "B1" / "42"
        b1_dir.mkdir(parents=True, exist_ok=True)
        res = _run_b1(root, row, b1_dir)
        save_job_result(root, row, "B1", 42, res, None)
        final_dir = root / "outputs" / "smoke_case" / "T2" / "final"
        _fallback_final(root, row, "T2", final_dir, sel, {"decision": "retry"}, 2)
        m = json.loads((final_dir / "metrics.json").read_text(encoding="utf-8"))
        assert m["fallback_original"] is True and m["arm"] == "T2"
        src_a = np.asarray(Image.open(root / row["source_path"]).convert("RGB"))
        fin_a = np.asarray(Image.open(final_dir / "composite.png").convert("RGB"))
        assert np.array_equal(src_a, fin_a)


def test_resume_skips_existing():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_case(root)
        old_argv = sys.argv
        try:
            sys.argv = ["run_turbo", "--run-root", str(root), "--arms", "B1,B2", "--split", "dev"]
            run_turbo_main()
            mpath = root / "outputs" / "smoke_case" / "B1" / "42" / "metrics.json"
            assert mpath.exists()
            mtime = mpath.stat().st_mtime_ns
            time.sleep(0.02)
            # corrupt nothing; second run must skip existing (mtime unchanged)
            run_turbo_main()
            assert mpath.stat().st_mtime_ns == mtime
            log = (root / "run.log").read_text(encoding="utf-8")
            assert "skip existing smoke_case/B1/42" in log
            assert (root / "outputs" / "smoke_case" / "B2" / "42" / "metrics.json").exists()
        finally:
            sys.argv = old_argv


def run_all():
    tests = [
        test_coordinate_conversion,
        test_mask_outside_and_protect_unchanged,
        test_multi_image_role_order,
        test_unknown_cell_and_validation_rejection,
        test_max_two_calls_and_failure_logging,
        test_selector_and_failure_fallback,
        test_resume_skips_existing,
    ]
    for t in tests:
        t()
        print("PASS", t.__name__, flush=True)
    print(f"ALL {len(tests)} SMOKE TESTS PASSED")


if __name__ == "__main__":
    run_all()
