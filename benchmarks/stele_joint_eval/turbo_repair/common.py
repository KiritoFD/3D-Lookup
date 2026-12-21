"""Shared utilities for the Qwen-Image-2.1-Turbo repair experiments.

Coordinate convention: all xyxy boxes are full-page or ROI pixel coordinates,
x0/y0 inclusive, x1/y1 exclusive. Masks are ROI-local uint8 (0/255).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

RUN_ROOT = Path("/root/bagel_exp/qwen21_turbo_24h")
PAGES = {
    "FS159": "/root/Test/UniHIR/examples/FS_12_159_2.jpg",
    "FS138": "/root/Test/UniHIR/examples/FS_12_138_2.jpg",
}
LEDGERS = {
    "FS159": "/root/Test/results/demo_jobs/fed92f3822/ledger.json",
    "FS138": "/root/Test/results/demo_jobs/d9b8786cb2/ledger.json",
}
GT_CORRECTED = "/root/bagel_exp/gt_corrected.json"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_font(size: int):
    for fp in (
        "/root/Test/UniHIR/font/KaiXinSongA.ttf",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def crop_roi(img: Image.Image, roi_xyxy: list[int]) -> Image.Image:
    return img.crop(tuple(int(v) for v in roi_xyxy))


def box_to_1000(box_xyxy: list[int], ref_box: list[int]) -> list[int]:
    """Convert an absolute xyxy box to 0-1000 normalized coordinates inside ref_box."""
    rx0, ry0, rx1, ry1 = ref_box
    cw, ch = max(1, rx1 - rx0), max(1, ry1 - ry0)
    x0, y0, x1, y1 = box_xyxy
    return [
        int(round((x0 - rx0) / cw * 1000)),
        int(round((y0 - ry0) / ch * 1000)),
        int(round((x1 - rx0) / cw * 1000)),
        int(round((y1 - ry0) / ch * 1000)),
    ]


def pad_box(box_xyxy: list[int], pad: int, img_size: tuple[int, int]) -> list[int]:
    w, h = img_size
    x0, y0, x1, y1 = [int(v) for v in box_xyxy]
    return [max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)]


def make_locator_image(full_img: Image.Image, box_xyxy: list[int], mask_roi: np.ndarray | None = None,
                       roi_xyxy: list[int] | None = None) -> Image.Image:
    """Same-size locator map: original page dimmed + colored box (no TTF text)."""
    base = ImageOps.grayscale(full_img).convert("RGB")
    dim = Image.eval(base, lambda v: int(v * 0.55))
    ov = Image.new("RGBA", dim.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    if mask_roi is not None and roi_xyxy is not None:
        rx0, ry0, rx1, ry1 = [int(v) for v in roi_xyxy]
        m = Image.fromarray((mask_roi > 0).astype(np.uint8) * 255).resize((rx1 - rx0, ry1 - ry0), Image.Resampling.NEAREST)
        layer = Image.new("RGBA", dim.size, (0, 0, 0, 0))
        layer.paste(Image.new("RGBA", m.size, (255, 60, 60, 110)), (rx0, ry0), m)
        ov.alpha_composite(layer)
        dr = ImageDraw.Draw(ov)
    x0, y0, x1, y1 = [int(v) for v in box_xyxy]
    dr.rectangle([x0, y0, x1, y1], outline=(255, 40, 40, 255), width=4)
    return Image.alpha_composite(dim.convert("RGBA"), ov).convert("RGB")


def tone_match(generated: Image.Image, reference: Image.Image) -> Image.Image:
    """Robust luminance mean/std matching of generated to reference (same policy all arms)."""
    g = np.asarray(generated.convert("L"), dtype=np.float32)
    r = np.asarray(reference.convert("L"), dtype=np.float32)
    gm, gs = float(g.mean()), max(1.0, float(g.std()))
    rm, rs = float(r.mean()), max(1.0, float(r.std()))
    out = np.clip((g - gm) / gs * rs + rm, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="L").convert("RGB")


def _hard_mask_roi(edit_mask_roi: np.ndarray, protect_mask_roi: np.ndarray | None) -> np.ndarray:
    em = (edit_mask_roi > 0)
    if protect_mask_roi is not None:
        em = em & ~(protect_mask_roi > 0)
    return em


def compose_roi_to_full(
    source_full: Image.Image,
    generated_roi: Image.Image,
    roi_xyxy: list[int],
    edit_mask_roi: np.ndarray,
    protect_mask_roi: np.ndarray | None,
    *,
    feather: int = 4,
    apply_tone_match: bool = True,
) -> tuple[Image.Image, dict[str, Any]]:
    """Composite generated ROI back into full page using mask.

    Hard guarantee: pixels outside the edit mask (and all protected pixels) are
    byte-identical to the source. Feathering is applied only *inside* the edit
    mask (boundary alpha is reduced, never expanded outside).
    """
    rx0, ry0, rx1, ry1 = [int(v) for v in roi_xyxy]
    src = source_full.convert("RGB")
    roi_src = src.crop((rx0, ry0, rx1, ry1))
    rw, rh = roi_src.size
    gen = generated_roi.convert("RGB")
    if gen.size != (rw, rh):
        gen = gen.resize((rw, rh), Image.Resampling.LANCZOS)
    if apply_tone_match:
        gen_matched = tone_match(gen, roi_src)
    else:
        gen_matched = gen

    hard = _hard_mask_roi(edit_mask_roi, protect_mask_roi)
    mask_img = Image.fromarray((hard.astype(np.uint8) * 255), mode="L")
    if feather > 0:
        soft_img = mask_img.filter(ImageFilter.GaussianBlur(radius=feather))
    else:
        soft_img = mask_img
    alpha = (np.asarray(soft_img, dtype=np.float32) / 255.0) * hard.astype(np.float32)

    src_arr = np.asarray(src, dtype=np.float32).copy()
    gen_full = np.zeros_like(src_arr)
    gen_full[ry0:ry1, rx0:rx1] = np.asarray(gen_matched, dtype=np.float32)
    alpha_full = np.zeros(src_arr.shape[:2], dtype=np.float32)
    alpha_full[ry0:ry1, rx0:rx1] = alpha
    comp = np.clip(gen_full * alpha_full[..., None] + src_arr * (1.0 - alpha_full[..., None]), 0, 255).astype(np.uint8)
    out = Image.fromarray(comp, mode="RGB")

    # assertion: outside hard edit mask byte-identical; protected pixels unchanged
    diff = np.abs(comp.astype(np.int16) - np.asarray(src, dtype=np.int16)).max(axis=2)
    outside = np.ones_like(diff, dtype=bool)
    outside[ry0:ry1, rx0:rx1] = ~hard
    max_out = int(diff[outside].max()) if outside.any() else 0
    assert max_out == 0, f"pixels changed outside allowed mask: {max_out}"
    prot_changed = 0
    if protect_mask_roi is not None:
        prot_roi = protect_mask_roi > 0
        prot_changed = int((diff[ry0:ry1, rx0:rx1][prot_roi] > 0).sum())
        assert prot_changed == 0, f"protected pixels changed: {prot_changed}"
    changed = diff > 0
    meta = {
        "changed_pixels_total": int(changed.sum()),
        "changed_fraction_total": round(float(changed.mean()), 6),
        "changed_pixels_inside_mask": int((diff[ry0:ry1, rx0:rx1][hard] > 0).sum()) if hard.any() else 0,
        "outside_leakage_max_diff": max_out,
        "protected_pixels_changed": prot_changed,
        "tone_match": bool(apply_tone_match),
        "feather": feather,
    }
    return out, meta


def compose_full_to_full(
    source_full: Image.Image,
    generated_full: Image.Image,
    roi_xyxy: list[int],
    edit_mask_roi: np.ndarray,
    protect_mask_roi: np.ndarray | None,
    *,
    feather: int = 4,
    apply_tone_match: bool = True,
) -> tuple[Image.Image, dict[str, Any]]:
    """Full-page generated output: crop ROI region (after resize to source size) and paste via mask."""
    src = source_full.convert("RGB")
    gen = generated_full.convert("RGB")
    if gen.size != src.size:
        gen = gen.resize(src.size, Image.Resampling.LANCZOS)
    rx0, ry0, rx1, ry1 = [int(v) for v in roi_xyxy]
    gen_roi = gen.crop((rx0, ry0, rx1, ry1))
    return compose_roi_to_full(src, gen_roi, roi_xyxy, edit_mask_roi, protect_mask_roi,
                               feather=feather, apply_tone_match=apply_tone_match)


def target_box_in_roi(target_box_xyxy: list[int], roi_xyxy: list[int]) -> list[int]:
    rx0, ry0, rx1, ry1 = roi_xyxy
    tx0, ty0, tx1, ty1 = target_box_xyxy
    return [tx0 - rx0, ty0 - ry0, tx1 - rx0, ty1 - ry0]


def prompt_fixed_glyph(target_char: str, target_box_roi: list[int], roi_size: tuple[int, int],
                       *, context_mode: str = "global_plus_roi") -> str:
    """Fixed instruction C0 for glyph repair. Coordinates are normalized 0-1000 in ROI."""
    rw, rh = roi_size
    x0, y0, x1, y1 = target_box_roi
    b1000 = [int(round(x0 / rw * 1000)), int(round(y0 / rh * 1000)), int(round(x1 / rw * 1000)), int(round(y1 / rh * 1000))]
    head = "图 1 为整页碑刻参考，图 2 为需要编辑的原始局部图。" if context_mode in ("global_plus_roi", "global_plus_ref_plus_roi", "global_plus_locator_plus_roi") else "图 1 为需要编辑的原始局部图。"
    return (
        f"{head}只修复图 2 指定位置的残损字符，使其成为繁体汉字「{target_char}」。"
        "保留真实残存笔画、相邻完整文字和原有黑底白字拓印风格。"
        "输出与输入局部图相同构图的局部图，不添加边框、其他文字或现代印刷字体。"
        f"目标区域为局部图坐标 [{b1000[0]},{b1000[1]},{b1000[2]},{b1000[3]}]（归一化 0-1000）。"
    )


def prompt_fixed_background(region_box_roi: list[int], roi_size: tuple[int, int]) -> str:
    rw, rh = roi_size
    x0, y0, x1, y1 = region_box_roi
    b1000 = [int(round(x0 / rw * 1000)), int(round(y0 / rh * 1000)), int(round(x1 / rw * 1000)), int(round(y1 / rh * 1000))]
    return (
        "图 1 为待编辑的碑刻拓片局部（黑底白字阴刻）。"
        f"仅清理坐标 [{b1000[0]},{b1000[1]},{b1000[2]},{b1000[3]}]（归一化 0-1000）内的白色污染/裂纹/噪点，延续原有石面拓印纹理；"
        "不要补写任何汉字，不要改变周边笔画与构图。输出与输入相同构图的图像。"
    )


def adapt_prompt_polarity(text: str) -> str:
    """Adapt a normal rubbing-polarity prompt (white-on-black) to inverted input (black-on-white)."""
    s = text or ""
    reps = [
        ("黑底白字", "白底黑字"),
        ("白字黑底", "黑字白底"),
        ("白色污染", "深色污染"),
        ("白斑", "深色斑块"),
        ("白色噪点", "深色噪点"),
        ("白色裂纹", "深色裂纹"),
        ("粉笔", "深色污渍"),
        ("白色", "深色"),
        ("黑色石面", "白色石面"),
    ]
    for a, b in reps:
        s = s.replace(a, b)
    return s


def build_direct_prompt(
    arm: str,
    case: dict,
    *,
    base_arm: str | None = None,
    instruction: str | None = None,
    retry_note: str | None = None,
    use_caption_instruction: bool = False,
    polarity: str = "normal",
) -> str:
    """Concise direct prompt: tell the model the target char and let it mine the glyph from
    residual strokes / same-page references, with minimal negative constraints.
    polarity='normal' -> black background white glyph; 'inverted' -> white background black glyph.
    """
    plan = arm_image_plan(arm, case, base_arm)
    roles = plan["images"]
    target_char = case.get("target_char")
    is_bg = case.get("category") == "background" or not target_char
    roi = case["roi_xyxy"]
    rw, rh = int(roi[2] - roi[0]), int(roi[3] - roi[1])
    full_size = tuple(case.get("full_size") or ((1836, 1033) if case.get("page_id") == "FS159" else (1836, 1040)))
    tbox = case["target_bbox_xyxy"]
    pol = "白底黑字" if polarity == "inverted" else "黑底白字"
    pol_style = "白底黑字碑刻拓片" if polarity == "inverted" else "黑底白字拓片"
    ref_count = int(plan.get("n_refs", roles.count("refs")))
    desc: list[str] = []
    img_no = 0
    roi_no = None
    for r in roles:
        if r == "refs":
            for _ in range(ref_count):
                img_no += 1
                desc.append(f"图{img_no}为同碑完好同字参考（{pol}）")
            continue
        img_no += 1
        if r == "full":
            desc.append(f"图{img_no}为整页碑刻拓片（{pol}）")
        elif r == "locator":
            desc.append(f"图{img_no}为同尺寸定位图，仅用红框标出目标位置，不是拓片内容")
        elif r == "roi":
            roi_no = img_no
            desc.append(f"图{img_no}为待修复的局部图（{pol}）")
    intro = "；".join(desc) + "。"

    if use_caption_instruction and instruction:
        body = adapt_prompt_polarity(instruction) if polarity == "inverted" else instruction
        body = body.strip()[:320]
    elif is_bg:
        pollution = "深色污染/裂纹/噪点" if polarity == "inverted" else "白色污染/裂纹/噪点"
        if plan["output"] == "full":
            b = box_1000(tbox, full_size)
            body = (f"目标位置（图1坐标 [{b[0]},{b[1]},{b[2]},{b[3]}]，归一化 0-1000）是无字背景。"
                    f"请清除该处的{pollution}，恢复与周边连续的{pol}石面拓印纹理，不要生成任何汉字或改动相邻文字。只输出整页同构图图像。")
        else:
            rb = box_1000([tbox[0] - roi[0], tbox[1] - roi[1], tbox[2] - roi[0], tbox[3] - roi[1]], (rw, rh))
            body = (f"目标位置（图{roi_no}坐标 [{rb[0]},{rb[1]},{rb[2]},{rb[3]}]，归一化 0-1000）是无字背景。"
                    f"请清除该处的{pollution}，恢复与周边连续的{pol}石面拓印纹理，不要生成任何汉字或改动相邻文字。只输出与图{roi_no}相同构图的局部图。")
    else:
        if plan["output"] == "full":
            b = box_1000(tbox, full_size)
            body = (f"目标位置（图1坐标 [{b[0]},{b[1]},{b[2]},{b[3]}]，归一化 0-1000）的残损字应为繁体「{target_char}」。"
                    f"请从图1整页同字的写法以及该位置的残存笔画中发掘「{target_char}」的结构，把该位置补全为「{target_char}」，"
                    f"保持{pol_style}质感、笔画粗细和相邻文字不变。只输出整页同构图图像。")
        else:
            rb = box_1000([tbox[0] - roi[0], tbox[1] - roi[1], tbox[2] - roi[0], tbox[3] - roi[1]], (rw, rh))
            ref_phrase = "，并结合同碑完好参考字" if ref_count > 0 else ""
            body = (f"目标位置（图{roi_no}坐标 [{rb[0]},{rb[1]},{rb[2]},{rb[3]}]，归一化 0-1000）的残损字应为繁体「{target_char}」。"
                    f"请从图{roi_no}的残存笔画中发掘{ref_phrase}「{target_char}」的结构，把该位置补全为「{target_char}」，"
                    f"保持{pol_style}质感、笔画粗细和相邻文字不变。只输出与图{roi_no}相同构图的局部图。")
    if retry_note:
        body += f" {retry_note.strip()}"
    return intro + body


def box_1000(box_xyxy: list[int], ref_size: tuple[int, int]) -> list[int]:
    w, h = ref_size
    x0, y0, x1, y1 = [int(v) for v in box_xyxy]
    return [
        int(round(x0 / max(1, w) * 1000)), int(round(y0 / max(1, h) * 1000)),
        int(round(x1 / max(1, w) * 1000)), int(round(y1 / max(1, h) * 1000)),
    ]


def arm_image_plan(arm: str, case: dict, base_arm: str | None = None) -> dict[str, Any]:
    """Return ordered image roles for an arm.

    Roles are explicit so multi-image ordering can be asserted in tests and in
    input_images.json. The last image always defines output aspect ratio.
    """
    a = base_arm if arm in ("L4", "C0", "C1", "C2", "T1", "T2") and base_arm else arm
    refs = list(case.get("reference_paths") or [])
    if a == "F0":
        return {"images": ["full"], "output": "full", "context_mode": "full_page"}
    if a == "F1":
        return {"images": ["full", "locator"], "output": "full", "context_mode": "full_page"}
    if a == "L0":
        return {"images": ["roi"], "output": "roi", "context_mode": "roi_only"}
    if a == "L1":
        return {"images": ["full", "roi"], "output": "roi", "context_mode": "global_plus_roi"}
    if a == "L2":
        return {"images": ["full", "locator", "roi"], "output": "roi", "context_mode": "global_plus_roi"}
    if a == "L3":
        if not refs:
            return {"images": ["full", "roi"], "output": "roi", "context_mode": "global_plus_roi",
                    "fallback_no_reference": True, "n_refs": 0}
        return {"images": ["full", "refs", "roi"], "output": "roi", "context_mode": "global_plus_ref_plus_roi",
                "n_refs": len(refs)}
    raise ValueError(f"unknown image arm: {arm} (base={base_arm})")


def build_edit_prompt(
    arm: str,
    case: dict,
    *,
    base_arm: str | None = None,
    instruction: str | None = None,
    retry_note: str | None = None,
    use_caption_instruction: bool = False,
) -> str:
    """Build the exact text prompt for an arm/case (C0 fixed or C1 caption)."""
    plan = arm_image_plan(arm, case, base_arm)
    roles = plan["images"]
    target_char = case.get("target_char")
    category = case.get("category")
    is_bg = category == "background" or not target_char
    roi = case["roi_xyxy"]
    rw, rh = int(roi[2] - roi[0]), int(roi[3] - roi[1])
    full_size = tuple(case.get("full_size") or ((1836, 1033) if case.get("page_id") == "FS159" else (1836, 1040)))
    tbox = case["target_bbox_xyxy"]
    # role description for each condition image
    n = len(roles)
    ref_count = int(plan.get("n_refs", roles.count("refs")))
    desc: list[str] = []
    img_no = 0
    roi_no = None
    for r in roles:
        if r == "refs":
            for _ in range(ref_count):
                img_no += 1
                desc.append(f"图{img_no}为同碑完好字参考（仅参考笔画与拓印风格，不是待编辑目标）")
            continue
        img_no += 1
        if r == "full":
            desc.append(f"图{img_no}为整页碑刻拓片（黑底白字）")
        elif r == "locator":
            desc.append(f"图{img_no}为同尺寸定位图，仅用红色框/红色半透明区域指示待修复位置，不是拓片内容")
        elif r == "roi":
            roi_no = img_no
            desc.append(f"图{img_no}为需要编辑的原始局部图（黑底白字）")
    assert roi_no is not None or plan["output"] == "full"
    intro = "；".join(desc) + "。"

    if use_caption_instruction and instruction:
        body = instruction.strip()
        if len(body) > 320:
            body = body[:320]
    elif is_bg:
        if plan["output"] == "full":
            b = box_1000(tbox, full_size)
            body = (f"仅清理图1坐标 [{b[0]},{b[1]},{b[2]},{b[3]}]（归一化 0-1000）内的白色污染/裂纹/噪点，"
                    "延续原有石面拓印纹理；不要补写任何汉字，不要改变周边笔画与构图。输出整页同构图图像。")
        else:
            rb = box_1000([tbox[0] - roi[0], tbox[1] - roi[1], tbox[2] - roi[0], tbox[3] - roi[1]], (rw, rh))
            body = (f"仅清理图{roi_no}坐标 [{rb[0]},{rb[1]},{rb[2]},{rb[3]}]（归一化 0-1000）内的白色污染/裂纹/噪点，"
                    f"延续原有石面拓印纹理；不要补写任何汉字，不要改变周边笔画与构图。输出与图{roi_no}相同构图的图像。")
    else:
        if plan["output"] == "full":
            b = box_1000(tbox, full_size)
            body = (f"只修复图1坐标 [{b[0]},{b[1]},{b[2]},{b[3]}]（归一化 0-1000）处的残损字符，使其成为繁体汉字「{target_char}」。"
                    "保留真实残存笔画、相邻完整文字和原有黑底白字拓印风格；不要改动其他位置，不添加边框、其他文字或现代印刷字体。输出整页同构图图像。")
        else:
            rb = box_1000([tbox[0] - roi[0], tbox[1] - roi[1], tbox[2] - roi[0], tbox[3] - roi[1]], (rw, rh))
            body = (f"只修复图{roi_no}坐标 [{rb[0]},{rb[1]},{rb[2]},{rb[3]}]（归一化 0-1000）处的残损字符，使其成为繁体汉字「{target_char}」。"
                    "保留真实残存笔画、相邻完整文字和原有黑底白字拓印风格；不要改动其他位置，不添加边框、其他文字或现代印刷字体。"
                    f"输出与图{roi_no}相同构图的局部图。")
    if retry_note:
        body += f" 复核意见：{retry_note.strip()}"
    return intro + body
