"""Test [RAW | MILD | REF_GLYPH] compare_glyph tail verifier (zero hardcoding, strict negative controls!).

Checks BOTH:
  - True candidate from qwen27 prefix LM ('駕') on real FS159 C29 '駕' -> expect True!
  - Wrong distractor candidate ('帖', '乘', '史') on real FS159 C29 '駕' -> expect False!
  - True candidate ('駕') on 4 real blank/chalk negative patches -> expect False!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.restore_demo.server import _safe_chat_json


def _load_cjk_font(size: int):
    for fp in (
        str(REPO_ROOT / "UniHIR" / "font" / "KaiXinSongA.ttf"),
        str(REPO_ROOT / "UniHIR" / "font" / "TH-Tshyn-P0.ttf"),
        "/root/Test/UniHIR/font/KaiXinSongA.ttf",
        "/root/Test/UniHIR/font/TH-Tshyn-P0.ttf",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/msyh.ttc",
    ):
        if not Path(fp).exists():
            continue
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            continue
    return ImageFont.load_default()


def render_compare_glyph(img: Image.Image, bb: list[int], ref_ch: str, *, zoom: float = 3.0) -> Image.Image:
    w, h = img.size
    x0, y0, x1, y1 = [int(v) for v in bb]
    bw, bh = max(12, x1 - x0), max(12, y1 - y0)
    px, py = max(10, int(bw * 0.55)), max(10, int(bh * 0.55))
    cx0, cy0, cx1, cy1 = max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)
    raw = img.crop((cx0, cy0, cx1, cy1)).convert("RGB")
    mild = ImageOps.autocontrast(raw.convert("L"), cutoff=0.2).convert("RGB")
    zw, zh = int(round(raw.width * zoom)), int(round(raw.height * zoom))
    sep, hdr = 10, 28
    canvas = Image.new("RGB", (zw * 3 + sep * 2, zh + hdr), (18, 20, 26))
    d = ImageDraw.Draw(canvas)
    f_hdr = _load_cjk_font(16)
    f_ref = _load_cjk_font(int(round(min(bw, bh) * zoom * 0.88)))
    for i, (nm, p_im) in enumerate([("RAW", raw), ("BOX", mild)]):
        ox = i * (zw + sep)
        rz = p_im.resize((zw, zh), Image.Resampling.LANCZOS)
        if i == 1:
            rd = ImageDraw.Draw(rz)
            rd.rectangle(
                [(x0 - cx0) * zoom, (y0 - cy0) * zoom, (x1 - cx0) * zoom, (y1 - cy0) * zoom],
                outline=(60, 245, 165), width=2,
            )
        canvas.paste(rz, (ox, hdr))
        d.text((ox + 8, 5), nm, fill=(255, 224, 110), font=f_hdr)

    # Third panel: crisp rendered white-on-black carved reference glyph at EXACT target scale!
    ox = 2 * (zw + sep)
    ref_p = Image.new("RGB", (zw, zh), (16, 18, 22))
    rd = ImageDraw.Draw(ref_p)
    gx0, gy0 = int(round((x0 - cx0) * zoom)), int(round((y0 - cy0) * zoom))
    gx1, gy1 = int(round((x1 - cx0) * zoom)), int(round((y1 - cy0) * zoom))
    rd.rectangle([gx0, gy0, gx1, gy1], outline=(60, 245, 165), width=1)
    tb = rd.textbbox((0, 0), ref_ch, font=f_ref)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tx = (gx0 + gx1 - tw) // 2 - tb[0]
    ty = (gy0 + gy1 - th) // 2 - tb[1]
    rd.text((tx, ty), ref_ch, fill=(242, 242, 245), font=f_ref)
    canvas.paste(ref_p, (ox, hdr))
    d.text((ox + 8, 5), f"REF:{ref_ch}", fill=(255, 224, 110), font=f_hdr)
    return canvas


def main() -> None:
    q4_key = Path("/root/Test/demo/restore_demo/.qwen4.key").read_text(encoding="utf-8").strip()
    im159 = Image.open("/root/Test/UniHIR/examples/FS_12_159_2.jpg").convert("RGB")
    im138 = Image.open("/root/Test/UniHIR/examples/FS_12_138_2.jpg").convert("RGB")
    out_dir = Path("/root/Test/results/v9_bench")
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = [
        ("POS_jia_on_jia", im159, [72, 636, 129, 701], "駕", True),
        ("NEG_tie_on_jia", im159, [72, 636, 129, 701], "帖", False),
        ("NEG_cheng_on_jia", im159, [72, 636, 129, 701], "乘", False),
        ("NEG_jia_on_chalk1", im159, [75, 720, 125, 770], "駕", False),
        ("NEG_jia_on_chalk2", im159, [75, 780, 125, 830], "駕", False),
        ("NEG_jia_on_blank", im159, [1740, 490, 1790, 540], "駕", False),
        ("NEG_jia_on_138_bot", im138, [35, 795, 87, 845], "駕", False),
    ]
    registry = {
        "qwen27": ("http://127.0.0.1:8004/v1", "/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf", ""),
        "qwen4": ("http://127.0.0.1:18000/v1", "qwen4-35b-a3b", q4_key),
    }
    res = {}
    for bk, (ep, md, ak) in registry.items():
        print(f"\n=== COMPARE_GLYPH [{bk}] ===", flush=True)
        rows = []
        for nm, im, bb, ch, exp in cases:
            panel = render_compare_glyph(im, bb, ch, zoom=3.0)
            if bk == "qwen27" and nm == "POS_jia_on_jia":
                panel.save(out_dir / "compare_glyph_jia.png")
            if bk == "qwen27" and nm == "NEG_tie_on_jia":
                panel.save(out_dir / "compare_glyph_tie_distractor.png")
            r = _safe_chat_json(
                ep, md,
                f"图中从左到右：RAW（原图）| BOX（绿框目标字位）| REF:{ch}（同比例标准参考字「{ch}」）。\n"
                f"请逐部位对比 BOX 绿框内的**真实风化白笔画**与右侧参考字「{ch}」的**上下/左右主骨架**是否相容：\n"
                "- 若主笔画位置吻合（即使有风化断笔/石纹噪点），填 `compatible: true`；\n"
                "- 若只是随机麻点/空白，或主笔画结构明显冲突（如左图结构与「{ch}」不符），必须填 `compatible: false`。\n"
                '只输出单个JSON：{"parts_match":"简短逐部位对比","compatible":false,"conf":0.0}',
                panel, max_tokens=180, api_key=ak,
            )
            cp = bool(r.get("compatible"))
            ok = (cp == exp)
            print(f"  {nm:20s} compat={cp} (exp={exp}) ok={ok} conf={r.get('conf')} match={str(r.get('parts_match') or '')[:80]}", flush=True)
            rows.append({"case": nm, "ch": ch, "expect": exp, "compat": cp, "ok": ok, "conf": r.get("conf"), "parts_match": r.get("parts_match")})
        print(f"  ==> {bk}: {sum(x['ok'] for x in rows)}/{len(rows)}", flush=True)
        res[bk] = rows
    (out_dir / "compare_glyph_eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
