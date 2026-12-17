"""Run UniHIR analysis_only / caption_only and evaluate against unified 3D-Lookup GT without generating images."""

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "UniHIR"))

from benchmarks.inscription_understanding.schema import (  # noqa: E402
    RegionAnalysisRecord,
    evaluate_predictions,
    parse_caption_json_to_records,
    parse_text_merge_to_records,
)


CAPTION_PROMPT = (
    "请分析图中碑刻的破损区域（包括残损文字与无字区域的裂纹、石花、剥落），"
    "严格以 JSON 数组输出每个区域的字段："
    '[{"bbox":[x1,y1,x2,y2],"character":"","damage_type":"","remaining_strokes":"","missing_strokes":"","repair_instruction":""}]。'
    "未知字段请留空字符串，不要输出其它解释。"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["analysis_only", "caption_only", "eval"])
    parser.add_argument("--image", help="Path to damaged stele image")
    parser.add_argument("--model-path", default=str(REPO_ROOT / "UniHIR" / "UniHIR"))
    parser.add_argument("--gt-json", help="Optional unified GT JSON list for evaluation")
    parser.add_argument("--pred-json", help="Prediction JSON for --mode eval")
    parser.add_argument("--output", required=True)
    parser.add_argument("--ref-count", type=int, default=6)
    parser.add_argument("--residency", default="expert", choices=["expert", "legacy"])
    parser.add_argument("--max-mem-per-gpu", default="20GiB")
    parser.add_argument("--stele-manifest", default="", help="Optional manifest.json for batch evaluation over core steles")
    parser.add_argument("--core-only", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "eval":
        preds = [RegionAnalysisRecord.from_dict(r) for r in json.loads(Path(args.pred_json).read_text(encoding="utf-8"))]
        gts = [RegionAnalysisRecord.from_dict(r) for r in json.loads(Path(args.gt_json).read_text(encoding="utf-8"))]
        metrics = evaluate_predictions(preds, gts)
        out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(metrics, ensure_ascii=False), flush=True)
        return

    from utils import UniHIRInferencer, invert_image, load_model  # noqa: E402

    model, tok, vae, vt, vtg, vitt, ntid = load_model(
        args.model_path, residency=args.residency, max_mem_per_gpu=args.max_mem_per_gpu
    )
    inf = UniHIRInferencer(model, vae, tok, vt, vtg, vitt, ntid)

    if args.stele_manifest:
        mpath = Path(args.stele_manifest)
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        if args.core_only:
            manifest = [m for m in manifest if m.get("is_core")]
        batch_out = []
        for m in manifest:
            sid = m["stele_id"]
            img_path = mpath.parent / "public" / sid / "ortho_2d.png"
            src = Image.open(img_path).convert("RGB")
            internal = invert_image(src)
            t0 = time.perf_counter()
            if args.mode == "analysis_only":
                res = inf.analysis_only(internal, reflection_count=args.ref_count)
                records = parse_text_merge_to_records(res["text_merge"], src.size)
                raw_text = res["text_merge"]
            else:
                raw_text = inf.caption_only(internal, CAPTION_PROMPT, max_length=2048)
                records = parse_caption_json_to_records(raw_text)
            batch_out.append({
                "stele_id": sid,
                "category": m.get("category"),
                "seconds": round(time.perf_counter() - t0, 2),
                "records": [r.to_dict() for r in records],
                "raw_text": raw_text,
            })
            print(f"[unihir-{args.mode}] {sid}: {len(records)} records ({batch_out[-1]['seconds']}s)", flush=True)
        out_path.write_text(json.dumps(batch_out, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    src = Image.open(args.image).convert("RGB")
    internal = invert_image(src)

    t0 = time.perf_counter()
    if args.mode == "analysis_only":
        res = inf.analysis_only(internal, reflection_count=args.ref_count)
        records = parse_text_merge_to_records(res["text_merge"], src.size)
        raw_text = res["text_merge"]
    else:
        raw_text = inf.caption_only(internal, CAPTION_PROMPT, max_length=2048)
        records = parse_caption_json_to_records(raw_text)
    seconds = round(time.perf_counter() - t0, 2)

    payload = {
        "mode": args.mode,
        "image": args.image,
        "seconds": seconds,
        "records": [r.to_dict() for r in records],
        "raw_text": raw_text,
    }
    if args.gt_json:
        gts = [RegionAnalysisRecord.from_dict(r) for r in json.loads(Path(args.gt_json).read_text(encoding="utf-8"))]
        payload["metrics"] = evaluate_predictions(records, gts)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"mode": args.mode, "count": len(records), "seconds": seconds}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
