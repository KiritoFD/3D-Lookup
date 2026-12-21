"""Build the Stele Damage Simulator v1 dataset (TTF clean glyphs + real texture/damage features).

Default: 32,000 samples (25,600 train / 3,200 val / 3,200 test; 75% 128x128, 25% 256x256),
10% intact / 60% single-damage / 30% composite, severity bins 25/35/20/10 over damaged samples.
Splits are grouped by font family, source stele page (train FS159 / val+test FS138) and
HDR28K source-crop groups.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .simulator import (
    DAMAGE_TYPES,
    FONT_SPLITS,
    FONTS,
    Library,
    build_page_textures,
    font_charset,
    generate_sample,
    save_sample,
)

GT_CORRECTED = "/root/bagel_exp/gt_corrected.json"
LEDGERS = {
    "FS159": "/root/Test/results/demo_jobs/fed92f3822/ledger.json",
    "FS138": "/root/Test/results/demo_jobs/d9b8786cb2/ledger.json",
}

_WORKER = {}


def load_charset() -> list[str]:
    chars = set()
    try:
        gt = json.loads(Path(GT_CORRECTED).read_text(encoding="utf-8"))["pages"]
        for p, v in gt.items():
            for _, ch in v["gt"].items():
                if ch and len(ch) == 1:
                    chars.add(ch)
    except Exception:
        pass
    for p, path in LEDGERS.items():
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            for c in d["cells"]:
                a = c.get("alignment") or {}
                ch = a.get("source_character") or a.get("character") or ""
                if len(ch) == 1:
                    chars.add(ch)
        except Exception:
            pass
    # fallback common chars if files unavailable
    if len(chars) < 50:
        chars.update("佛說心經觀自在菩薩行深般若波羅蜜多時照見五蘊皆空度一切苦厄舍利子色不異空空不異色")
    return sorted(chars)


def _seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:8]
    return int(h, 16) % (2 ** 31 - 1)


def make_pages(split: str, n_pages: int, base_seed: int, texture_mode: str, charset: list[str]) -> list[dict]:
    pages = []
    fonts = FONT_SPLITS[split]
    for i in range(n_pages):
        rng = np.random.default_rng(_seed(base_seed, split, "page", i))
        font = fonts[i % len(fonts)]
        fchars = font_charset(font, charset)
        if not fchars:
            raise RuntimeError(f"font {font} supports none of the charset")
        page = {
            "page_id": f"{split}_p{i:04d}",
            "split": split,
            "font": font,
            "charset_size": len(fchars),
            "texture_mode": texture_mode,
            "texture_seed": _seed(base_seed, split, "tex", i),
            "ref_seed": _seed(base_seed, split, "ref", i),
            "tex_offset": [int(rng.integers(0, 128)), int(rng.integers(0, 128))],
            "b_tone": float(rng.uniform(-5, 5)),
            "w_tone": float(rng.uniform(-10, 10)),
            "gamma": float(rng.uniform(0.88, 1.12)),
            "bias": float(rng.uniform(-6, 6)),
            "grain": float(rng.uniform(2.0, 5.5)),
            "grain_seed": _seed(base_seed, split, "grain", i),
            "normal_k": float(rng.uniform(10.0, 18.0)),
            # Standard upright TTF glyph only; no rotation/shear/elastic/weight distortion.
            "glyph_style": {"scale": float(rng.uniform(0.80, 0.85))},
            "height_style": {
                "d0": float(rng.uniform(0.78, 1.08)),
                "groove_half_ratio": float(rng.uniform(0.52, 0.80)),
                "profile": str(rng.choice(["V", "U", "mix"])),
                "v_power": float(rng.uniform(0.85, 1.25)),
                "rough_amp": float(rng.uniform(0.85, 1.30)),
            },
        }
        pages.append(page)
    return pages


def _assign_groups_and_bins(n: int, seed: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    n_intact = int(round(n * 0.10))
    n_single = int(round(n * 0.60))
    n_comp = n - n_intact - n_single
    items = [("intact", "none")] * n_intact + [("single", "")] * n_single + [("composite", "")] * n_comp
    rng.shuffle(items)
    # assign severity bins to damaged items with 25/35/20/10 distribution
    damaged_idx = [i for i, (g, _) in enumerate(items) if g != "intact"]
    m = len(damaged_idx)
    n_light = int(round(m * 0.25))
    n_med = int(round(m * 0.35))
    n_sev = int(round(m * 0.20))
    n_ext = m - n_light - n_med - n_sev
    bins = ["light"] * n_light + ["medium"] * n_med + ["severe"] * n_sev + ["extreme"] * n_ext
    rng.shuffle(bins)
    out = []
    bi = 0
    for g, b in items:
        if g == "intact":
            out.append((g, "none"))
        else:
            out.append((g, bins[bi])); bi += 1
    return out


def make_tasks(out_root: Path, library_dir: Path, n_train: int, n_val: int, n_test: int,
               res_mix: float, base_seed: int, texture_mode: str, workers: int) -> list[dict]:
    charset = load_charset()
    tasks = []
    pages_all = {}
    for split, total in (("train", n_train), ("val", n_val), ("test", n_test)):
        n128 = int(round(total * res_mix))
        n256 = total - n128
        # ~200-400 samples per synthetic page
        per_page = 200 if split != "train" else 400
        n_pages = max(4, math.ceil(total / per_page))
        pages = make_pages(split, n_pages, base_seed, texture_mode, charset)
        pages_all[split] = pages
        rng = random.Random(_seed(base_seed, split, "tasks"))
        idx = 0
        for res, count in ((128, n128), (256, n256)):
            gb = _assign_groups_and_bins(count, _seed(base_seed, split, "gb", res))
            for j, (group, bin_name) in enumerate(gb):
                page = pages[j % len(pages)]
                fchars = font_charset(page["font"], charset)
                ch = fchars[int(rng.randrange(len(fchars)))]
                ref_choices = [c for c in fchars if c != ch]
                ref = ref_choices[int(rng.randrange(len(ref_choices)))] if ref_choices else ch
                sid = f"sim_{split}_{res}_{idx:06d}"
                tasks.append({
                    "sample_id": sid, "split": split, "size": res, "page": page,
                    "char": ch, "ref_char": ref, "damage_group": group, "target_bin": bin_name,
                    "seed": _seed(base_seed, sid),
                })
                idx += 1
    (out_root / "pages.json").write_text(json.dumps(pages_all, ensure_ascii=False, indent=2), encoding="utf-8")
    return tasks


def _init_worker(library_dir: str, out_root: str, shard_id: int | None = None):
    _WORKER["lib"] = Library(Path(library_dir))
    _WORKER["out_root"] = Path(out_root)
    _WORKER["tex_cache"] = {}
    _WORKER["shard"] = None
    _WORKER["pid"] = os.getpid()


def _worker_run(task: dict):
    if _WORKER.get("shard") is None:
        _WORKER["shard"] = open(Path(_WORKER["out_root"]) / "_shards" / f"shard_{os.getpid()}.jsonl", "a", encoding="utf-8")
    try:
        lib = _WORKER["lib"]
        out_root = _WORKER["out_root"]
        page = task["page"]
        key = page["page_id"]
        if key not in _WORKER["tex_cache"]:
            trng = np.random.default_rng(page["texture_seed"])
            _WORKER["tex_cache"][key] = build_page_textures(lib, task["split"], trng, size=256,
                                                           texture_mode=page.get("texture_mode", "real"))
        sample = generate_sample(lib, page, task["char"], task["ref_char"], task["split"], task["size"],
                                 task["damage_group"], task["target_bin"], task["sample_id"], task["seed"],
                                 tex=_WORKER["tex_cache"][key])
        save_sample(out_root, sample)
        meta = sample["metadata"]
        _WORKER["shard"].write(json.dumps(meta, ensure_ascii=False) + "\n")
        _WORKER["shard"].flush()
        return (task["sample_id"], "ok", None)
    except Exception as e:
        import traceback
        return (task["sample_id"], "error", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}")


def merge_and_summarize(out_root: Path, tasks: list[dict]):
    shard_dir = out_root / "_shards"
    by_split = defaultdict(list)
    for p in sorted(shard_dir.glob("shard_*.jsonl")):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            by_split[m["split"]].append(m)
    for split, rows in by_split.items():
        rows.sort(key=lambda r: r["sample_id"])
        with open(out_root / f"index_{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    all_rows = [r for rows in by_split.values() for r in rows]
    summary = {
        "total": len(all_rows),
        "by_split": {s: len(by_split.get(s, [])) for s in ("train", "val", "test")},
        "by_split_resolution": {s: dict(Counter(r["resolution"] for r in by_split.get(s, []))) for s in ("train", "val", "test")},
        "by_split_group": {s: dict(Counter(r["damage_group"] for r in by_split.get(s, []))) for s in ("train", "val", "test")},
        "by_split_damage_bin": {s: dict(Counter(r["damage_bin"] for r in by_split.get(s, []))) for s in ("train", "val", "test")},
        "by_split_legibility": {s: dict(Counter(r["severity"]["legibility"] for r in by_split.get(s, []))) for s in ("train", "val", "test")},
        "by_split_depth_level": {s: dict(Counter(r["geometry"]["depth_level"] for r in by_split.get(s, []))) for s in ("train", "val", "test")},
        "by_split_damage_types": {s: dict(Counter(t for r in by_split.get(s, []) for t in r["damage_types"])) for s in ("train", "val", "test")},
        "fonts_by_split": {s: sorted({r["font"] for r in by_split.get(s, [])}) for s in ("train", "val", "test")},
        "pages_by_split": {s: len({r["page_id"] for r in by_split.get(s, [])}) for s in ("train", "val", "test")},
    }
    (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="/root/bagel_exp/stele_degradation_sim/stele_sim_v1")
    ap.add_argument("--library", default="/root/bagel_exp/stele_degradation_sim/library")
    ap.add_argument("--n-train", type=int, default=25600)
    ap.add_argument("--n-val", type=int, default=3200)
    ap.add_argument("--n-test", type=int, default=3200)
    ap.add_argument("--res-mix", type=float, default=0.75, help="fraction of samples at 128x128; rest 256x256")
    ap.add_argument("--texture-mode", default="real", choices=["real", "procedural"])
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--limit", type=int, default=0, help="debug: limit total tasks")
    args = ap.parse_args()
    out_root = Path(args.out_root)
    (out_root / "_shards").mkdir(parents=True, exist_ok=True)
    # clean old shards if re-running
    for p in (out_root / "_shards").glob("shard_*.jsonl"):
        p.unlink()
    t0 = time.time()
    tasks = make_tasks(out_root, Path(args.library), args.n_train, args.n_val, args.n_test,
                       args.res_mix, args.seed, args.texture_mode, args.workers)
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"tasks={len(tasks)} workers={args.workers} out={out_root}", flush=True)
    ctx = mp.get_context("fork")
    errors = []
    done = 0
    # assign shard ids per worker slot via chunks; use Pool with per-task worker pid shard? simpler: 64 shards by task index modulo
    # Use Pool.imap_unordered over (task, shard_id) with shard_id = idx % max(1, workers*4) and init shard per worker? 
    # To avoid per-worker shard collision, let each worker write to its own pid shard via lazy init inside worker.
    def init_worker(library_dir, out_root):
        _WORKER["lib"] = Library(Path(library_dir))
        _WORKER["out_root"] = Path(out_root)
        _WORKER["tex_cache"] = {}
        _WORKER["shard"] = None
        _WORKER["pid"] = os.getpid()

    def worker_run(task):
        if _WORKER.get("shard") is None:
            _WORKER["shard"] = open(Path(_WORKER["out_root"]) / "_shards" / f"shard_{os.getpid()}.jsonl", "a", encoding="utf-8")
        try:
            lib = _WORKER["lib"]
            out_root_w = _WORKER["out_root"]
            page = task["page"]
            key = page["page_id"]
            if key not in _WORKER["tex_cache"]:
                trng = np.random.default_rng(page["texture_seed"])
                _WORKER["tex_cache"][key] = build_page_textures(lib, task["split"], trng, size=256,
                                                               texture_mode=page.get("texture_mode", "real"))
            sample = generate_sample(lib, page, task["char"], task["ref_char"], task["split"], task["size"],
                                     task["damage_group"], task["target_bin"], task["sample_id"], task["seed"],
                                     tex=_WORKER["tex_cache"][key])
            save_sample(out_root_w, sample)
            _WORKER["shard"].write(json.dumps(sample["metadata"], ensure_ascii=False) + "\n")
            _WORKER["shard"].flush()
            return (task["sample_id"], "ok", None)
        except Exception as e:
            import traceback
            return (task["sample_id"], "error", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-600:]}")
    with ctx.Pool(processes=args.workers, initializer=_init_worker, initargs=(args.library, str(out_root))) as pool:
        for sid, status, err in pool.imap_unordered(_worker_run, tasks, chunksize=8):
            done += 1
            if status != "ok":
                errors.append({"sample_id": sid, "error": err})
                print("ERROR", sid, err[:300], flush=True)
            if done % 500 == 0 or done == len(tasks):
                el = time.time() - t0
                print(f"progress {done}/{len(tasks)} elapsed={el:.1f}s ({done / max(1e-6, el):.1f}/s) errors={len(errors)}", flush=True)
    if errors:
        (out_root / "_errors.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in errors), encoding="utf-8")
    summary = merge_and_summarize(out_root, tasks)
    config = {"args": vars(args), "charset_size": len(load_charset()), "damage_types": DAMAGE_TYPES,
              "font_splits": FONT_SPLITS, "elapsed_s": round(time.time() - t0, 1), "errors": len(errors)}
    (out_root / "dataset_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:5000])


if __name__ == "__main__":
    main()
