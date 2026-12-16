"""Paired full/local AR on the same damaged source and frozen annotations."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from local_ar import run_cached_ar
from utils import UniHIRInferencer, invert_image, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True)
    parser.add_argument('--annotations', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--reuse-full', type=Path)
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    source_path = Path(args.image)
    source = Image.open(source_path).convert('RGB')
    source.save(root / 'before.png')
    text_merge = Path(args.annotations).read_text(encoding='utf-8')
    model, tokenizer, vae, vae_transform, gen_transform, vit_transform, token_ids = load_model(
        args.model, residency='expert'
    )
    inferencer = UniHIRInferencer(
        model, vae, tokenizer, vae_transform, gen_transform, vit_transform, token_ids
    )
    internal = invert_image(source)
    report = {
        'source': str(source_path),
        'source_sha256': hashlib.sha256(source_path.read_bytes()).hexdigest(),
        'source_size': list(source.size),
        'annotations_sha256': hashlib.sha256(Path(args.annotations).read_bytes()).hexdigest(),
        'timesteps': 50,
        'cfg_text_scale': 1.0,
        'cfg_img_scale': 1.0,
        'seed': 42,
        'torch': torch.__version__,
        'sdpa_backends': os.environ['UNIHIR_SDPA_BACKENDS'],
        'query_chunk': os.environ['UNIHIR_SDPA_QUERY_CHUNK'],
        'runs': [],
    }
    if args.reuse_full is not None:
        if not args.reuse_full.is_file():
            raise FileNotFoundError(args.reuse_full)
        previous = json.loads((args.reuse_full.parent / 'comparison.json').read_text(encoding='utf-8'))
        if previous['source_sha256'] != report['source_sha256']:
            raise ValueError('reused full AR result was generated from a different source image')
        if previous['annotations_sha256'] != report['annotations_sha256']:
            raise ValueError('reused full AR result used different annotations')
        full_row = next(run for run in previous['runs'] if run['mode'] == 'full')
        report['runs'].append(full_row)
        if args.reuse_full.resolve() != (root / 'full.png').resolve():
            Image.open(args.reuse_full).save(root / 'full.png')

    for mode in (('local',) if args.reuse_full is not None else ('full', 'local')):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        generated, plan = run_cached_ar(
            inferencer, internal, text_merge,
            output_dir=str(root / f'{mode}_debug'),
            mode=mode, roi_size=512, num_timesteps=50, seed=42,
        )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        result = invert_image(generated)
        if result.size != source.size:
            result = result.resize(source.size, Image.Resampling.LANCZOS)
        result.save(root / f'{mode}.png')
        row = {
            'mode': mode, 'seconds': seconds,
            'peak_allocated_gib': torch.cuda.max_memory_allocated() / (1 << 30),
            'peak_reserved_gib': torch.cuda.max_memory_reserved() / (1 << 30),
            'boxes': len(plan.boxes), 'roi_count': len(plan.tasks),
            'generated_size': list(generated.size),
            'changed_pixels': int(np.any(np.asarray(result) != np.asarray(source), axis=2).sum()),
        }
        report['runs'].append(row)
        (root / 'comparison.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8'
        )
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    os.environ.setdefault('UNIHIR_SDPA_BACKENDS', 'efficient,math')
    os.environ.setdefault('UNIHIR_SDPA_QUERY_CHUNK', '128')
    main()
