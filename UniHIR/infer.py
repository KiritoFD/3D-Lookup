import os
import json
import torch
import random
import argparse
import numpy as np
from PIL import Image
from pathlib import Path
from utils import UniHIRInferencer, load_model, invert_image, save_results
from local_ar import run_cached_ar

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def _vae_cache_id(model_path):
    checkpoint = Path(model_path, 'ae.safetensors').resolve()
    stat = checkpoint.stat()
    return f'{checkpoint}:{stat.st_size}:{stat.st_mtime_ns}'


def main(args):
    if args.ar_mode == 'local' and not args.annotations_file:
        raise ValueError('--annotations-file is required for forced local AR mode')
    if args.annotations_file:
        if args.num_timesteps != 50:
            raise ValueError('cached AR output is locked to 50 timesteps; use the benchmark entrypoint for sampler experiments')
        os.environ.setdefault('UNIHIR_SDPA_QUERY_CHUNK', '128')

    model, tokenizer, vae_model, vae_transform, vae_transform_gen, vit_transform, new_token_ids = load_model(
        args.model_path,
        max_mem_per_gpu=args.max_mem_per_gpu,
        max_mem_cpu=args.max_mem_cpu,
        vae_device=args.vae_device,
        residency=args.residency,
        quant_group_size=args.quant_group_size,
    )

    inferencer = UniHIRInferencer(
        model=model, 
        vae_model=vae_model, 
        tokenizer=tokenizer, 
        vae_transform=vae_transform, 
        vit_transform=vit_transform,
        vae_transform_gen=vae_transform_gen,
        new_token_ids=new_token_ids,
        vae_cache_dir=args.vae_cache_dir,
        vae_cache_id=None if args.vae_cache_dir is None else _vae_cache_id(args.model_path),
    )

    inference_hyper = dict(
        max_think_token_n=args.max_new_tokens,
        do_sample=False,
        cfg_text_scale=1.0,
        cfg_img_scale=1.0,
        cfg_interval=[0.0, 1.0],
        timestep_shift=3.0,
        num_timesteps=args.num_timesteps,
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
    )

    original_image = Image.open(args.img_path)
    input_image = invert_image(original_image)
    original_size = original_image.size

    if args.dgl_draft_only or args.save_dgl_draft:
        from external_understanding import generate_dgl_draft_artifacts

        dgl_dir = Path(args.save_path)
        dgl_dir.mkdir(parents=True, exist_ok=True)
        dgl = generate_dgl_draft_artifacts(
            inferencer,
            input_image,
            num_timesteps=args.num_timesteps,
            seed=args.seed,
        )
        dgl["draft_image"].save(dgl_dir / "dgl_draft_internal.png")
        invert_image(dgl["draft_image"].resize(original_size, Image.Resampling.LANCZOS)).save(dgl_dir / "dgl_draft.png")
        dgl["draft_mask"].save(dgl_dir / "dgl_mask.png")
        (dgl_dir / "dgl_boxes.json").write_text(
            json.dumps({"image_size": list(original_size), "boxes": dgl["boxes"]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[dgl-draft] boxes={len(dgl['boxes'])} saved to {dgl_dir}", flush=True)
        if args.dgl_draft_only:
            return

    if args.annotations_file:
        text_merge = Path(args.annotations_file).read_text(encoding='utf-8')
        local_output_dir = str(Path(args.save_path) / 'local_ar_debug') if args.save_debug else None
        final_image, plan = run_cached_ar(
            inferencer,
            input_image,
            text_merge,
            output_dir=local_output_dir,
            mode=args.ar_mode,
            roi_size=args.roi_size,
            num_timesteps=args.num_timesteps,
            seed=args.seed,
            mask_border=args.mask_border,
            mask_feather=args.mask_feather,
        )
        output_dict = {
            'final_image': final_image,
            'text_step1': '',
            'text_step2': '',
            'text_merge': text_merge,
        }
        save_results(output_dict, args.save_path, original_size, args.img_path, lossless=True)
        print(f"AR mode={plan.mode} boxes={len(plan.boxes)} rois={len(plan.tasks)} tokens={plan.estimated_tokens}", flush=True)
        return

    prompt = '请对图中破损位置进行定位，并输出破损定位图。'
    if args.ar_in_hsr == 'local':
        hsr_output_dir = args.hsr_local_output_dir or str(Path(args.save_path) / 'hsr_local_rounds')
        output_dict = inferencer.interleave_local_hsr(
            input_image,
            reflection_count=args.ref_count,
            num_timesteps=args.num_timesteps,
            max_think_token_n=args.max_new_tokens,
            seed=args.seed,
            hsr_local_roi_size=args.hsr_local_roi_size,
            output_dir=hsr_output_dir,
            stop_when_hsr_converged=not args.no_stop_on_hsr_converged,
        )
        save_results(output_dict, args.save_path, original_size, args.img_path, lossless=True)
        (Path(args.save_path) / 'hsr_local_rounds.json').write_text(
            json.dumps(output_dict['hsr_local_history'], ensure_ascii=False, indent=2),
            encoding='utf-8',
        )
    else:
        output_dict = inferencer(
            image=input_image,
            text=prompt,
            und_only=False,
            gen_only=False,
            reflection_count=args.ref_count,
            debug_hsr_images=args.debug_hsr_images,
            think=False,
            **inference_hyper,
        )
        save_results(output_dict, args.save_path, original_size, args.img_path)

    if torch.cuda.is_available():
        print(
            f"Peak GPU memory allocated: "
            f"{torch.cuda.max_memory_allocated() / (1 << 30):.2f} GiB "
            f"(device 0), residency={args.residency}",
            flush=True,
        )
    


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='UniHIR Inference Script')
    parser.add_argument(
        '--img_path',
        type=str,
        default='examples/FS_12_159_2.jpg',
        help='Path to input damaged historical document image'
    )
    parser.add_argument(
        '--ref_count',
        type=int,
        default=6,
        help='Number of refinement iterations (default: 6)'
    )
    parser.add_argument(
        '--save_path',
        type=str,
        default='./results',
        help='Directory to save inference results'
    )
    parser.add_argument(
        '--model_path',
        type=str,
        default='./UniHIR',
        help='Path to the pretrained UniHIR model directory'
    )
    parser.add_argument(
        '--max_mem_per_gpu',
        type=str,
        default='22GiB',
        help='Maximum model memory allocated per visible GPU (leave headroom for VAE and CUDA)'
    )
    parser.add_argument(
        '--residency',
        type=str,
        default='expert',
        choices=['expert', 'legacy'],
        help='expert: single-GPU expert residency (und BF16 for VLM, gen BF16 + und NF4 for flow); legacy: Accelerate layer device-map offload'
    )
    parser.add_argument(
        '--quant_group_size',
        type=int,
        default=64,
        help='NF4 group size along the input dimension (expert residency only)'
    )
    parser.add_argument(
        '--vae_device',
        type=str,
        default=None,
        help='Device for the VAE, e.g. cuda:0; defaults to the last visible GPU'
    )
    parser.add_argument(
        '--max_mem_cpu',
        type=str,
        default='200GiB',
        help='Maximum CPU RAM used by Accelerate for CPU-resident model weights'
    )
    parser.add_argument(
        '--num_timesteps',
        type=int,
        default=50,
        help='Image-generation steps (lower values are faster; default: 50)'
    )
    parser.add_argument(
        '--vae_cache_dir',
        type=str,
        default=None,
        help='Optional disk cache for encoded VAE image latents'
    )
    parser.add_argument(
        '--max_new_tokens',
        type=int,
        default=10000,
        help='Maximum generated text tokens (use a smaller value for smoke tests)'
    )
    parser.add_argument(
        '--debug_hsr_images',
        action='store_true',
        help='Also generate unused intermediate HSR images for debugging'
    )
    parser.add_argument('--ar-mode', choices=['full', 'local', 'auto'], default='auto')
    parser.add_argument('--roi-size', type=int, choices=[512, 768, 1024], default=512)
    parser.add_argument('--annotations-file', type=str, default=None)
    parser.add_argument('--save-debug', action='store_true')
    parser.add_argument('--mask-border', type=int, default=2)
    parser.add_argument('--mask-feather', type=int, default=6)
    parser.add_argument('--seed', type=int, default=seed)
    parser.add_argument('--ar-in-hsr', choices=['full', 'local'], default='full')
    parser.add_argument('--hsr-local-roi-size', type=int, choices=[512, 768, 1024], default=512)
    parser.add_argument('--no-stop-on-hsr-converged', action='store_true')
    parser.add_argument('--hsr-local-output-dir', type=str, default=None)
    parser.add_argument('--save-dgl-draft', action='store_true', help='Save Stage-1 DGL draft image, mask, and extracted boxes')
    parser.add_argument('--dgl-draft-only', action='store_true', help='Run Stage-1 DGL draft extraction only and exit')
    args = parser.parse_args()
    main(args)
