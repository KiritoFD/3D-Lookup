import torch
import random
import argparse
import numpy as np
from PIL import Image
from pathlib import Path
from utils import UniHIRInferencer, load_model, invert_image, save_results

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

    prompt = '请对图中破损位置进行定位，并输出破损定位图。'
    output_dict = inferencer(image=input_image, 
                            text=prompt,
                            und_only = False,
                            gen_only = False,
                            reflection_count = args.ref_count,
                            debug_hsr_images=args.debug_hsr_images,
                            think=False, **inference_hyper)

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
    args = parser.parse_args()
    main(args)
