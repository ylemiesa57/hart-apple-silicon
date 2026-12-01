import argparse
import copy
import datetime
import os
import random
import time

import numpy as np
import torch
import torchvision
from PIL import Image
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    set_seed,
)

from hart.modules.models.transformer import HARTForT2I
from hart.utils import (
    default_prompts,
    encode_prompts,
    get_device,
    llm_system_prompt,
    safety_check,
)


def save_images(sample_imgs, sample_folder_dir, store_separately, prompts):
    if not store_separately and len(sample_imgs) > 1:
        grid = torchvision.utils.make_grid(sample_imgs, nrow=12)
        grid_np = grid.to(torch.float16).permute(1, 2, 0).mul_(255).cpu().numpy()

        os.makedirs(sample_folder_dir, exist_ok=True)
        grid_np = Image.fromarray(grid_np.astype(np.uint8))
        grid_np.save(os.path.join(sample_folder_dir, f"sample_images.png"))
        print(f"Example images are saved to {sample_folder_dir}")
    else:
        # bs, 3, r, r
        sample_imgs_np = sample_imgs.mul_(255).cpu().numpy()
        num_imgs = sample_imgs_np.shape[0]
        os.makedirs(sample_folder_dir, exist_ok=True)
        for img_idx in range(num_imgs):
            cur_img = sample_imgs_np[img_idx]
            cur_img = cur_img.transpose(1, 2, 0).astype(np.uint8)
            cur_img_store = Image.fromarray(cur_img)
            cur_img_store.save(os.path.join(sample_folder_dir, f"{img_idx:06d}.png"))
            print(f"Image {img_idx} saved.")

    with open(os.path.join(sample_folder_dir, "prompt.txt"), "w") as f:
        f.write("\n".join(prompts))


def main(args):
    device = torch.device(args.device)

    # On MPS, load weights in fp16 (as upstream app.py does) and load the EMA
    # weights into the one model instead of keeping a second copy: together
    # they cut peak memory from ~21 GB to ~12 GB, which avoids swapping on a
    # 24 GB Mac. CUDA keeps the original behaviour unless --fp16_weights.
    on_mps = device.type == "mps"
    fp16 = args.fp16_weights or (on_mps and not args.fp32_weights)
    weight_dtype = torch.float16 if fp16 else torch.float32

    model = AutoModel.from_pretrained(args.model_path, torch_dtype=weight_dtype)
    ema_path = os.path.join(args.model_path, "ema_model.bin")
    if args.use_ema and on_mps:
        model.load_state_dict(torch.load(ema_path, map_location="cpu"))
    model = model.to(device)
    model.eval()

    if args.use_ema:
        if on_mps:
            ema_model = model
        else:
            ema_model = copy.deepcopy(model)
            ema_model.load_state_dict(torch.load(ema_path, map_location="cpu"))

    text_tokenizer = AutoTokenizer.from_pretrained(args.text_model_path)
    text_model = AutoModel.from_pretrained(
        args.text_model_path, torch_dtype=weight_dtype
    ).to(device)
    text_model.eval()
    text_tokenizer_max_length = args.max_token_length

    if not args.skip_safety:
        safety_checker_tokenizer = AutoTokenizer.from_pretrained(args.shield_model_path)
        safety_checker_model = AutoModelForCausalLM.from_pretrained(
            args.shield_model_path,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float16,
            **({"device_map": "auto"} if device.type == "cuda" else {}),
        ).to(device)

    prompts = []
    if args.prompt:
        prompts = [args.prompt]
    elif args.prompt_list:
        prompts = args.prompts
    else:
        print(
            "No prompt is provided. Will randomly sample 4 prompts from default prompts."
        )
        prompts = random.sample(default_prompts, 4)

    for idx, prompt in enumerate(prompts):
        if not args.skip_safety and safety_check.is_dangerous(
            safety_checker_tokenizer, safety_checker_model, prompt
        ):
            prompts[idx] = random.sample(default_prompts, 1)[0]
            print(
                f"Detected Unsafe prompt with index {idx}, will replace by one of default prompts."
            )

    start_time = time.time()
    with torch.inference_mode():
        with torch.autocast(
            device.type, enabled=True, dtype=torch.float16, cache_enabled=True
        ):

            (
                context_tokens,
                context_mask,
                context_position_ids,
                context_tensor,
            ) = encode_prompts(
                prompts,
                text_model,
                text_tokenizer,
                args.max_token_length,
                llm_system_prompt,
                args.use_llm_system_prompt,
            )

            infer_func = (
                ema_model.autoregressive_infer_cfg
                if args.use_ema
                else model.autoregressive_infer_cfg
            )
            output_imgs = infer_func(
                B=context_tensor.size(0),
                label_B=context_tensor,
                cfg=args.cfg,
                g_seed=args.seed,
                more_smooth=args.more_smooth,
                context_position_ids=context_position_ids,
                context_mask=context_mask,
            )

    total_time = time.time() - start_time
    print(f"Generate {len(prompts)} images take {total_time:2f}s.")

    save_images(
        output_imgs.clone(), args.sample_folder_dir, args.store_seperately, prompts
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        help="The path to HART model.",
        default="pretrained_models/HART-1024",
    )
    parser.add_argument(
        "--text_model_path",
        type=str,
        help="The path to text model, we employ Qwen2-VL-1.5B-Instruct by default.",
        default="Qwen2-VL-1.5B-Instruct",
    )
    parser.add_argument(
        "--shield_model_path",
        type=str,
        help="The path to shield model, we employ ShieldGemma-2B by default.",
        default="pretrained_models/shieldgemma-2b",
    )
    parser.add_argument(
        "--fp16_weights",
        action="store_true",
        help="Load model weights in fp16 (default on MPS).",
    )
    parser.add_argument(
        "--fp32_weights",
        action="store_true",
        help="Keep fp32 weights on MPS (the unoptimized baseline).",
    )
    parser.add_argument(
        "--skip_safety",
        action="store_true",
        help="Skip the ShieldGemma prompt safety check (no gated download needed).",
    )
    parser.add_argument("--prompt", type=str, help="A single prompt.", default="")
    parser.add_argument("--prompt_list", type=list[str], default=[])
    parser.add_argument(
        "--device",
        type=str,
        default=get_device(),
        help="Inference device, e.g. cuda, mps, or cpu.",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--use_ema", type=bool, default=True)
    parser.add_argument("--max_token_length", type=int, default=300)
    parser.add_argument("--use_llm_system_prompt", type=bool, default=True)
    parser.add_argument(
        "--cfg", type=float, help="Classifier-free guidance scale.", default=4.5
    )
    parser.add_argument(
        "--more_smooth",
        type=bool,
        help="Turn on for more visually smooth samples.",
        default=True,
    )
    parser.add_argument(
        "--sample_folder_dir",
        type=str,
        help="The folder where the image samples are stored",
        default="samples/",
    )
    parser.add_argument(
        "--store_seperately",
        help="Store image samples in a grid or separately, set to False by default.",
        action="store_true",
    )
    args = parser.parse_args()

    main(args)
