"""Per-stage latency and memory profile of HART inference on Apple Silicon (MPS).

Stages: text encoder, AR transformer (13 discrete scales + last-scale pass),
residual diffusion, VAE decoder. Each stage boundary calls
torch.mps.synchronize() so the GPU work is attributed to the right stage.

Optimizations are toggled by flags so each one can be measured on its own:
  --fp16_weights   load HART and Qwen2 weights in fp16 (as upstream app.py does)
  --shared_ema     load EMA weights into the model instead of a deep copy
  --cpu_area       old path: non-divisible area interpolation on CPU

Example:
  PYTORCH_ENABLE_MPS_FALLBACK=1 python profile_mps.py \
      --model_path ckpt/hart-0.7b-1024px/llm \
      --text_model_path ckpt/Qwen2-VL-1.5B-Instruct \
      --tag baseline --cpu_area
"""

import argparse
import copy
import json
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

import hart.modules.networks.utils as net_utils
from hart.modules.models.transformer import HARTForT2I  # noqa: F401 (registers AutoModel)
from hart.utils import encode_prompts, llm_system_prompt

PROMPTS = [
    "a cat sitting on a window sill",
    "an astronaut riding a horse on the moon, oil painting",
    "a bowl of ramen with a soft boiled egg, studio photo",
    "a lighthouse on a rocky coast at sunset",
]

MB = 1024**2


def sync():
    torch.mps.synchronize()


class Recorder:
    def __init__(self):
        self.t = defaultdict(float)
        self.peak_driver = 0
        self.peak_alloc = 0

    def mem(self):
        self.peak_driver = max(self.peak_driver, torch.mps.driver_allocated_memory())
        self.peak_alloc = max(self.peak_alloc, torch.mps.current_allocated_memory())


def wrap(obj, name, rec, stage):
    """Time obj.name(...) as `stage` (synchronized on both sides)."""
    fn = getattr(obj, name)

    def timed(*a, **k):
        sync()
        t0 = time.perf_counter()
        out = fn(*a, **k)
        sync()
        rec.t[stage] += time.perf_counter() - t0
        rec.mem()
        return out

    setattr(obj, name, timed)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(args):
    net_utils.AREA_INTERP_ON_GPU = not args.cpu_area
    device = torch.device("mps")
    dtype = torch.float16 if args.fp16_weights else torch.float32

    t_load = time.perf_counter()
    model = AutoModel.from_pretrained(args.model_path, torch_dtype=dtype)
    ema_sd = torch.load(
        os.path.join(args.model_path, "ema_model.bin"), map_location="cpu"
    )
    if args.shared_ema:
        model.load_state_dict(ema_sd)
        model = model.to(device).eval()
    else:  # what sample.py does: two full copies on the GPU
        model = model.to(device).eval()
        ema_model = copy.deepcopy(model)
        ema_model.load_state_dict(ema_sd)
        model_for_infer = ema_model
    if args.shared_ema:
        model_for_infer = model
    del ema_sd

    tok = AutoTokenizer.from_pretrained(args.text_model_path)
    text_model = (
        AutoModel.from_pretrained(args.text_model_path, torch_dtype=dtype)
        .to(device)
        .eval()
    )
    sync()
    load_s = time.perf_counter() - t_load
    after_load_driver = torch.mps.driver_allocated_memory()

    m = model_for_infer
    rec = Recorder()

    # AR scales end at each get_next_autoregressive_input call; we time the
    # scale bodies with timestamps instead of wrapping the whole block stack.
    quant = m.vae_quant_proxy[0]
    orig_next = quant.get_next_autoregressive_input
    marks = []

    def next_input(*a, **k):
        out = orig_next(*a, **k)
        sync()
        marks.append(time.perf_counter())
        rec.mem()
        return out

    quant.get_next_autoregressive_input = next_input
    wrap(m.diffloss, "sample", rec, "diffusion")
    wrap(m.vae_proxy[0], "fhat_to_img", rec, "decoder")

    def run_one(prompt, seed):
        seed_all(seed)
        marks.clear()
        sync()
        t0 = time.perf_counter()
        ctx = encode_prompts(
            [prompt], text_model, tok, args.max_token_length, llm_system_prompt, True
        )
        sync()
        t_text = time.perf_counter() - t0
        rec.mem()
        _, ctx_mask, ctx_pos, ctx_tensor = ctx
        before = dict(rec.t)
        t1 = time.perf_counter()
        img = m.autoregressive_infer_cfg(
            B=1,
            label_B=ctx_tensor,
            cfg=args.cfg,
            g_seed=seed,
            more_smooth=not args.no_smooth,
            context_position_ids=ctx_pos,
            context_mask=ctx_mask,
        )
        sync()
        t_end = time.perf_counter()
        diff = rec.t["diffusion"] - before.get("diffusion", 0.0)
        dec = rec.t["decoder"] - before.get("decoder", 0.0)
        scales = np.diff([t1] + marks).tolist()  # 13 discrete scales
        total_ar = (t_end - t1) - diff - dec
        return img, {
            "text_encoder": t_text,
            "ar_transformer": total_ar,
            "ar_discrete_scales": sum(scales),
            "ar_last_scale": total_ar - sum(scales),
            "residual_diffusion": diff,
            "vae_decoder": dec,
            "total": t_end - t0,
            "per_scale": scales,
        }

    out_dir = os.path.join(args.out_dir, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    with torch.inference_mode(), torch.autocast(
        "mps", enabled=True, dtype=torch.float16, cache_enabled=True
    ):
        for _ in range(args.warmup):
            run_one(PROMPTS[0], args.seed)
        runs = []
        for it in range(args.iters):
            for pi, p in enumerate(PROMPTS[: args.num_prompts]):
                img, r = run_one(p, args.seed + pi)
                r.update(prompt=p, iter=it)
                runs.append(r)
                if it == 0:
                    arr = img[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                    Image.fromarray((arr * 255).round().astype(np.uint8)).save(
                        os.path.join(out_dir, f"{pi}.png")
                    )
                    np.save(os.path.join(out_dir, f"{pi}.npy"), arr)

    keys = [
        "text_encoder",
        "ar_transformer",
        "ar_discrete_scales",
        "ar_last_scale",
        "residual_diffusion",
        "vae_decoder",
        "total",
    ]
    summary = {k: float(np.mean([r[k] for r in runs])) for k in keys}
    summary_std = {k: float(np.std([r[k] for r in runs])) for k in keys}
    per_scale = np.mean([r["per_scale"] for r in runs], axis=0).tolist()
    result = {
        "tag": args.tag,
        "flags": {
            "fp16_weights": args.fp16_weights,
            "shared_ema": args.shared_ema,
            "cpu_area": args.cpu_area,
            "more_smooth": not args.no_smooth,
        },
        "torch": torch.__version__,
        "n_runs": len(runs),
        "load_s": load_s,
        "mean_s": summary,
        "std_s": summary_std,
        "per_scale_mean_s": per_scale,
        "mem_after_load_mb": after_load_driver / MB,
        "peak_driver_mb": rec.peak_driver / MB,
        "peak_alloc_mb": rec.peak_alloc / MB,
    }
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n== {args.tag}  ({len(runs)} runs, warmup {args.warmup}) ==")
    for k in keys:
        print(f"  {k:20s} {summary[k]:7.3f} s  ± {summary_std[k]:.3f}")
    print(f"  load                 {load_s:7.1f} s")
    print(f"  MPS mem after load   {after_load_driver / MB:7.0f} MB")
    print(f"  MPS peak (driver)    {rec.peak_driver / MB:7.0f} MB")
    print(f"  MPS peak (tensors)   {rec.peak_alloc / MB:7.0f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--text_model_path", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out_dir", default="profile_results")
    ap.add_argument("--fp16_weights", action="store_true")
    ap.add_argument("--shared_ema", action="store_true")
    ap.add_argument("--cpu_area", action="store_true")
    ap.add_argument("--num_prompts", type=int, default=4)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--no_smooth", action="store_true", help="more_smooth=False")
    ap.add_argument("--max_token_length", type=int, default=300)
    main(ap.parse_args())
