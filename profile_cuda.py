"""Per-stage latency and memory profile of the ORIGINAL HART CUDA code (commit e28a41f).

CUDA port of profile_mps.py from the hart-apple-silicon fork: same 4 prompts,
seeds 1-4, cfg 4.5, more_smooth=True, 1 warm-up + 2 iterations, and the same
stage boundaries (text encoder, AR transformer, residual diffusion, VAE decoder).
Every stage boundary calls torch.cuda.synchronize().

Weights are loaded the way upstream app.py does (fp16, EMA weights loaded into
the model), because sample.py's fp32 + EMA deep copy does not fit in 15 GB.
"""

import argparse
import json
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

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
    torch.cuda.synchronize()


class Recorder:
    def __init__(self):
        self.t = defaultdict(float)


def wrap(obj, name, rec, stage):
    fn = getattr(obj, name)

    def timed(*a, **k):
        sync()
        t0 = time.perf_counter()
        out = fn(*a, **k)
        sync()
        rec.t[stage] += time.perf_counter() - t0
        return out

    setattr(obj, name, timed)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(args):
    device = torch.device("cuda")
    dtype = torch.float32 if args.fp32_weights else torch.float16

    t_load = time.perf_counter()
    model = AutoModel.from_pretrained(args.model_path, torch_dtype=dtype)
    model.load_state_dict(
        torch.load(os.path.join(args.model_path, "ema_model.bin"), map_location="cpu")
    )
    model = model.to(device).eval()
    tok = AutoTokenizer.from_pretrained(args.text_model_path)
    text_model = (
        AutoModel.from_pretrained(args.text_model_path, torch_dtype=dtype).to(device).eval()
    )
    sync()
    load_s = time.perf_counter() - t_load
    after_load = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    m = model
    rec = Recorder()
    quant = m.vae_quant_proxy[0]
    orig_next = quant.get_next_autoregressive_input
    marks = []

    def next_input(*a, **k):
        out = orig_next(*a, **k)
        sync()
        marks.append(time.perf_counter())
        return out

    quant.get_next_autoregressive_input = next_input
    wrap(m.diffloss, "sample", rec, "diffusion")
    wrap(m.vae_proxy[0], "fhat_to_img", rec, "decoder")

    def run_one(prompt, seed):
        seed_all(seed)
        marks.clear()
        sync()
        t0 = time.perf_counter()
        ctx = encode_prompts([prompt], text_model, tok, args.max_token_length, llm_system_prompt, True)
        sync()
        t_text = time.perf_counter() - t0
        _, ctx_mask, ctx_pos, ctx_tensor = ctx
        before = dict(rec.t)
        t1 = time.perf_counter()
        img = m.autoregressive_infer_cfg(
            B=1, label_B=ctx_tensor, cfg=args.cfg, g_seed=seed, more_smooth=True,
            context_position_ids=ctx_pos, context_mask=ctx_mask,
        )
        sync()
        t_end = time.perf_counter()
        diff = rec.t["diffusion"] - before.get("diffusion", 0.0)
        dec = rec.t["decoder"] - before.get("decoder", 0.0)
        scales = np.diff([t1] + marks).tolist()
        total_ar = (t_end - t1) - diff - dec
        return img, {
            "text_encoder": t_text, "ar_transformer": total_ar,
            "ar_discrete_scales": sum(scales), "ar_last_scale": total_ar - sum(scales),
            "residual_diffusion": diff, "vae_decoder": dec, "total": t_end - t0,
            "per_scale": scales,
        }

    out_dir = os.path.join(args.out_dir, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    with torch.inference_mode(), torch.autocast("cuda", enabled=True, dtype=torch.float16, cache_enabled=True):
        for _ in range(args.warmup):
            run_one(PROMPTS[0], args.seed)
        runs = []
        for it in range(args.iters):
            for pi, p in enumerate(PROMPTS):
                img, r = run_one(p, args.seed + pi)
                r.update(prompt=p, iter=it)
                runs.append(r)
                print(f"iter {it} prompt {pi}: {r['total']:.2f} s", flush=True)
                if it == 0:
                    arr = img[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                    Image.fromarray((arr * 255).round().astype(np.uint8)).save(os.path.join(out_dir, f"{pi}.png"))
                    np.save(os.path.join(out_dir, f"{pi}.npy"), arr)

    keys = ["text_encoder", "ar_transformer", "ar_discrete_scales", "ar_last_scale",
            "residual_diffusion", "vae_decoder", "total"]
    summary = {k: float(np.mean([r[k] for r in runs])) for k in keys}
    std = {k: float(np.std([r[k] for r in runs])) for k in keys}
    result = {
        "tag": args.tag, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "weights": "fp32" if args.fp32_weights else "fp16", "n_runs": len(runs), "load_s": load_s,
        "mean_s": summary, "std_s": std,
        "per_scale_mean_s": np.mean([r["per_scale"] for r in runs], axis=0).tolist(),
        "mem_after_load_mb": after_load / MB,
        "peak_allocated_mb": torch.cuda.max_memory_allocated() / MB,
        "peak_reserved_mb": torch.cuda.max_memory_reserved() / MB,
    }
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n== {args.tag} on {result['gpu']} ({len(runs)} runs, warmup {args.warmup}) ==")
    for k in keys:
        print(f"  {k:20s} {summary[k]:7.3f} s +/- {std[k]:.3f}")
    print(f"  load                 {load_s:7.1f} s")
    print(f"  GPU mem after load   {after_load / MB:7.0f} MB")
    print(f"  GPU peak allocated   {result['peak_allocated_mb']:7.0f} MB")
    print(f"  GPU peak reserved    {result['peak_reserved_mb']:7.0f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--text_model_path", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out_dir", default="profile_results")
    ap.add_argument("--fp32_weights", action="store_true")
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--max_token_length", type=int, default=300)
    main(ap.parse_args())
