"""CUDA vs MPS intermediate-output comparison for HART (proposal, Methodology and Evaluation Plan).

Step 1, on an NVIDIA GPU with the ORIGINAL HART code (commit e28a41f):
    python compare_cuda_mps.py record --model_path ckpt/hart-0.7b-1024px/llm \
        --text_model_path ckpt/Qwen2-VL-1.5B-Instruct --ref cuda_ref.pt

Step 2, on the Mac with the MPS port (hart-apple-silicon main):
    PYTORCH_ENABLE_MPS_FALLBACK=1 python compare_cuda_mps.py compare --ref cuda_ref.pt \
        --model_path ckpt/hart-0.7b-1024px/llm --text_model_path ckpt/Qwen2-VL-1.5B-Instruct

CUDA and MPS have different random number generators, so the same seed gives
different samples. To measure numerics only, every random choice HART makes is
recorded on CUDA and replayed on MPS:
  * Gumbel-softmax soft tokens (more_smooth=True), stored as their embeddings
  * sampled token indices
  * residual-diffusion output (the diffusion noise is device-specific)
The MPS run then sees exactly the same inputs at every stage, and we compare:
  * text encoder: Qwen2 context embeddings for the same prompt
  * AR transformer: logits at each of the 14 scales (first 64 tokens of the cond. half)
  * last-stage conditioning fed to the residual-diffusion MLP
  * final image (PSNR), with identical sampled tokens and residuals on both devices
Both runs load fp16 weights with the EMA weights loaded into the model.
"""

import argparse
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoTokenizer

import hart.modules.models.transformer.hart_transformer_t2i as T
from hart.modules.models.transformer import HARTForT2I  # noqa: F401 (registers AutoModel)
from hart.utils import encode_prompts, llm_system_prompt

PROMPTS = [
    "a cat sitting on a window sill",
    "an astronaut riding a horse on the moon, oil painting",
    "a bowl of ramen with a soft boiled egg, studio photo",
    "a lighthouse on a rocky coast at sunset",
]
N_TOK = 64  # tokens of each scale's logits to keep (cond. half)


def pick_device(name):
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "mps")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load(args, dev):
    dt = torch.float16
    m = AutoModel.from_pretrained(args.model_path, torch_dtype=dt)
    m.load_state_dict(torch.load(os.path.join(args.model_path, "ema_model.bin"), map_location="cpu"))
    m = m.to(dev).eval()
    tok = AutoTokenizer.from_pretrained(args.text_model_path)
    tm = AutoModel.from_pretrained(args.text_model_path, torch_dtype=dt).to(dev).eval()
    return m, tok, tm


class _SoftTokens:
    """Stands in for the Gumbel-softmax output; HART only ever does: out @ codebook"""

    def __init__(self, hooks, out):
        self.hooks, self.out = hooks, out

    def __matmul__(self, codebook):
        h = self.hooks
        if h.replay is not None:
            t = h.replay["soft_h"][h.cnt["g"]]
            h.cnt["g"] += 1
            return t.to(codebook.device)
        res = self.out @ codebook
        h.rand["soft_h"].append(res.detach().cpu())
        return res


class Hooks:
    """Records or replays HART's random choices and captures stage outputs."""

    def __init__(self, m):
        self.orig_g = T.gumbel_softmax_with_rng
        self.orig_s = T.sample_with_top_k_top_p_
        self.orig_logits = m.get_logits
        self.orig_diff = m.diffloss.sample
        T.gumbel_softmax_with_rng = self._g
        T.sample_with_top_k_top_p_ = self._s
        m.get_logits = self._logits
        m.diffloss.sample = self._diff
        self.start()

    def start(self, replay=None):
        self.replay = replay
        self.cnt = dict(g=0, s=0, d=0)
        self.rand = dict(soft_h=[], idx=[], diff_out=[])
        self.inter = dict(logits=[], diff_in=[])

    def _g(self, logits, *a, **k):
        if self.replay is not None:
            return _SoftTokens(self, None)
        return _SoftTokens(self, self.orig_g(logits, *a, **k))

    def _s(self, logits, *a, **k):
        if self.replay is not None:
            t = self.replay["idx"][self.cnt["s"]]
            self.cnt["s"] += 1
            return t.to(logits.device)
        out = self.orig_s(logits, *a, **k)
        self.rand["idx"].append(out.detach().cpu())
        return out

    def _logits(self, x, cond_BD):
        out = self.orig_logits(x, cond_BD)
        self.inter["logits"].append(out[:1, :N_TOK].detach().float().cpu())
        return out

    def _diff(self, z, *a, **k):
        self.inter["diff_in"].append(z[:N_TOK].detach().float().cpu())
        if self.replay is not None:
            t = self.replay["diff_out"][self.cnt["d"]]
            self.cnt["d"] += 1
            return t.to(z.device)
        out = self.orig_diff(z, *a, **k)
        self.rand["diff_out"].append(out.detach().cpu())
        return out


def infer(m, ctx, seed, cfg):
    _, mask, pos, tens = ctx
    return m.autoregressive_infer_cfg(
        B=1, label_B=tens, cfg=cfg, g_seed=seed, more_smooth=True,
        context_position_ids=pos, context_mask=mask,
    )


def cmp(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    d = a - b
    return dict(
        cos=F.cosine_similarity(a, b, dim=0).item(),
        max_abs=d.abs().max().item(),
        rel_l2=(d.norm() / b.norm().clamp_min(1e-12)).item(),
    )


def psnr(a, b):
    mse = float(((a.float() - b.float()) ** 2).mean())
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)


def to_png(img_chw, path):
    arr = img_chw.float().clamp(0, 1).permute(1, 2, 0).numpy()
    Image.fromarray((arr * 255).round().astype(np.uint8)).save(path)


def cmd_record(args):
    dev = pick_device(args.device)
    m, tok, tm = load(args, dev)
    hooks = Hooks(m)
    out = dict(meta=dict(device=str(dev), gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else "",
                         torch=torch.__version__, cfg=args.cfg, n_tok=N_TOK), prompts=[])
    for pi in range(args.num_prompts):
        prompt, seed = PROMPTS[pi], args.seed + pi
        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.float16):
            ctx = encode_prompts([prompt], tm, tok, args.max_token_length, llm_system_prompt, True)
            hooks.start()
            seed_all(seed)
            img_rec = infer(m, ctx, seed, args.cfg)[0].float().cpu()
            rand = hooks.rand
            hooks.start(replay=rand)
            seed_all(seed)
            img_ref = infer(m, ctx, seed, args.cfg)[0].float().cpu()
        self_psnr = psnr(img_rec, img_ref)
        print(f"[{pi}] {prompt!r}: recorded {len(rand['soft_h'])} soft-token steps, "
              f"{len(rand['idx'])} index draws, {len(rand['diff_out'])} diffusion calls; "
              f"replay-vs-record PSNR {self_psnr:.1f} dB", flush=True)
        out["prompts"].append(dict(
            prompt=prompt, seed=seed, ctx=[c.cpu() for c in ctx[1:]], rand=rand,
            inter=hooks.inter, image=img_ref.half(),
        ))
        os.makedirs(args.out_dir, exist_ok=True)
        to_png(img_ref, os.path.join(args.out_dir, f"ref_{pi}.png"))
    torch.save(out, args.ref)
    print(f"saved {args.ref} ({os.path.getsize(args.ref) / 1e6:.0f} MB)")


def cmd_compare(args):
    ref = torch.load(args.ref, map_location="cpu", weights_only=False)
    dev = pick_device(args.device)
    m, tok, tm = load(args, dev)
    hooks = Hooks(m)
    os.makedirs(args.out_dir, exist_ok=True)
    report = dict(ref_meta=ref["meta"], device=str(dev), torch=torch.__version__, prompts=[])
    for pi, p in enumerate(ref["prompts"]):
        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.float16):
            own = encode_prompts([p["prompt"]], tm, tok, args.max_token_length, llm_system_prompt, True)
            text = cmp(own[3].cpu(), p["ctx"][2])
            ctx = (None, *[c.to(dev) for c in p["ctx"]])
            hooks.start(replay=p["rand"])
            seed_all(p["seed"])
            img = infer(m, ctx, p["seed"], ref["meta"]["cfg"])[0].float().cpu()
        scales = []
        for a, b in zip(hooks.inter["logits"], p["inter"]["logits"]):
            r = cmp(a, b)
            r["top1_agree"] = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
            scales.append(r)
        diff_in = cmp(hooks.inter["diff_in"][0], p["inter"]["diff_in"][0])
        img_ref = p["image"].float()
        res = dict(
            prompt=p["prompt"], text_encoder=text, ar_logits_per_scale=scales,
            diffusion_cond=diff_in, image_psnr_db=psnr(img, img_ref),
            image_max_abs=(img - img_ref).abs().max().item(),
        )
        report["prompts"].append(res)
        side = torch.cat([img_ref, img], dim=2)
        to_png(side, os.path.join(args.out_dir, f"cuda_vs_{dev.type}_{pi}.png"))
        print(f"\n[{pi}] {p['prompt']}")
        print(f"  text encoder        cos {text['cos']:.6f}  rel_l2 {text['rel_l2']:.2e}")
        for si, r in enumerate(scales):
            print(f"  AR scale {si:2d} logits  cos {r['cos']:.6f}  max|d| {r['max_abs']:.3f}  "
                  f"top-1 agree {100 * r['top1_agree']:.1f}%")
        print(f"  diffusion cond.     cos {diff_in['cos']:.6f}  rel_l2 {diff_in['rel_l2']:.2e}")
        print(f"  final image         PSNR {res['image_psnr_db']:.1f} dB  max|d| {res['image_max_abs']:.3f}")

    def mean(f):
        return float(np.mean([f(r) for r in report["prompts"]]))

    report["summary"] = dict(
        text_cos=mean(lambda r: r["text_encoder"]["cos"]),
        logits_cos_min=float(min(s["cos"] for r in report["prompts"] for s in r["ar_logits_per_scale"])),
        top1_agree_mean=mean(lambda r: np.mean([s["top1_agree"] for s in r["ar_logits_per_scale"]])),
        diffusion_cond_cos=mean(lambda r: r["diffusion_cond"]["cos"]),
        image_psnr_mean_db=mean(lambda r: min(r["image_psnr_db"], 99.0)),
    )
    with open(os.path.join(args.out_dir, "compare_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    s = report["summary"]
    print(f"\n== {ref['meta']['device']} ({ref['meta']['gpu']}) vs {dev.type}: {len(report['prompts'])} prompts ==")
    print(f"  text encoder cos (mean)        {s['text_cos']:.6f}")
    print(f"  AR logits cos (worst scale)    {s['logits_cos_min']:.6f}")
    print(f"  AR top-1 token agreement       {100 * s['top1_agree_mean']:.1f}%")
    print(f"  diffusion conditioning cos     {s['diffusion_cond_cos']:.6f}")
    print(f"  final image PSNR (mean)        {s['image_psnr_mean_db']:.1f} dB")
    print(f"report: {os.path.join(args.out_dir, 'compare_report.json')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["record", "compare"])
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--text_model_path", required=True)
    ap.add_argument("--ref", default="cuda_ref.pt")
    ap.add_argument("--out_dir", default="compare_results")
    ap.add_argument("--device", default=None)
    ap.add_argument("--num_prompts", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--max_token_length", type=int, default=300)
    args = ap.parse_args()
    cmd_record(args) if args.mode == "record" else cmd_compare(args)
