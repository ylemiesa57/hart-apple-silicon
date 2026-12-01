"""Compare profile_mps.py runs: latency, memory, and image drift vs a reference.

  python compare_profiles.py profile_results/0_baseline profile_results/1_gpu_area ...

The first directory is the reference. Image drift is measured on the saved
float images (same prompts and seeds): PSNR and max/mean absolute difference.
"""

import json
import os
import sys

import numpy as np


def load(d):
    with open(os.path.join(d, "result.json")) as f:
        r = json.load(f)
    imgs = sorted(p for p in os.listdir(d) if p.endswith(".npy"))
    return r, {p: np.load(os.path.join(d, p)) for p in imgs}


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)


def main(dirs):
    ref_r, ref_imgs = load(dirs[0])
    hdr = (
        f"{'run':22s} {'total s':>8s} {'text':>6s} {'AR':>6s} {'diff':>6s} "
        f"{'dec':>6s} {'peak MB':>8s} {'loaded MB':>9s} {'PSNR dB':>8s} {'max|d|':>7s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for d in dirs:
        r, imgs = load(d)
        m = r["mean_s"]
        ps, mx = [], []
        for k, a in ref_imgs.items():
            if k in imgs:
                ps.append(psnr(a, imgs[k]))
                mx.append(float(np.abs(a - imgs[k]).max()))
        p = min(ps) if ps else float("nan")
        print(
            f"{r['tag']:22s} {m['total']:8.2f} {m['text_encoder']:6.2f} "
            f"{m['ar_transformer']:6.2f} {m['residual_diffusion']:6.2f} "
            f"{m['vae_decoder']:6.2f} {r['peak_driver_mb']:8.0f} "
            f"{r['mem_after_load_mb']:9.0f} {p:8.1f} {max(mx) if mx else float('nan'):7.3f}"
        )
    print("\nPSNR is the worst of the per-prompt PSNRs vs the first run (inf = identical).")


if __name__ == "__main__":
    main(sys.argv[1:])
