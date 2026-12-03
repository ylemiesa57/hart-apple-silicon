# HART on Apple Silicon: profiling and optimizations

Hardware: Apple M5, 24 GB unified memory. Software: torch 2.14.1, transformers 4.42.2, Python 3.10.
Checkpoint: `hart-0.7b-1024px` (EMA weights) with `Qwen2-VL-1.5B-Instruct` text encoder, 1024x1024, cfg 4.5, `more_smooth=True`, 8 diffusion steps (the `sample.py` defaults).

Method (`profile_mps.py`): 4 fixed prompts x 2 iterations (n = 8) after 1 warm-up, seeds 1-4.
Every stage boundary calls `torch.mps.synchronize()`. "MPS peak" is `torch.mps.driver_allocated_memory()`
sampled at stage boundaries (a lower bound); "process peak" is `peak memory footprint` from `/usr/bin/time -l`.
Compare runs with `python compare_profiles.py profile_results/<ref> profile_results/<run> ...`.

## Results (mean seconds per 1024x1024 image)

| Config | Total | Text enc. | AR transformer | Res. diffusion | VAE decoder | MPS peak | Process peak |
|---|---|---|---|---|---|---|---|
| 0 Baseline (fp32, EMA deep copy, CPU area) | 99.6 ± 18.6 | 38.7 | 56.7 | 1.7 | 2.4 | 21.1 GB | 22.8 GB |
| 1 + GPU area only | 78.9 ± 16.7 | 31.5 | 43.4 | 1.5 | 2.5 | 21.7 GB | 23.5 GB |
| 2 + shared EMA only | 73.0 ± 9.0 | 31.1 | 32.4 | 4.6 | 5.0 | 17.7 GB | 19.2 GB |
| 3 + fp16 weights only | 21.5 ± 1.5 | 1.8 | 15.5 | 1.8 | 2.4 | 13.0 GB | 14.3 GB |
| **4 All three** | **19.3 ± 1.7** | **1.1** | **14.3** | **1.7** | **2.3** | **12.2 GB** | **13.5 GB** |
| 4 All three (repeat) | 18.4 | 1.1 | 13.4 | 1.6 | 2.3 | 12.2 GB | - |
| 5 fp16 + shared EMA, CPU area | 20.4 | 1.6 | 14.7 | 1.6 | 2.4 | 14.2 GB | - |

End to end with `sample.py` (one cold run, prompt "a cat sitting on a window sill"):
39.2 s generation / 22.7 GB before, **16.0 s / 13.3 GB after**.

## Findings

1. **Memory is the bottleneck on a 24 GB Mac.** The baseline holds ~14.4 GB of weights on the GPU
   (fp32 HART, a second fp32 HART for EMA, fp32 Qwen2) and peaks at ~21 GB. The system swapped
   (14.8 GB of 16 GB swap in use after the baseline run), so the baseline's time is mostly paging:
   38.7 s for a text encoder that takes 1.1 s once memory fits, and 31.5 s for the first AR scale.
   Configs 0-2 are therefore sensitive to whatever else is running; configs 3-5 are not.
2. **fp16 weights** (upstream `app.py` already loads both models in fp16) is the big win:
   4.6x faster and 8 GB less peak memory on its own. Compute was already fp16 via autocast.
3. **Shared EMA** (load EMA weights into the model instead of `deepcopy`) saves ~3 GB; the images are
   bit-identical to the baseline.
4. **GPU area interpolation**: MPS cannot do `area` interpolation for non-divisible sizes, which HART's
   patch schedule hits on 9 of 13 AR scales. Replacing the CPU round trip with two matmuls against an
   exact averaging matrix (max abs error vs CPU 2.4e-7) saves ~1 s (config 4 vs 5), within one
   standard deviation at n = 8, so it is a small, uncertain gain.
5. **Image quality.** The pipeline is deterministic (config 4 vs its repeat: identical pixels). Any
   numeric change, including the 2.4e-7 one, flips some sampled tokens, so images change in detail
   (worst-prompt PSNR 18-19.5 dB vs baseline) while keeping the same composition and visual quality
   (see `profile_results/*/` PNGs). Pixel PSNR between configs therefore measures sampling
   divergence, not quality; a distribution metric (FID/CLIP over many prompts) would be needed for that.

## Where the time goes now (config 4)

Text encoder 1.1 s, AR discrete scales 7.4 s, AR last 64x64 scale 6.9 s, residual diffusion 1.7 s, VAE decoder 2.3 s.
Per-scale AR (s): 1:0.51 2:0.05 3:0.08 4:0.05 5:0.05 7:0.07 9:0.13 12:0.18 16:0.24 21:0.44 27:0.79 36:1.49 48:3.26.
The 48x48 and 64x64 scales are ~53% of total time; they are the next optimization target.

## Caveats

- One machine with other apps open (Chrome, other processes); n = 8 per config, single session.
- MPS peak is sampled at stage boundaries, so true peaks may be higher.
- CUDA reference: the original code (e28a41f) on an NVIDIA T4 16 GB (A100 unavailable),
  fp16 weights with EMA loaded into the model, same prompts/seeds: 4.66 s per 1024x1024
  image, 9.5 GB GPU peak (`profile_cuda.py`, `profile_results/t4_original_fp16/`).
  Colab environment: Python 3.13, torch 2.14.1+cu130, transformers 4.46.3; HART's
  kernel `setup.py` built with C++20 and a fix for the compute-capability set index.
- CUDA vs MPS numerics (`compare_cuda_mps.py`, `compare_results/compare_report.json`):
  with identical sampled tokens, text-encoder cosine 0.99996, AR logits cosine
  >= 0.99994 at all 14 scales, 98.8% top-1 token agreement, image PSNR 71.8 dB.
- No FID/CLIP measurement yet.
