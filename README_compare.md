# CUDA vs MPS comparison: what to run on the Mac

This checks that the MPS port computes the same thing as the original CUDA code,
stage by stage (proposal: "compare intermediate outputs against the CUDA
implementation using the same inputs and weights").

To create the reference, run `python compare_cuda_mps.py record ...` on an NVIDIA GPU
with the original code (commit e28a41f); it writes `cuda_ref.pt` (~86 MB, not in git).

The CUDA reference was recorded on an NVIDIA T4 with the original HART code
(commit e28a41f), fp16 weights, EMA weights loaded into the model, cfg 4.5,
seeds 1-4, the same 4 prompts as profile_mps.py.

## Run (about 5 minutes)

1. Copy `compare_cuda_mps.py` and `cuda_ref.pt` into the root of the
   `hart-apple-silicon` repo (same place as `profile_mps.py`).
2. From the repo root, with the usual environment active:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python compare_cuda_mps.py compare \
    --ref cuda_ref.pt \
    --model_path ckpt/hart-0.7b-1024px/llm \
    --text_model_path ckpt/Qwen2-VL-1.5B-Instruct \
    --out_dir compare_results
```

3. Outputs in `compare_results/`:
   - `compare_report.json`: all numbers
   - `cuda_vs_mps_0..3.png`: CUDA (left) and MPS (right), same tokens

## What it measures

CUDA and MPS have different random number generators, so the same seed gives a
different image. The script replays every random choice recorded on CUDA
(Gumbel soft tokens, sampled indices, residual-diffusion output), so the MPS run
sees identical inputs at every stage and only numerical differences remain:

| Stage | Metric |
|---|---|
| Text encoder (Qwen2) | cosine similarity of context embeddings |
| AR transformer, 14 scales | logits cosine, max abs diff, top-1 token agreement |
| Residual-diffusion conditioning | cosine similarity |
| Final 1024² image | PSNR vs CUDA |

Validated on CUDA against itself: 0 difference at every stage, PSNR ∞.
