#!/usr/bin/env bash
# One command to reproduce the Apple Silicon results in PROFILING.md and the report:
# the initial port, each optimization alone, and all three together.
#
# Usage (from the repo root, after the setup in README.md):
#   bash run_benchmarks.sh [MODEL_PATH] [TEXT_MODEL_PATH]
#
# Each config runs 1 warm-up + 4 prompts x 2 iterations (n = 8); the full run
# takes roughly 30-40 min on a 24 GB M5 (the fp32 configs swap and are slow).
# Quick smoke test (1 prompt, 1 iteration per config):
#   QUICK=1 bash run_benchmarks.sh
#
# Results: profile_results/<tag>/ ; logs with peak process memory:
# profile_results/logs/<tag>.log
set -euo pipefail

MODEL="${1:-ckpt/hart-0.7b-1024px/llm}"
TEXT="${2:-ckpt/Qwen2-VL-1.5B-Instruct}"
EXTRA=()
if [[ "${QUICK:-0}" == "1" ]]; then EXTRA=(--num_prompts 1 --iters 1); fi

export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p profile_results/logs

run() {
  local tag="$1"; shift
  echo "=== $tag ==="
  { /usr/bin/time -l python profile_mps.py --model_path "$MODEL" \
      --text_model_path "$TEXT" --tag "$tag" "$@" ${EXTRA[@]+"${EXTRA[@]}"}; } 2>&1 \
    | tee "profile_results/logs/$tag.log"
  grep -i "peak memory footprint" "profile_results/logs/$tag.log" || true
}

# PROFILING.md config:          flags
run repro_0_baseline            --cpu_area                            # 0: fp32, EMA deep copy, CPU area
run repro_1_gpu_area                                                  # 1: GPU area only
run repro_2_shared_ema          --shared_ema --cpu_area               # 2: shared EMA only
run repro_3_fp16                --fp16_weights --cpu_area             # 3: fp16 weights only
run repro_4_all                 --fp16_weights --shared_ema           # 4: all three (optimized)
run repro_5_fp16_ema_cpu_area   --fp16_weights --shared_ema --cpu_area # 5: fp16 + shared EMA, CPU area

echo "=== summary ==="
python compare_profiles.py profile_results/repro_0_baseline profile_results/repro_1_gpu_area \
  profile_results/repro_2_shared_ema profile_results/repro_3_fp16 profile_results/repro_4_all \
  profile_results/repro_5_fp16_ema_cpu_area
