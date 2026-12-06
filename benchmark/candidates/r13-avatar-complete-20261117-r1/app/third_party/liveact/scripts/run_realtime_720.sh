#!/usr/bin/env bash
# Two-device FP4 profile; fixed-prompt uploaded audio, flexible V schedule.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the two GPUs to use}"
export SOULX_TRACK_SIZE='416*720'
export SOULX_MASK_DEVICE='cuda:0'
export SOULX_CHUNK_SCHEDULE='1,2,4'
export SOULX_PIPELINE_STEP0_DEVICE='cuda:1'
export SOULX_PIPELINE_VAE_DEVICE=''
export LIVEACT_GEMM_PRECISION='fp4'
export LIVEACT_VAE_MODE='flash_vae'
export LIVEACT_COMPILE_MODE='default'
export LIVEACT_CUDA_GRAPH_DIT=1
export LIVEACT_DEFER_WARMUP=1
export LIVEACT_KERNEL_PATH="${LIVEACT_KERNEL_PATH:-${REPO_DIR}/.runtime/realtime-720}"
if [[ ! -f "${LIVEACT_KERNEL_PATH}/sageattention/__init__.py" ]]; then
  echo 'Set LIVEACT_KERNEL_PATH to the isolated stream-safe SageAttention and FP4 runtime.' >&2
  exit 2
fi
exec "$SCRIPT_DIR/run_demo.sh"
