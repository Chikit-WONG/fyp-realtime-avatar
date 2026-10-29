#!/usr/bin/env bash
# ? GPU 2 ?? vLLM ? Qwen3-8B ? OpenAI ??????? 8001??
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${LLM_GPU:-2}"
# flashinfer 采样核首次运行需 JIT：ninja（venv 内）+ nvcc
export PATH="$PWD/.venv-vllm/bin:/usr/local/cuda/bin:$PATH"
MODEL_DIR="${LLM_MODEL_DIR:-models/Qwen3-8B}"
# LLM_QUANT=fp8：在线把 bf16 权重量化到 FP8（Blackwell 原生支持，无需另下模型）。
# 8B 的解码是显存带宽瓶颈：16GB → 9.3GB 权重，解码 17.8 → 10.4ms/token，
# 「首句就绪」从 125ms 降到 77ms，直接从端到端关键路径上省下来。
QUANT_FLAG=()
[[ -n "${LLM_QUANT:-fp8}" ]] && QUANT_FLAG=(--quantization "${LLM_QUANT:-fp8}")
exec .venv-vllm/bin/vllm serve "$MODEL_DIR" \
  --served-model-name Qwen3-8B \
  --host 127.0.0.1 --port 8001 \
  --dtype bfloat16 \
  "${QUANT_FLAG[@]}" \
  --max-model-len 8192 \
  --gpu-memory-utilization "${LLM_GPU_UTIL:-0.5}" \
  --max-num-seqs 16 \
  --enable-prefix-caching \
  --reasoning-parser qwen3 \
  "$@"
