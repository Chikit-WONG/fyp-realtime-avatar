#!/usr/bin/env bash
# Cross-host variant of llm.sh: binds the OpenAI-compatible endpoint on all
# interfaces so the gpu2 stack can reach it over the docker bridge.
set -euo pipefail

model="${LLM_MODEL_DIR:-/data/models/gemma-4-26B-A4B-it}"
cuda_home="${DH_LLM_CUDA_HOME:-/usr/local/cuda-13.0}"
export VLLM_CACHE_ROOT=/runtime-cache/llm
export CUDA_HOME="$cuda_home"
export PATH="$(dirname "${DH_LLM_PYTHON:-/opt/qwen/bin/python}"):$cuda_home/bin:$PATH"
export LD_LIBRARY_PATH="$cuda_home/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="${TMPDIR:-/runtime-cache/tmp}"
mkdir -p "$TMPDIR"

chat_kwargs="${LLM_CHAT_TEMPLATE_KWARGS:-}"
if [[ -z "$chat_kwargs" ]]; then
  chat_kwargs='{"enable_thinking": false}'
fi

command=(
  "${DH_LLM_PYTHON:-/opt/qwen/bin/python}"
  -m vllm.entrypoints.cli.main serve "$model"
  --served-model-name "${LLM_MODEL:-gemma-4-26B-A4B-it}"
  --host 0.0.0.0 --port "${LLM_PORT:-8001}"
  --dtype bfloat16 --quantization "${LLM_QUANT:-fp8}"
  --max-model-len "${LLM_MAX_MODEL_LEN:-8192}"
  --gpu-memory-utilization "${LLM_GPU_UTIL:-0.70}"
  --kv-cache-memory-bytes "${LLM_KV_CACHE_BYTES:-4294967296}"
  --max-num-seqs 4 --enable-prefix-caching
  --reasoning-parser "${LLM_REASONING_PARSER:-gemma4}"
  --default-chat-template-kwargs "$chat_kwargs"
)
if [[ "${LLM_LANGUAGE_MODEL_ONLY:-1}" == "1" ]]; then
  command+=(--language-model-only)
fi
exec "${command[@]}"
