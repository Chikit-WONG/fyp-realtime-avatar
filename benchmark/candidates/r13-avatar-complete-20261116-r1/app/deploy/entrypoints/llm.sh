#!/usr/bin/env bash
# Serve the Roadmap Gemma 4 model on the container's GPU 0 (physical GPU 1).
set -euo pipefail

model="${LLM_MODEL_DIR:-/data/models/gemma-4-26B-A4B-it}"
cuda_home="${DH_LLM_CUDA_HOME:-/usr/local/cuda-13.0}"
export VLLM_CACHE_ROOT=/runtime-cache/llm
export CUDA_HOME="$cuda_home"
export PATH="$(dirname "${DH_LLM_PYTHON:-/opt/qwen/bin/python}"):$cuda_home/bin:$PATH"
export LD_LIBRARY_PATH="$cuda_home/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="${TMPDIR:-/runtime-cache/tmp}"
mkdir -p "$TMPDIR"

# Under CUDA MPS every GPU1 client shares one context, so cap vLLM's SM share
# and leave the rest to VoxCPM and the gateway's ASR (Roadmap 5f94cf2 measured
# "起播大约快 0.6s" with 40%). Only meaningful when mps.env enables the client;
# without a daemon the variable stays unset.
if [[ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ]]; then
  export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="${LLM_MPS_THREAD_PCT:-40}"
  echo "cuda mps: thread percentage ${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE}%"
fi

/opt/engine/bin/python /app/engine/check_models.py llm
chat_kwargs="${LLM_CHAT_TEMPLATE_KWARGS:-}"
if [[ -z "$chat_kwargs" ]]; then
  chat_kwargs='{"enable_thinking": false}'
fi

command=(
  "${DH_LLM_PYTHON:-/opt/qwen/bin/python}"
  -m vllm.entrypoints.cli.main serve "$model"
  --served-model-name "${LLM_MODEL:-gemma-4-26B-A4B-it}"
  --host 127.0.0.1 --port "${LLM_PORT:-8001}"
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
