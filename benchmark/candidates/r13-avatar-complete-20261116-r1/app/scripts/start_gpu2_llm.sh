#!/usr/bin/env bash
# Shared-GPU LLM. Default checkpoint is Gemma 4 26B-A4B-it.
# LLM_MODEL_DIR overrides that path; QWEN_MODEL_DIR remains only as an explicit fallback.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${GPU2_LLM_PYTHON:?set GPU2_LLM_PYTHON}"
MODEL_DIR="${LLM_MODEL_DIR:-${QWEN_MODEL_DIR:-models/gemma-4-26B-A4B-it}}"

export CUDA_VISIBLE_DEVICES="${LLM_GPU:-1}"
source scripts/gpu_mps.sh
if [[ "${GPU_MPS:-0}" == "1" ]]; then
  # Decode is bandwidth-bound: 40% of the SMs keeps ~54 tok/s while TTS
  # holds realtime next to it (uncapped, TTS fell to RTF 1.45).
  export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="${LLM_MPS_THREAD_PCT:-40}"
fi
export PATH="$(dirname "$GPU2_LLM_PYTHON"):/usr/local/cuda/bin:$PATH"
export TMPDIR="${TMPDIR:-/mnt/datadisk0/longman/tmp}"
mkdir -p "$TMPDIR"

EXTRA=()
if [[ "${LLM_LANGUAGE_MODEL_ONLY:-1}" == "1" ]]; then
  EXTRA+=(--language-model-only)
fi
if [[ -z "${LLM_CHAT_TEMPLATE_KWARGS:-}" ]]; then
  LLM_CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}'
fi
EXTRA+=(--default-chat-template-kwargs "$LLM_CHAT_TEMPLATE_KWARGS")

exec "$GPU2_LLM_PYTHON" -m vllm.entrypoints.cli.main serve "$MODEL_DIR" \
  --served-model-name "${LLM_MODEL:-gemma-4-26B-A4B-it}" --host 127.0.0.1 --port "${LLM_PORT:-8001}" \
  --dtype bfloat16 --quantization "${LLM_QUANT:-fp8}" --max-model-len "${LLM_MAX_MODEL_LEN:-8192}" \
  --gpu-memory-utilization "${LLM_GPU_UTIL:-0.70}" \
  --kv-cache-memory-bytes "${LLM_KV_CACHE_BYTES:-4294967296}" \
  --max-num-seqs 4 --enable-prefix-caching \
  --reasoning-parser "${LLM_REASONING_PARSER:-gemma4}" \
  "${EXTRA[@]}"
