#!/usr/bin/env bash
# CosyVoice profile validated while sharing physical GPU1 with Qwen and ASR.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${GPU2_TTS_PYTHON:?set GPU2_TTS_PYTHON}"
: "${COSYVOICE_ROOT:?set COSYVOICE_ROOT}"

export CUDA_VISIBLE_DEVICES="${TTS_GPU:-1}"
export PATH="$(dirname "$GPU2_TTS_PYTHON"):/usr/local/cuda/bin:$PATH"
export PYTHONPATH="$COSYVOICE_ROOT:$COSYVOICE_ROOT/third_party/Matcha-TTS${PYTHONPATH:+:$PYTHONPATH}"
exec "$GPU2_TTS_PYTHON" scripts/cosyvoice_server.py --port "${TTS_PORT:-8002}" --vllm --trt
