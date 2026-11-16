#!/usr/bin/env bash
# 仅当 TTS_IMPL=cosyvoice 时才需要。中文默认 VoxCPM（scripts/start_voxcpm.sh）。
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${TTS_GPU:-3}"
export PYTHONPATH="third_party/CosyVoice:third_party/CosyVoice/third_party/Matcha-TTS"
# TTS_VLLM=1 时使用 vLLM 加速内部 LLM（首包 ~1s → ~0.3s），需要 .venv-tts-vllm（scripts/install_tts_vllm_env.sh）
if [[ "${TTS_VLLM:-1}" == "1" && -x .venv-tts-vllm/bin/python ]]; then
  export PATH="$PWD/.venv-tts-vllm/bin:/usr/local/cuda/bin:$PATH"
  # TTS_TRT=1: flow 解码器走 TensorRT（首次启动编引擎，耗时数分钟；之后复用 .plan）
  TRT_FLAG=()
  [[ "${TTS_TRT:-1}" == "1" ]] && TRT_FLAG=(--trt)
  exec .venv-tts-vllm/bin/python scripts/cosyvoice_server.py --port 8002 --vllm "${TRT_FLAG[@]}" "$@"
fi
exec .venv-tts/bin/python scripts/cosyvoice_server.py --port 8002 --fp16 "$@"
