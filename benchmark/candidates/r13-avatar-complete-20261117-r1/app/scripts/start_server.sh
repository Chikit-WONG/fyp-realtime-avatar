#!/usr/bin/env bash
# 启动 WebSocket 主服务和前端；真实模式连接独立的 LLM/TTS/LiveAct 服务。
# MODE=mock 使用全部 CPU 替身，并关闭 LiveAct 及其启动预热。
# TLS=1 使用本地证书；主服务默认端口 8000。
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${MODE:-real}" == "mock" ]]; then
  export ASR_IMPL=mock LLM_IMPL=mock TTS_IMPL=mock VAD_IMPL=energy SMART_TURN_IMPL=none TEXT_EOT_IMPL=heuristic
  export LIVEACT_ENABLED=false LIVEACT_PERSISTENT=false TTS_PREWARM_OPENERS=false
else
  export ASR_IMPL="${ASR_IMPL:-firered}" LLM_IMPL="${LLM_IMPL:-openai}" TTS_IMPL="${TTS_IMPL:-voxcpm}"
  export VAD_IMPL="${VAD_IMPL:-silero}" SMART_TURN_IMPL="${SMART_TURN_IMPL:-onnx}" TEXT_EOT_IMPL="${TEXT_EOT_IMPL:-firered}"
  # ASR 单独占一张卡，减少与 LLM/TTS 的推理争用。
  export ASR_DEVICE="${ASR_DEVICE:-cuda:1}"
  export ASR_MODEL="${ASR_MODEL:-$PWD/models/FireRedASR-AED-L}"
  export FIRERED_ASR_ROOT="${FIRERED_ASR_ROOT:-$PWD/third_party/FireRedASR}"
  # Digital human: SoulX-LiveAct on :5001 only.  Do not start Avatar-Forever.
  export LIVEACT_BASE_URL="${LIVEACT_BASE_URL:-http://127.0.0.1:5001}"
  export LIVEACT_RESOLUTION="${LIVEACT_RESOLUTION:-256x416}"
  export LIVEACT_VARIANT="${LIVEACT_VARIANT:-V}"
  export LIVEACT_TRANSPORT="${LIVEACT_TRANSPORT:-push}"
  export LIVEACT_PERSISTENT="${LIVEACT_PERSISTENT:-true}"
fi

ARGS=(server.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}" --log-level warning)
if [[ "${TLS:-0}" == "1" ]]; then
  [[ -f certs/key.pem ]] || ./scripts/gen_cert.sh
  ARGS+=(--ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem)
fi
exec .venv/bin/uvicorn "${ARGS[@]}"
