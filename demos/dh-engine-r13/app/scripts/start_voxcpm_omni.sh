#!/usr/bin/env bash
# VoxCPM2 on vLLM-Omni: engine in the background, Roadmap-compatible /tts facade
# in the foreground. One entry point for the whole backend, same shape as
# scripts/start_voxcpm.sh for the Python path, so .env only needs VOXCPM_BACKEND.
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${VOXCPM_OMNI_VENV:-$PWD/.venv-voxcpm-omni}"
LOG="${VOXCPM_OMNI_ENGINE_LOG:-logs/voxcpm-omni-engine.log}"
mkdir -p "$(dirname "$LOG")"
BASE_URL="${VOXCPM_OMNI_BASE_URL:-http://127.0.0.1:${VOXCPM_OMNI_PORT:-8106}}"
TIMEOUT="${VOXCPM_OMNI_STARTUP_TIMEOUT_SEC:-600}"

scripts/start_voxcpm_omni_engine.sh >>"$LOG" 2>&1 &
ENGINE_PID=$!
PROXY_PID=""

cleanup() {
  local pid
  for pid in "$PROXY_PID" "$ENGINE_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" >/dev/null 2>&1; then
      kill "$pid" >/dev/null 2>&1 || true
    fi
  done
}
trap cleanup EXIT INT TERM

READY=0
for ((i = 0; i < TIMEOUT; i++)); do
  if curl -fsS "$BASE_URL/health" >/dev/null 2>&1 || curl -fsS "$BASE_URL/v1/models" >/dev/null 2>&1; then
    READY=1
    break
  fi
  if ! kill -0 "$ENGINE_PID" >/dev/null 2>&1; then
    echo "vLLM-Omni engine exited early; see $LOG" >&2
    exit 1
  fi
  sleep 1
done
if [[ "$READY" != "1" ]]; then
  echo "vLLM-Omni engine not ready after ${TIMEOUT}s; see $LOG" >&2
  exit 1
fi

"$VENV/bin/python" scripts/voxcpm_omni_proxy.py "$@" &
PROXY_PID=$!
wait "$PROXY_PID"
