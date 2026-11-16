#!/usr/bin/env bash
# Optional Hindi Kokoro TTS service. Install its dependencies in a dedicated
# environment and point KOKORO_VENV at it when it is not .venv-hi.
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${KOKORO_VENV:-$PWD/.venv-hi}"
PYTHON="${KOKORO_PYTHON:-$VENV/bin/python}"
export HF_HOME="${HF_HOME:-$PWD/models/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

exec "$PYTHON" scripts/kokoro_server.py \
  --host "${KOKORO_HOST:-127.0.0.1}" \
  --port "${KOKORO_PORT:-8004}" \
  --device "${KOKORO_DEVICE:-cuda:0}" \
  --default-spk "${KOKORO_SPK:-hf_alpha}"
