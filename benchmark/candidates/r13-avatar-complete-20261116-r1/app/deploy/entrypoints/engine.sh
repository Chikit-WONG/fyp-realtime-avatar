#!/usr/bin/env bash
# Gateway entrypoint: validate the models it needs, then serve.
set -euo pipefail
python="${DH_ENGINE_PYTHON:-/opt/engine/bin/python}"

# Weights live outside the image; fail fast when they are missing or truncated.
"$python" /app/engine/check_models.py engine
if [[ ",${EXTRA_LANGS:-}," == *,hi,* ]]; then
  "$python" /app/engine/check_models.py hindi
fi

# Self-register with the platform so the console lists this instance. It runs in
# the background and never blocks or fails the gateway.
/app/deploy/entrypoints/register.sh &

exec "$python" -m uvicorn engine.app:app \
  --host 0.0.0.0 --port "${DH_ENGINE_PORT:-8080}" --log-level info
