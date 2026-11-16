#!/usr/bin/env bash
# One-shot gate for the stack: verify every model, then warm vLLM.
# Runs before the gateway starts (docker compose gates on
# service_completed_successfully), so a missing model fails the stack early
# instead of surfacing inside LiveAct or the gateway later.
set -euo pipefail

/opt/engine/bin/python /app/engine/check_models.py all

exec /opt/engine/bin/python /app/deploy/entrypoints/warmup.py
