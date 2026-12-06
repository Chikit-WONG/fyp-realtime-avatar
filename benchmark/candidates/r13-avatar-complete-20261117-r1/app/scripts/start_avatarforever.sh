#!/usr/bin/env bash
# Avatar-Forever on :5002.  Do NOT start this while SoulX-LiveAct is on :5001:
# both want GPU1 (AF full card vs LiveAct VAE + FunASR).
# Keep this script off unless LiveAct is stopped.
echo "Avatar-Forever is disabled while LiveAct :5001 is the active avatar." >&2
echo "Stop LiveAct first if you really need: $0 --force" >&2
if [[ "${1:-}" != "--force" ]]; then
  exit 1
fi
shift
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTHONPATH="$PWD"
exec third_party/avatarforever/.venv/bin/python -u scripts/avatarforever_server.py \
  --host 127.0.0.1 --port "${AF_PORT:-5002}" \
  --width "${AF_W:-320}" --height "${AF_H:-512}" --chunk "${AF_K:-4}"
