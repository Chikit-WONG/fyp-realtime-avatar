#!/bin/bash
set -euo pipefail
M=/data/user/ckwong627/workdir/fyp-musetalk-interactive-20261025-r8c
E=/data/user/ckwong627/workdir/fyp-senior-study-20261015/liveact-candidate/envs
[ "${FYP_MANUAL_ROOT:-}" = "$M" ] && [ ! -L "$M" ] || exit 2
export PATH="$E/liveact/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$M" CUDA_HOME=/usr/local/cuda-12.8
cd "$M"
case "$1" in
 cpu)
  [ -z "${CUDA_VISIBLE_DEVICES:-}" ] || exit 2
  exec "$E/liveact/bin/python" -B "$M/cpu_preflight.py" "$M/cpu-preflight-before-allocation.json";;
 identity) exec "$E/liveact/bin/python" -B "$M/gpu_identity.py";;
 qwen|asr|tts|gateway) exec "$E/liveact/bin/python" -B "$M/service.py" "$1";;
 *) exit 2;;
esac
