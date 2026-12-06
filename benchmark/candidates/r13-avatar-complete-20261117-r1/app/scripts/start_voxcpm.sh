#!/usr/bin/env bash
# VoxCPM2 TTS. 默认走 vLLM-Omni（VOXCPM_BACKEND=omni）；
# VOXCPM_BACKEND=python 回到 third_party/VoxCPM + scripts/voxcpm_server.py。
set -euo pipefail
cd "$(dirname "$0")/.."

: "${VOXCPM_BACKEND:=omni}"
if [[ "$VOXCPM_BACKEND" == "omni" ]]; then
  exec scripts/start_voxcpm_omni.sh "$@"
fi

: "${VOXCPM_PYTHON:?set VOXCPM_PYTHON}"
: "${VOXCPM_MODEL_DIR:=$PWD/models/VoxCPM2}"
: "${VOXCPM_REF_WAV:?set VOXCPM_REF_WAV}"
export CUDA_VISIBLE_DEVICES="${VOXCPM_GPU:-1}"
source scripts/gpu_mps.sh
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONPATH="$PWD/third_party/VoxCPM"

exec "$VOXCPM_PYTHON" scripts/voxcpm_server.py \
  --host "${VOXCPM_HOST:-127.0.0.1}" --port "${VOXCPM_PORT:-8105}" --device cuda \
  --model-dir "$VOXCPM_MODEL_DIR" --reference-wav "$VOXCPM_REF_WAV"
