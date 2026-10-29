#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" ]]; then
  cat <<'HELP'
Independent LiveAct service (Linux + NVIDIA GPUs).
Required: LIVEACT_DEBUG_GPUS=0,1 (choose two available physical GPUs).
Optional: LIVEACT_CHUNK_SCHEDULE=1,5,2 (default), 1,2, or 1,2,4.
          LIVEACT_VAE_MODE=default|light_tae|light_vae|flash_vae.
          LIVEACT_DEBUG_PORT=5010, LIVEACT_DEBUG_MASTER_PORT=29550.
          SOULX_CONDA_BIN=/path/to/conda, SOULX_CONDA_ENV=soulx-liveact-exp.
The final chunk size repeats; the plan is fixed when a run is created.
This launcher does not stop or replace any existing service.
HELP
  exit 0
fi
if (( $# )); then
  echo 'Use environment options shown by --help; unexpected positional argument.' >&2
  exit 2
fi
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${LIVEACT_DEBUG_GPUS:?Set LIVEACT_DEBUG_GPUS to two physical GPUs, e.g. 1,3; check current workloads first.}"
if [[ ! "$LIVEACT_DEBUG_GPUS" =~ ^[0-9]+,[0-9]+$ ]]; then
  echo 'LIVEACT_DEBUG_GPUS must select exactly two distinct integer GPU indexes.' >&2
  exit 2
fi
IFS=, read -r MODEL_GPU VAE_GPU <<< "$LIVEACT_DEBUG_GPUS"
if (( 10#$MODEL_GPU == 10#$VAE_GPU )); then
  echo 'Generation and VAE must use two different physical GPUs.' >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="$LIVEACT_DEBUG_GPUS"
export SOULX_REPO_DIR="$REPO_DIR"
export SOULX_TRACK_SIZE='256*416'
export SOULX_HOST=127.0.0.1
export SOULX_PORT="${LIVEACT_DEBUG_PORT:-5010}"
export SOULX_MASTER_PORT="${LIVEACT_DEBUG_MASTER_PORT:-29550}"
export SOULX_MASK_DEVICE=cuda:1
export SOULX_PIPELINE_VAE_DEVICE=cuda:1
export SOULX_CHUNK_SCHEDULE="${LIVEACT_CHUNK_SCHEDULE:-1,5,2}"
export SOULX_MODEL_ROOT="${SOULX_MODEL_ROOT:-/data/models}"
export SOULX_MODEL_CACHE_ROOT="${SOULX_MODEL_CACHE_ROOT:-${SOULX_MODEL_ROOT}/.cache/soulx-liveact}"
export SOULX_ARTIFACT_ROOT="$REPO_DIR/experiment_runs"
export SOULX_GALLERY_ROOT="$REPO_DIR/gallery"
export PYTHONNOUSERSITE=1
python3 - "$SOULX_PORT" "$SOULX_MASTER_PORT" <<'CHECK_PORTS'
import socket,sys
for port in map(int,sys.argv[1:]):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',port))
CHECK_PORTS
exec bash "$REPO_DIR/scripts/run_demo.sh"
