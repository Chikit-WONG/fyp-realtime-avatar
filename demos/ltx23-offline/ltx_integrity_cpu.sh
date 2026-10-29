#!/usr/bin/env bash
# Read all completed weight/config/source files before allocating a GPU.
set -euo pipefail
ROOT=/data/user/ckwong627/workdir/fyp-senior-study-20261015
BASE=/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922
MODE=--verify
RECEIPT_ARG="--receipt=$ROOT/tools/ltx_integrity_receipt.json"
for arg in "$@"; do
  case "$arg" in
    --verify|--write-receipt) MODE="$arg" ;;
    --receipt=*) RECEIPT_ARG="$arg" ;;
    *) exit 2 ;;
  esac
done
test -z "${SLURM_JOB_ID:-}"
test -f "$ROOT/envs/public-ltx23-conda/conda-meta/history"
module load apptainer/1.4.5
apptainer exec --cleanenv --containall --no-home \
  --bind "$BASE:$BASE:ro,$ROOT:$ROOT:rw" \
  --env LTX_STAGE_ROOT="$ROOT",LTX_INTEGRITY_MODE="$MODE",LTX_INTEGRITY_RECEIPT_ARG="$RECEIPT_ARG",CUDA_VISIBLE_DEVICES= \
  --env HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,PYTHONDONTWRITEBYTECODE=1,PYTHONUNBUFFERED=1 \
  "$BASE/containers/python312-bookworm-dev.sif" bash -c '
    set -euo pipefail
    export HOME="$LTX_STAGE_ROOT/cache/ltx-home"
    args=(--root="$LTX_STAGE_ROOT" "$LTX_INTEGRITY_RECEIPT_ARG")
    if [ "$LTX_INTEGRITY_MODE" = --write-receipt ]; then args+=(--write-receipt); fi
    exec "$LTX_STAGE_ROOT/envs/public-ltx23-conda/bin/python" \
      "$LTX_STAGE_ROOT/tools/ltx_gpu_preflight.py" "${args[@]}"
  '
