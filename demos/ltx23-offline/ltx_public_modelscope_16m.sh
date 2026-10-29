#!/usr/bin/env bash
# CPU-only 16 MiB continuation; original 4 MiB launcher is preserved. The original HF writer must exit and release locks before --run.
set -euo pipefail
ROOT=/data/user/ckwong627/workdir/fyp-senior-study-20261015
BASE=/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922
MODE="${1:---check-metadata}"
case "$MODE" in --run|--check-metadata) ;; *) exit 2 ;; esac
module load apptainer/1.4.5
test -f "$ROOT/envs/hf-transfer-conda/conda-meta/history"
apptainer exec --cleanenv --containall --no-home \
  --bind "$BASE:$BASE:ro,$ROOT:$ROOT:rw" \
  --env LTX_STAGE_ROOT="$ROOT",LTX_TRANSFER_MODE="$MODE" \
  --env HF_HOME="$ROOT/cache/hf-transfer-hub",HF_HUB_DISABLE_IMPLICIT_TOKEN=1,PYTHONDONTWRITEBYTECODE=1 \
  "$BASE/containers/python312-bookworm-dev.sif" bash -c '
    export HOME="$LTX_STAGE_ROOT/cache/hf-transfer-home"
    exec "$LTX_STAGE_ROOT/envs/hf-transfer-conda/bin/python" "$LTX_STAGE_ROOT/tools/ltx_modelscope_transfer.py" \
      --root="$LTX_STAGE_ROOT" --workers=2 --segment-mib=16 --max-failures=8 "$LTX_TRANSFER_MODE"
  '
