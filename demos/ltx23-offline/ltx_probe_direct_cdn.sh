#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/user/ckwong627/workdir/fyp-senior-study-20261015
BASE=/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922
module load apptainer/1.4.5
apptainer exec --cleanenv --containall --no-home \
  --bind "$BASE:$BASE:ro,$ROOT:$ROOT:rw" \
  --env LTX_STAGE_ROOT="$ROOT",HF_HOME="$ROOT/cache/hf-transfer-hub" \
  --env HTTP_PROXY=http://127.0.0.1:18099,HTTPS_PROXY=http://127.0.0.1:18099 \
  --env HF_HUB_DISABLE_IMPLICIT_TOKEN=1,PYTHONDONTWRITEBYTECODE=1 \
  "$BASE/containers/python312-bookworm-dev.sif" bash -c '
    export HOME="$LTX_STAGE_ROOT/cache/hf-transfer-home"
    exec "$LTX_STAGE_ROOT/envs/hf-transfer-conda/bin/python" "$LTX_STAGE_ROOT/tools/ltx_probe_direct_cdn.py"
  '
