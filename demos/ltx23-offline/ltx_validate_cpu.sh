#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/user/ckwong627/workdir/fyp-senior-study-20261015
BASE=/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922
PAIRED=/data/user/ckwong627/workdir/fyp-liveact-cudnn-ab-20261015
module load apptainer/1.4.5
apptainer exec --cleanenv --containall --no-home \
  --bind "$BASE:$BASE:ro,$ROOT:$ROOT:rw,$PAIRED:$PAIRED:ro" \
  --env LTX_STAGE_ROOT="$ROOT",HF_HOME="$ROOT/cache/huggingface" \
  --env HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,PYTHONDONTWRITEBYTECODE=1,CUDA_VISIBLE_DEVICES= \
  --env PYTHONPATH="$ROOT/source/tavus-ltx-falconv2-study/packages/ltx-core/src:$ROOT/source/tavus-ltx-falconv2-study/packages/ltx-pipelines/src" \
  "$BASE/containers/python312-bookworm-dev.sif" bash -c '
    export HOME="$LTX_STAGE_ROOT/cache/ltx-home"
    exec "$LTX_STAGE_ROOT/envs/public-ltx23-conda/bin/python" "$LTX_STAGE_ROOT/tools/ltx_validate_cpu.py" --root="$LTX_STAGE_ROOT"
  '
