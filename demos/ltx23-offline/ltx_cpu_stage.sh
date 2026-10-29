#!/usr/bin/env bash
# CPU-only orchestrator. Run on HPC3 login/CPU host with root's localhost SSH proxy alive.
set -euo pipefail
ROOT="$(realpath "${1:?Usage: bash ltx_cpu_stage.sh NEW_EXPERIMENT_ROOT}")"
BASE=/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922
CONDA_BASE=/data/user/ckwong627/miniconda3
SIF="$BASE/containers/python312-bookworm-dev.sif"
case "$ROOT" in
  /data/user/ckwong627/workdir/fyp-senior-study-20261015) ;;
  *) echo 'Unexpected experiment root; inspect before changing this guard.' >&2; exit 2 ;;
esac
module load apptainer/1.4.5
test -f "$SIF"
mkdir -p "$ROOT/cache/ltx-wheels" "$ROOT/cache/huggingface" "$ROOT/cache/ltx-home" "$ROOT/cache/conda/pkgs" "$ROOT/envs" "$ROOT/logs"
apptainer exec --cleanenv --containall --no-home \
  --bind "$BASE:$BASE:ro" --bind "$CONDA_BASE:$CONDA_BASE:ro" --bind "$ROOT:$ROOT:rw" \
  --env HTTP_PROXY=http://127.0.0.1:18097 --env HTTPS_PROXY=http://127.0.0.1:18097 \
  --env http_proxy=http://127.0.0.1:18097 --env https_proxy=http://127.0.0.1:18097 \
  --env HF_HOME="$ROOT/cache/huggingface" --env HF_HUB_DISABLE_XET=1 \
  --env HF_HUB_DISABLE_IMPLICIT_TOKEN=1 --env HF_HUB_OFFLINE=0 \
  --env LTX_STAGE_ROOT="$ROOT" --env LTX_STAGE_BASE="$BASE" \
  --env LTX_CONDA_BASE="$CONDA_BASE" --env HOME="$ROOT/cache/ltx-home" \
  "$SIF" bash -c '
    set -euo pipefail
    ROOT="${LTX_STAGE_ROOT:?Experiment root was not passed into the container}"
    BASE="${LTX_STAGE_BASE:?Read-only shared base was not passed into the container}"
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_TOKEN HUGGING_FACE_HUB_TOKEN
    python3.12 "$ROOT/tools/ltx_download_wheels.py" --root "$ROOT" --workers 3
    bash "$ROOT/tools/ltx_install_offline.sh" "$ROOT"
    # Model downloads are coordinated separately by ltx_public_download.sh.
    # Finishing installation must not start a second copy of an active download.
  '
