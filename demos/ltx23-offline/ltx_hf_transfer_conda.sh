#!/usr/bin/env bash
# CPU-only transfer SDK environment. No model download and no online pip/Conda solve.
set -euo pipefail
ROOT=/data/user/ckwong627/workdir/fyp-senior-study-20261015
BASE=/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922
MANAGER=/data/user/ckwong627/miniconda3
module load apptainer/1.4.5
test -f "$ROOT/envs/python312-bootstrap/conda-meta/history"
mkdir -p "$ROOT/cache/hf-transfer-home" "$ROOT/cache/hf-transfer-hub" \
  "$ROOT/cache/hf-transfer-conda-pkgs" "$ROOT/cache/hf-transfer-bootstrap-pkgs"
apptainer exec --cleanenv --containall --no-home \
  --bind "$BASE:$BASE:ro,$ROOT:$ROOT:rw,$MANAGER:$MANAGER:ro" \
  --bind "$ROOT/cache/conda/pkgs:$ROOT/cache/hf-transfer-bootstrap-pkgs:ro" \
  --env HF_TRANSFER_ROOT="$ROOT",HF_TRANSFER_MANAGER="$MANAGER" \
  --env HTTP_PROXY=http://127.0.0.1:18099,HTTPS_PROXY=http://127.0.0.1:18099 \
  --env HF_HOME="$ROOT/cache/hf-transfer-hub",HF_HUB_DISABLE_IMPLICIT_TOKEN=1,HF_HUB_DISABLE_XET=1 \
  "$BASE/containers/python312-bookworm-dev.sif" bash -c '
    set -euo pipefail
    ROOT="${HF_TRANSFER_ROOT:?}"
    MANAGER="${HF_TRANSFER_MANAGER:?}"
    export HOME="$ROOT/cache/hf-transfer-home"
    unset CONDA_PKGS_DIRS
    export CONDA_ENVS_PATH="$ROOT/envs" CONDA_NO_PLUGINS=true
    export CONDARC="$ROOT/cache/hf-transfer-home/condarc.yaml"
    export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
    export PYTHONDONTWRITEBYTECODE=1
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_ENDPOINT HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    printf "channels: []\nauto_activate_base: false\nnotify_outdated_conda: false\npkgs_dirs:\n  - %s\n  - %s\n" \
      "$ROOT/cache/hf-transfer-conda-pkgs" "$ROOT/cache/hf-transfer-bootstrap-pkgs" > "$CONDARC"
    PREFIX="$ROOT/envs/hf-transfer-conda"
    if test ! -e "$PREFIX"; then
      "$MANAGER/bin/conda" create --yes --offline --copy --solver classic \
        --prefix "$PREFIX" --clone "$ROOT/envs/python312-bootstrap"
    else
      test -f "$PREFIX/conda-meta/history" || { echo "Existing target is not a completed Conda environment." >&2; exit 2; }
    fi
    source "$MANAGER/etc/profile.d/conda.sh"
    conda activate "$PREFIX"
    "$PREFIX/bin/python" -c "import sys,ssl,ctypes; from pathlib import Path; assert sys.version_info[:3] == (3,12,12); assert (Path(sys.prefix)/\"conda-meta/history\").is_file(); print(\"Real Conda Python verified\", sys.version.split()[0])"
    "$PREFIX/bin/python" -m pip install --no-index --no-cache-dir \
      --find-links "$ROOT/cache/ltx-wheels" --only-binary=:all: huggingface-hub==0.36.0
    "$PREFIX/bin/python" -m pip check
    "$PREFIX/bin/python" -m pip freeze > "$ROOT/tools/ltx_hf_transfer_pip_freeze.txt"
    "$MANAGER/bin/conda" list --prefix "$PREFIX" --explicit > "$ROOT/tools/ltx_hf_transfer_conda_explicit.txt"
    "$PREFIX/bin/python" "$ROOT/tools/ltx_validate_hf_transfer.py" --root="$ROOT"
  '
