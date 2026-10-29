#!/usr/bin/env bash
# Run inside the approved SIF on a CPU/login node, after staging the wheel set.
# Clones the prepared real Conda bootstrap offline, then installs wheels offline.
# Never changes the shared Conda manager or synchronizes the training workspace.
set -euo pipefail
ROOT="$(realpath "${1:?Usage: bash ltx_install_offline.sh EXPERIMENT_ROOT}")"
CONDA_BASE="${LTX_CONDA_BASE:-/data/user/ckwong627/miniconda3}"
ENV="$ROOT/envs/public-ltx23-conda"
BOOTSTRAP="$ROOT/envs/python312-bootstrap"
WHEELS="$ROOT/cache/ltx-wheels"
test -n "${APPTAINER_CONTAINER:-}" || { echo 'Run this installer inside the approved Apptainer SIF.' >&2; exit 2; }
test -x "$CONDA_BASE/bin/conda"
test -d "$WHEELS"
unset CONDA_PKGS_DIRS
export CONDA_ENVS_PATH="$ROOT/envs"
export CONDARC="$ROOT/tools/ltx_condarc.yaml"
export CONDA_NO_PLUGINS=true
export PYTHONDONTWRITEBYTECODE=1
export HOME="$ROOT/cache/ltx-home"
mkdir -p "$ROOT/cache/ltx-conda-pkgs" "$HOME"
cat > "$CONDARC" <<YAML
channels:
  - conda-forge
channel_priority: strict
auto_activate_base: false
notify_outdated_conda: false
pkgs_dirs:
  - $ROOT/cache/ltx-conda-pkgs
  - $ROOT/cache/conda/pkgs
YAML
if test -e "$ENV"; then
  test -f "$ENV/conda-meta/history" || { echo 'Target exists but is not a completed Conda environment; inspect before retrying.' >&2; exit 2; }
elif test -f "$BOOTSTRAP/conda-meta/history"; then
  "$BOOTSTRAP/bin/python" -c 'import ctypes,ssl,sys; assert sys.version_info[:3] == (3,12,12)'
  # Reuse this experiment's completed bootstrap/cache without another network solve.
  # Copy files so subsequent pip operations cannot modify the bootstrap via hardlinks.
  "$CONDA_BASE/bin/conda" create --yes --offline --copy --solver classic \
    --prefix "$ENV" --clone "$BOOTSTRAP"
else
  "$CONDA_BASE/bin/conda" create --yes --prefix "$ENV" --override-channels \
    --channel conda-forge --solver classic python=3.12.12 pip
fi
# Activate the prefix so subprocesses use its Python and libraries consistently.
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$ENV"
"$ENV/bin/python" -c 'import ctypes,platform,ssl,sys; from pathlib import Path; assert sys.version_info[:2] == (3,12); assert (Path(sys.prefix)/"conda-meta/history").is_file(); assert sys.platform == "linux" and platform.machine() == "x86_64"; assert tuple(map(int, platform.libc_ver()[1].split(".")[:2])) >= (2,28); print("Conda Python runtime OK", sys.version.split()[0], ssl.OPENSSL_VERSION, platform.libc_ver())'
"$ENV/bin/python" -m pip install --no-index --find-links "$WHEELS" --require-hashes --only-binary=:all: -r "$ROOT/tools/ltx_runtime_requirements.txt"
"$ENV/bin/python" -m pip check
export PYTHONPATH="$ROOT/source/tavus-ltx-falconv2-study/packages/ltx-core/src:$ROOT/source/tavus-ltx-falconv2-study/packages/ltx-pipelines/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$ENV/bin/python" -c 'import torch,torchaudio,torchvision,av; from ltx_pipelines.a2vid_two_stage import A2VidPipelineTwoStage; print("CPU import OK", torch.__version__, torchaudio.__version__, torchvision.__version__)'
"$ENV/bin/python" -m pip freeze > "$ROOT/tools/ltx_installed_freeze.txt"
"$CONDA_BASE/bin/conda" list --prefix "$ENV" --explicit > "$ROOT/tools/ltx_conda_explicit.txt"
