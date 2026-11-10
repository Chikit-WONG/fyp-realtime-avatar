#!/bin/bash
set -euo pipefail
R=/data/user/ckwong627/workdir/fyp-r13-ordinary-pcm-20261107-r2
B=/data/user/ckwong627/workdir/fyp-legacy-headless-recording-20261030-r1
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=none
export APPTAINER_CACHEDIR="$R/cache/apptainer"
mkdir -p "$R/home" "$APPTAINER_CACHEDIR"
exec /data/apps/apptainer/1.4.5/bin/apptainer exec --cleanenv --home "$R/home:/home/ckwong627" \
  --bind "$R:$R,$B:$B:ro" \
  --env "CUDA_VISIBLE_DEVICES=,NVIDIA_VISIBLE_DEVICES=none,PLAYWRIGHT_BROWSERS_PATH=/ms-playwright,PYTHONDONTWRITEBYTECODE=1,OMP_NUM_THREADS=2,OPENBLAS_NUM_THREADS=2" \
  "$B/playwright-1.64.1-noble.sif" "$B/env/bin/python" -s -B "$R/payload/browser.py" "$1" "--directory=$2" "$3" "${@:4}"
