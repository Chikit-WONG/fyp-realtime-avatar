#!/bin/bash
set -euo pipefail
R=/data/user/ckwong627/workdir/fyp-r13-midterm-recording-20261126-r1
B=/data/user/ckwong627/workdir/fyp-legacy-headless-recording-20261030-r1
test -n "${SLURM_JOB_ID:-}"
test -n "${DH_DEMO_UPLOAD_KEY:-}"
test -d "$R/state/$SLURM_JOB_ID/full/home"
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=none
export APPTAINER_CACHEDIR="$R/state/$SLURM_JOB_ID/full/cache/apptainer-browser"
export APPTAINERENV_DH_DEMO_UPLOAD_KEY="$DH_DEMO_UPLOAD_KEY"
mkdir -p "$APPTAINER_CACHEDIR"
exec /data/apps/apptainer/1.4.5/bin/apptainer exec --cleanenv \
  --home "$R/state/$SLURM_JOB_ID/full/home:/home/ckwong627" \
  --pwd /app --bind "$R:$R,$R/payload:/app:ro,$R/payload:$R/payload:ro,$R/inputs:$R/inputs:ro,$B:$B:ro" \
  --env "CUDA_VISIBLE_DEVICES=,NVIDIA_VISIBLE_DEVICES=none,PLAYWRIGHT_BROWSERS_PATH=/ms-playwright,PYTHONDONTWRITEBYTECODE=1,OMP_NUM_THREADS=2,OPENBLAS_NUM_THREADS=2" \
  "$B/playwright-1.64.1-noble.sif" "$B/env/bin/python" -s -B "$R/payload/prerecorded_browser.py" "$@"
