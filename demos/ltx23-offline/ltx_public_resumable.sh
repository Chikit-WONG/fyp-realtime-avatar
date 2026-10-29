#!/usr/bin/env bash
# CPU-only public model transfer. Requires an owner-verified old-download handover.
set -euo pipefail
ROOT=/data/user/ckwong627/workdir/fyp-senior-study-20261015
BASE=/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922
module load apptainer/1.4.5
test -f "$ROOT/envs/hf-transfer-conda/conda-meta/history"
test -f "$ROOT/tools/ltx_http_prefix_handover-20261015.json"
test -f "$ROOT/tools/ltx_hf_transfer_validation.json"
apptainer exec --cleanenv --containall --no-home \
  --bind "$BASE:$BASE:ro,$ROOT:$ROOT:rw" \
  --env HOME="$ROOT/cache/hf-transfer-home",HF_HOME="$ROOT/cache/hf-transfer-hub" \
  --env HTTP_PROXY=http://127.0.0.1:18099,HTTPS_PROXY=http://127.0.0.1:18099 \
  --env HF_HUB_DISABLE_XET=1,HF_HUB_DISABLE_IMPLICIT_TOKEN=1,PYTHONDONTWRITEBYTECODE=1 \
  "$BASE/containers/python312-bookworm-dev.sif" \
  "$ROOT/envs/hf-transfer-conda/bin/python" "$ROOT/tools/hf_resumable_download.py" \
  --root="$ROOT" --repo=ltx --layout=models --auth=anonymous \
  --workers=2 --segment-mib=4 --max-failures=8 --adopt-http-prefix --run \
  --files ltx-2.3-spatial-upscaler-x2-1.1.safetensors \
          ltx-2.3-22b-dev.safetensors ltx-2.3-22b-distilled-lora-384.safetensors
