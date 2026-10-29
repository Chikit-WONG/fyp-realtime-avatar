#!/usr/bin/env bash
# Public weights only, CPU/network process. No GPU allocation or account credentials.
set -euo pipefail
ROOT=/data/user/ckwong627/workdir/fyp-senior-study-20261015
BASE=/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922
module load apptainer/1.4.5
mkdir -p "$ROOT/models/public/LTX-2.3" "$ROOT/cache/huggingface-public"
apptainer exec --cleanenv --containall --no-home \
  --bind "$BASE:$BASE:ro,$ROOT:$ROOT:rw" \
  --env HTTP_PROXY=http://127.0.0.1:18099,HTTPS_PROXY=http://127.0.0.1:18099 \
  --env HF_HOME="$ROOT/cache/huggingface-public",HF_HUB_DISABLE_IMPLICIT_TOKEN=1,HF_HUB_DISABLE_XET=1 \
  "$BASE/containers/python312-bookworm-dev.sif" \
  "$BASE/envs/qwen-container/bin/hf" download Lightricks/LTX-2.3 \
  ltx-2.3-22b-dev.safetensors ltx-2.3-22b-distilled-lora-384.safetensors ltx-2.3-spatial-upscaler-x2-1.1.safetensors \
  --revision 3c6a4e66e5d0a684231950b9c74dd4ded7b6fadc \
  --local-dir="$ROOT/models/public/LTX-2.3" --max-workers 3 --quiet
