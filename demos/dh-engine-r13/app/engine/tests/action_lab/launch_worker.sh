#!/usr/bin/env bash
# Lab LiveAct worker for action-prompt exploration (gpu4).
#
# This is a development harness, not a deployment artifact: it runs the pinned
# LiveAct checkout in the shared conda env against the read-only model root, so
# arms can be replayed without a container.  ``engine/tests/`` never ships, see
# ``deploy/Dockerfile.dockerignore``.
#
#   bash engine/tests/action_lab/launch_worker.sh          # foreground
#   LAB_PORT=5012 nohup bash .../launch_worker.sh > worker.log 2>&1 &
#
# SR stays off: the DiT decides the action at its native 256x416, and SR only
# sharpens the emitted frame.  Turn it on for the final visual check by setting
# LIVEACT_SR_SCALE/KIND/WEIGHTS in the environment.
set -euo pipefail

LIVEACT_SRC="${LIVEACT_SRC:-/home/longman/dh-engine/third_party/Roadmap/third_party/liveact}"
LAB_PY="${LAB_PY:-/home/ai_researcher/miniconda3/envs/soulx-liveact-exp/bin/python}"
LAB_ROOT="${LAB_ROOT:-/data/dh-engine-lab/action-lab}"
LAB_PORT="${LAB_PORT:-5012}"
LAB_SIZE="${LAB_SIZE:-256*416}"
LAB_CACHE_ROOT="${LAB_CACHE_ROOT:-/data/models/.cache/soulx-liveact-longman}"

mkdir -p "$LAB_ROOT/runs" "$LAB_ROOT/gallery" "$LAB_ROOT/logs" \
         "$LAB_CACHE_ROOT" "$LAB_CACHE_ROOT/torch-extensions"

# Two cards, the way the deployment splits them: DiT on cuda:0, the matting
# model and the asynchronous VAE decoder on cuda:1.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export SOULX_MODEL_ROOT=/data/models
export SOULX_MODEL_CACHE_ROOT="$LAB_CACHE_ROOT"
export TORCH_EXTENSIONS_DIR="$LAB_CACHE_ROOT/torch-extensions"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$LIVEACT_SRC"
exec "$LAB_PY" -u demo.py \
  --ckpt_dir /data/models/liveact/LiveAct \
  --wav2vec_dir /data/models/liveact/chinese-wav2vec2-base \
  --mask_model_dir /data/models/liveact/BiRefNet_lite-matting \
  --size "$LAB_SIZE" --host 127.0.0.1 --port "$LAB_PORT" --seed 42 \
  --fp8_kv_cache --chunk-schedule 1,2,4 \
  --mask_device cuda:1 --pipeline_vae_device cuda:1 \
  --artifact_root "$LAB_ROOT/runs" --gallery_root "$LAB_ROOT/gallery"
