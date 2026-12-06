#!/usr/bin/env bash
set -euo pipefail

# Keep this locked Conda runtime isolated from unrelated user-level packages.
export PYTHONNOUSERSITE=1

REPO_DIR="${SOULX_REPO_DIR:-/data/SoulX-LiveAct}"
CONDA_BIN="${SOULX_CONDA_BIN:-/home/ai_researcher/miniconda3/bin/conda}"
TRACK_SIZE="${SOULX_TRACK_SIZE:-416*720}"
PORT="${SOULX_PORT:-5002}"
MASTER_PORT="${SOULX_MASTER_PORT:-29542}"

cd "$REPO_DIR"
source "$REPO_DIR/scripts/model_env.sh"
LIVEACT_MODEL_DIR="$SOULX_MODEL_ROOT/liveact/LiveAct"
WAV2VEC_MODEL_DIR="$SOULX_MODEL_ROOT/liveact/chinese-wav2vec2-base"
MASK_MODEL_DIR="$SOULX_MODEL_ROOT/liveact/BiRefNet_lite-matting"
VAE_MODE="${LIVEACT_VAE_MODE:-${SOULX_VAE_MODE:-default}}"
case "$VAE_MODE" in
  default|light_tae|light_vae|flash_vae) ;;
  *)
    echo "Unsupported LIVEACT_VAE_MODE/SOULX_VAE_MODE: ${VAE_MODE} (expected default, light_tae, light_vae, or flash_vae)" >&2
    exit 2
    ;;
esac
"$CONDA_BIN" run --no-capture-output -n soulx-liveact-exp \
  python scripts/check_model_assets.py --model-root "$SOULX_MODEL_ROOT" --quiet
exec "$CONDA_BIN" run --no-capture-output -n soulx-liveact-exp \
  torchrun --nproc_per_node=2 --master_port="$MASTER_PORT" demo.py \
  --ckpt_dir "$LIVEACT_MODEL_DIR" \
  --wav2vec_dir "$WAV2VEC_MODEL_DIR" \
  --size "$TRACK_SIZE" \
  --port "$PORT" \
  --host 127.0.0.1 \
  --seed 42 \
  --artifact_root /data/SoulX-LiveAct/experiment_runs \
  --gallery_root /data/SoulX-LiveAct/gallery \
  --mask_model_dir "$MASK_MODEL_DIR" \
  --mask_device cuda:0 \
  --vae_mode "$VAE_MODE"
