#!/usr/bin/env bash
# GPU2 validated two-card LiveAct profile, including two reference latents.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${LIVEACT_ROOT:=$PWD/third_party/liveact}"
: "${LIVEACT_PYTHON:?set LIVEACT_PYTHON}"
: "${LIVEACT_CKPT_DIR:?set LIVEACT_CKPT_DIR}"
: "${LIVEACT_WAV2VEC_DIR:?set LIVEACT_WAV2VEC_DIR}"
: "${LIVEACT_MASK_MODEL_DIR:?set LIVEACT_MASK_MODEL_DIR}"
: "${LIVEACT_SR_WEIGHTS:?set LIVEACT_SR_WEIGHTS}"
mkdir -p "${LIVEACT_ARTIFACT_ROOT:?set LIVEACT_ARTIFACT_ROOT}" \
  "${LIVEACT_GALLERY_ROOT:?set LIVEACT_GALLERY_ROOT}" \
  "${TORCHINDUCTOR_CACHE_DIR:?set TORCHINDUCTOR_CACHE_DIR}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
source scripts/gpu_mps.sh
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export LIVEACT_EXTRA_REFERENCE_LATENTS="${LIVEACT_EXTRA_REFERENCE_LATENTS:-2}"
export LIVEACT_STREAM_AUDIO_INCREMENTAL="${LIVEACT_STREAM_AUDIO_INCREMENTAL:-1}"
export LIVEACT_STREAM_ARCHIVE="${LIVEACT_STREAM_ARCHIVE:-0}"
export LIVEACT_SR_SCALE="${LIVEACT_SR_SCALE:-2}"
export LIVEACT_SR_BLEND="${LIVEACT_SR_BLEND:-1.0}"
export LIVEACT_SR_KIND="${LIVEACT_SR_KIND:-compact}"
export LIVEACT_BG_LOCK="${LIVEACT_BG_LOCK:-1}"
export LIVEACT_SR_WEIGHTS TORCHINDUCTOR_CACHE_DIR
VAE_MODE="${LIVEACT_VAE_MODE:-default}"
case "$VAE_MODE" in
  default|light_tae|light_vae|flash_vae) ;;
  *)
    echo "Unsupported LIVEACT_VAE_MODE: ${VAE_MODE} (expected default, light_tae, light_vae, or flash_vae)" >&2
    exit 2
    ;;
esac

cd "$LIVEACT_ROOT"
exec "$LIVEACT_PYTHON" -u demo.py \
  --ckpt_dir "$LIVEACT_CKPT_DIR" --wav2vec_dir "$LIVEACT_WAV2VEC_DIR" \
  --size "${LIVEACT_SIZE:-256*416}" --host "${LIVEACT_HOST:-127.0.0.1}" \
  --port "${LIVEACT_PORT:-5011}" --seed 42 --fp8_kv_cache \
  --chunk-schedule "${LIVEACT_CHUNK_SCHEDULE:-1,2,4}" \
  --artifact_root "$LIVEACT_ARTIFACT_ROOT" --gallery_root "$LIVEACT_GALLERY_ROOT" \
  --mask_model_dir "$LIVEACT_MASK_MODEL_DIR" --mask_device "${LIVEACT_MASK_DEVICE:-cuda:1}" \
  --pipeline_vae_device "${LIVEACT_VAE_DEVICE:-cuda:1}" \
  --vae_mode "$VAE_MODE"
