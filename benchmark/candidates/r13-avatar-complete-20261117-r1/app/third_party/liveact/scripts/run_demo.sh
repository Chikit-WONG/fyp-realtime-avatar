#!/usr/bin/env bash
set -euo pipefail

# Keep this locked Conda runtime isolated from unrelated user-level packages.
export PYTHONNOUSERSITE=1

# The locked torchaudio build links SoX dynamically.  Keep the bundled runtime
# explicit for systemd, whose environment does not inherit an interactive
# shell's LD_LIBRARY_PATH.
SOX_RUNTIME_LIB="${SOULX_SOX_RUNTIME_LIB:-/home/ai_researcher/.local/share/soulx-liveact/sox-runtime/usr/lib/x86_64-linux-gnu}"
if [[ -f "${SOX_RUNTIME_LIB}/libsox.so" ]]; then
  export LD_LIBRARY_PATH="${SOX_RUNTIME_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${SOULX_REPO_DIR:-$(dirname "$SCRIPT_DIR")}"
CONDA_BIN="${SOULX_CONDA_BIN:-$(command -v conda || true)}"
CONDA_BIN="${CONDA_BIN:-${HOME}/miniconda3/bin/conda}"
CONDA_ENV="${SOULX_CONDA_ENV:-soulx-liveact-exp}"
TRACK_SIZE="${SOULX_TRACK_SIZE:-256*416}"
HOST="${SOULX_HOST:-127.0.0.1}"
PORT="${SOULX_PORT:-5001}"
MASTER_PORT="${SOULX_MASTER_PORT:-29541}"
MASK_DEVICE="${SOULX_MASK_DEVICE:-cuda:1}"
PIPELINE_VAE_DEVICE="${SOULX_PIPELINE_VAE_DEVICE:-}"
ARTIFACT_ROOT="${SOULX_ARTIFACT_ROOT:-${REPO_DIR}/experiment_runs}"
GALLERY_ROOT="${SOULX_GALLERY_ROOT:-${REPO_DIR}/gallery}"
VAE_MODE="${LIVEACT_VAE_MODE:-${SOULX_VAE_MODE:-default}}"

EXTRA_ARGS=()
EXTRA_ARGS+=(--gemm_precision "${LIVEACT_GEMM_PRECISION:-fp8}")
EXTRA_ARGS+=(--compile_mode "${LIVEACT_COMPILE_MODE:-max-autotune-no-cudagraphs}")
if [[ "${LIVEACT_CUDA_GRAPH_DIT:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--cuda_graph_dit)
fi
if [[ "${LIVEACT_DEFER_WARMUP:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--defer_warmup)
fi
if [[ -n "${SOULX_PIPELINE_STEP0_DEVICE:-}" ]]; then
  EXTRA_ARGS+=(--pipeline_step0_device "$SOULX_PIPELINE_STEP0_DEVICE")
fi
if [[ -n "${LIVEACT_KERNEL_PATH:-}" ]]; then
  export PYTHONPATH="${LIVEACT_KERNEL_PATH}${PYTHONPATH:+:${PYTHONPATH}}"
fi
if [[ -n "${SOULX_CHUNK_SCHEDULE:-}" ]]; then
  EXTRA_ARGS+=(--chunk-schedule "$SOULX_CHUNK_SCHEDULE")
fi
if [[ -n "$PIPELINE_VAE_DEVICE" ]]; then
  EXTRA_ARGS+=(--pipeline_vae_device "$PIPELINE_VAE_DEVICE")
fi
case "$VAE_MODE" in
  default|light_tae|light_vae|flash_vae)
    EXTRA_ARGS+=(--vae_mode "$VAE_MODE")
    ;;
  *)
    echo "Unsupported LIVEACT_VAE_MODE/SOULX_VAE_MODE: ${VAE_MODE} (expected default, light_tae, light_vae, or flash_vae)" >&2
    exit 2
    ;;
esac

cd "$REPO_DIR"
source "$REPO_DIR/scripts/model_env.sh"

LIVEACT_MODEL_DIR="$SOULX_MODEL_ROOT/liveact/LiveAct"
WAV2VEC_MODEL_DIR="$SOULX_MODEL_ROOT/liveact/chinese-wav2vec2-base"
MASK_MODEL_DIR="$SOULX_MODEL_ROOT/liveact/BiRefNet_lite-matting"

mkdir -p "$ARTIFACT_ROOT" "$GALLERY_ROOT"

"$CONDA_BIN" run --no-capture-output -n "$CONDA_ENV" \
  python scripts/check_runtime.py

"$CONDA_BIN" run --no-capture-output -n "$CONDA_ENV" \
  python scripts/check_model_assets.py --model-root "$SOULX_MODEL_ROOT" --quiet

exec "$CONDA_BIN" run --no-capture-output -n "$CONDA_ENV" \
  torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" demo.py \
  --ckpt_dir "$LIVEACT_MODEL_DIR" \
  --wav2vec_dir "$WAV2VEC_MODEL_DIR" \
  --size "$TRACK_SIZE" \
  --port "$PORT" \
  --host "$HOST" \
  --seed 42 \
  --fp8_kv_cache \
  --artifact_root "$ARTIFACT_ROOT" \
  --gallery_root "$GALLERY_ROOT" \
  --mask_model_dir "$MASK_MODEL_DIR" \
  --mask_device "$MASK_DEVICE" \
  "${EXTRA_ARGS[@]}"
