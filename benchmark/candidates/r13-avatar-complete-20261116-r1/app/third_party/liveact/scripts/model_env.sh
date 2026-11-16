#!/usr/bin/env bash

# Model artifacts and any library-managed model cache must stay on /data.
# Runtime inference remains offline; a deliberate download command may override
# the two offline flags after sourcing this file.
export SOULX_MODEL_ROOT="${SOULX_MODEL_ROOT:-/data/models}"
export SOULX_MODEL_CACHE_ROOT="${SOULX_MODEL_CACHE_ROOT:-${SOULX_MODEL_ROOT}/.cache/soulx-liveact}"

_soulx_model_base_real="$(readlink -m /data/models)"
_soulx_model_root_real="$(readlink -m "$SOULX_MODEL_ROOT")"
_soulx_model_cache_real="$(readlink -m "$SOULX_MODEL_CACHE_ROOT")"

case "$_soulx_model_root_real" in
  "$_soulx_model_base_real"|"$_soulx_model_base_real"/*) ;;
  *)
    echo "SOULX_MODEL_ROOT must stay under /data/models: $SOULX_MODEL_ROOT" >&2
    return 2 2>/dev/null || exit 2
    ;;
esac
case "$_soulx_model_cache_real" in
  "$_soulx_model_base_real"|"$_soulx_model_base_real"/*) ;;
  *)
    echo "SOULX_MODEL_CACHE_ROOT must stay under /data/models: $SOULX_MODEL_CACHE_ROOT" >&2
    return 2 2>/dev/null || exit 2
    ;;
esac
unset _soulx_model_base_real _soulx_model_root_real _soulx_model_cache_real

if [[ ! -d "$SOULX_MODEL_CACHE_ROOT" || ! -w "$SOULX_MODEL_CACHE_ROOT" ]]; then
  echo "model cache root must already exist and be writable: $SOULX_MODEL_CACHE_ROOT" >&2
  return 2 2>/dev/null || exit 2
fi

export HF_HOME="${SOULX_MODEL_CACHE_ROOT}/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export HF_ASSETS_CACHE="${HF_HOME}/assets"
export HF_XET_CACHE="${HF_HOME}/xet"
export HF_MODULES_CACHE="${HF_HOME}/modules"
export TRANSFORMERS_CACHE="${SOULX_MODEL_CACHE_ROOT}/transformers"
export DIFFUSERS_CACHE="${SOULX_MODEL_CACHE_ROOT}/diffusers"
export TORCH_HOME="${SOULX_MODEL_CACHE_ROOT}/torch"
export MODELSCOPE_CACHE="${SOULX_MODEL_CACHE_ROOT}/modelscope"
export SENTENCE_TRANSFORMERS_HOME="${SOULX_MODEL_CACHE_ROOT}/sentence-transformers"
export TORCHINDUCTOR_CACHE_DIR="${SOULX_MODEL_CACHE_ROOT}/torchinductor"
export TRITON_CACHE_DIR="${SOULX_MODEL_CACHE_ROOT}/triton"
export TORCH_EXTENSIONS_DIR="${SOULX_MODEL_CACHE_ROOT}/torch-extensions"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
