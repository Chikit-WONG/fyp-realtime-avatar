#!/usr/bin/env bash
# vLLM-Omni engine for VoxCPM2: the OpenAI surface
# (POST /v1/audio/speech, GET/POST/DELETE /v1/audio/voices) on 127.0.0.1:8106.
#
# Upstream keeps this engine and the Roadmap-compatible facade in one container
# (Roadmap scripts/start_voxcpm_omni.sh). We run one process per container, so
# this is only the engine half; deploy/entrypoints/voxcpm-tts.sh serves the
# CosyVoice surface our session pipeline expects and forwards here. Roadmap's
# scripts/voxcpm_omni_settings.py patches the diffusion knobs and
# scripts/voxcpm_omni_proxy.py is the facade, so the model code is the pinned
# submodule's, not a copy in this repository.
set -euo pipefail

python="/opt/engine/bin/python"
venv="${VOXCPM_OMNI_VENV:-/mnt/datadisk0/longman/venvs/voxcpm-omni}"
model="${VOXCPM_OMNI_MODEL:-${VOXCPM_MODEL_DIR:-/data/models/VoxCPM2}}"
steps="${VOXCPM_STEPS:-10}"
cfg="${VOXCPM_CFG:-2.0}"
port="${VOXCPM_OMNI_PORT:-8106}"
cache="${VOXCPM_OMNI_CACHE:-/runtime-cache/voxcpm-omni}"

# Weights and the engine environment live outside the image; fail fast and say
# what is missing instead of dying inside vLLM.
"$python" /app/engine/check_models.py tts
if [[ ! -d "$model" || ! -f "$model/config.json" ]]; then
  echo "VoxCPM2 weights not found in $model (no config.json)" >&2
  exit 1
fi
if [[ ! -x "$venv/bin/vllm" ]]; then
  echo "missing $venv/bin/vllm: mount the vLLM-Omni environment snapshot" >&2
  echo "(deploy/locks/gpu2/README.md records which snapshot the stack runs)" >&2
  exit 1
fi

# vLLM-Omni hardcodes VoxCPM2's diffusion settings (10 steps / cfg 2.0) in
# vllm_omni/model_executor/models/voxcpm2/voxcpm2_talker.py. The Python backend
# exposes the same two knobs as VOXCPM_STEPS/VOXCPM_CFG and both backends must
# share any explicit override, so non-default settings use a patched copy of
# the installed package. Default 10 steps uses the original package. The snapshot is
# read-only and never written; the overlay is content-fingerprinted, verified
# before use, and keyed to the package it was built from.
if [[ "$steps" != "10" || "$cfg" != "2.0" ]]; then
  overlay_root="$cache/overlay"
  overlay="$("$venv/bin/python" /app/scripts/voxcpm_omni_settings.py \
    --venv "$venv" --steps "$steps" --cfg "$cfg" --root "$overlay_root")"
  "$venv/bin/python" /app/scripts/voxcpm_omni_settings.py \
    --venv "$venv" --steps "$steps" --cfg "$cfg" --overlay "$overlay" --verify
  export PYTHONPATH="$overlay"
  echo "VoxCPM2 diffusion override: steps=$steps cfg=$cfg overlay=$overlay" >&2
fi

# Compile caches must outlive the container: a cold start is ~3.5 minutes of
# torch.compile and CUDA graph capture, a warm one ~30-45 s.
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$cache/vllm}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$cache/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$cache/triton}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$cache/home}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-1}"
# Uploaded reference audio is mirrored here so the facade does not have to
# re-upload it after a restart. voices_voxcpm/ (VOXCPM_VOICES_DIR) stays the
# source of truth; this is engine-side cache only.
export SPEAKER_SAMPLES_DIR="${VOXCPM_OMNI_SPEAKER_DIR:-$cache/speakers}"
export VLLM_OMNI_SPEAKER_REGISTRATION_POLICY="${VLLM_OMNI_SPEAKER_REGISTRATION_POLICY:-overwrite}"
mkdir -p "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" \
  "$XDG_CACHE_HOME" "$SPEAKER_SAMPLES_DIR"

args=(
  serve "$model"
  --omni
  --served-model-name "${VOXCPM_OMNI_SERVED_MODEL:-voxcpm2}"
  --host "${VOXCPM_OMNI_HOST:-127.0.0.1}"
  --port "$port"
  --gpu-memory-utilization "${VOXCPM_OMNI_GPU_MEMORY_UTILIZATION:-0.35}"
  # Single sequence: the VoxCPM2 talker compiles and captures its CUDA graphs
  # lazily, one per batch shape, and startup only warms batch=1.  A second
  # concurrent request therefore pays the whole compile + capture inline
  # (~37 s on gpu2).  Keep it at 1; same variable in deploy/compose.split.yaml.
  --max-num-seqs "${VOXCPM_OMNI_MAX_NUM_SEQS:-1}"
  --enforce-eager
)
# Empty VOXCPM_OMNI_DEPLOY_CONFIG = let the engine pick its own pipeline default
# (VoxCPM2 resolves vllm_omni/deploy/voxcpm2.yaml, which carries the KV budget
# and the hf_overrides the reference measurement ran with).
deploy_config="${VOXCPM_OMNI_DEPLOY_CONFIG-voxcpm2.yaml}"
if [[ -n "$deploy_config" ]]; then
  args+=(--deploy-config "$deploy_config")
fi
if [[ "${VOXCPM_OMNI_TRUST_REMOTE_CODE:-1}" == "1" ]]; then
  args+=(--trust-remote-code)
fi

# GPU selection is the compose service's `gpus.device_ids` (GPU 1), exactly like
# the other model services: the container sees it as cuda:0.
echo "vLLM-Omni VoxCPM2: model=$model port=$port steps=$steps cfg=$cfg venv=$venv" >&2
exec "$venv/bin/vllm" "${args[@]}"
