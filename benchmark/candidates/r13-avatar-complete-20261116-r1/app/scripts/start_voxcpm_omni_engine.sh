#!/usr/bin/env bash
# VoxCPM2 的 vLLM-Omni 引擎（OpenAI 兼容 /v1/audio/speech + /v1/audio/voices）。
# 只起引擎；Roadmap 兼容的 /tts 门面由 scripts/start_voxcpm_omni.sh 一起拉起。
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${VOXCPM_OMNI_VENV:-$PWD/.venv-voxcpm-omni}"
[[ -x "$VENV/bin/vllm" ]] || {
  echo "missing $VENV/bin/vllm; run scripts/install_voxcpm_omni_env.sh first" >&2
  exit 1
}
export PATH="$VENV/bin:$PATH"

MODEL="${VOXCPM_OMNI_MODEL:-${VOXCPM_MODEL_DIR:-$PWD/models/VoxCPM2}}"
if [[ -d "$MODEL" && ! -f "$MODEL/config.json" ]]; then
  echo "VoxCPM2 weights not found in $MODEL (no config.json)" >&2
  exit 1
fi

# vLLM-Omni 把 VoxCPM2 的扩散参数写死成 10 步 / cfg 2.0。Python 后端用的
# VOXCPM_STEPS/VOXCPM_CFG 在这里要生效，就只能给引擎换成打过补丁的包副本；
# 虚拟环境本身不动，副本按内容指纹缓存在仓库内。
STEPS="${VOXCPM_STEPS:-10}"
CFG="${VOXCPM_CFG:-2.0}"
if [[ "$STEPS" != "10" || "$CFG" != "2.0" ]]; then
  OVERLAY="$("$VENV/bin/python" scripts/voxcpm_omni_settings.py --venv "$VENV" --steps "$STEPS" --cfg "$CFG")"
  "$VENV/bin/python" scripts/voxcpm_omni_settings.py \
    --venv "$VENV" --steps "$STEPS" --cfg "$CFG" --overlay "$OVERLAY" --verify
  export PYTHONPATH="$OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
  echo "VoxCPM2 diffusion override: steps=$STEPS cfg=$CFG overlay=$OVERLAY" >&2
fi

export CUDA_VISIBLE_DEVICES="${VOXCPM_OMNI_GPU:-${VOXCPM_GPU:-1}}"
source scripts/gpu_mps.sh
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export VLLM_USE_FLASHINFER_SAMPLER="${VOXCPM_OMNI_FLASHINFER_SAMPLER:-1}"
# 引擎侧的音色落盘目录。真源仍是 voices_voxcpm/，这里只是上传副本的缓存，
# 让引擎重启后不必等门面重新上传。
export SPEAKER_SAMPLES_DIR="${VOXCPM_OMNI_SPEAKER_DIR:-$PWD/voices_voxcpm_omni}"
export VLLM_OMNI_SPEAKER_REGISTRATION_POLICY="${VLLM_OMNI_SPEAKER_REGISTRATION_POLICY:-overwrite}"
mkdir -p "$SPEAKER_SAMPLES_DIR"

SERVED_MODEL="${VOXCPM_OMNI_SERVED_MODEL:-voxcpm2}"
HOST="${VOXCPM_OMNI_HOST:-127.0.0.1}"
PORT="${VOXCPM_OMNI_PORT:-8106}"
GPU_UTIL="${VOXCPM_OMNI_GPU_MEMORY_UTILIZATION:-0.75}"
MAX_SEQS="${VOXCPM_OMNI_MAX_NUM_SEQS:-4}"
# 空值表示不加 --deploy-config，交给引擎按 pipeline 默认解析（VoxCPM2 会选
# 自带 vllm_omni/deploy/voxcpm2.yaml）。给了文件名就按引擎的 deploy 目录解析。
DEPLOY_CONFIG="${VOXCPM_OMNI_DEPLOY_CONFIG-voxcpm2.yaml}"

ARGS=(
  serve "$MODEL"
  --omni
  --served-model-name "$SERVED_MODEL"
  --host "$HOST"
  --port "$PORT"
  --gpu-memory-utilization "$GPU_UTIL"
  --max-num-seqs "$MAX_SEQS"
  --enforce-eager
)
if [[ -n "$DEPLOY_CONFIG" ]]; then
  ARGS+=(--deploy-config "$DEPLOY_CONFIG")
fi
if [[ "${VOXCPM_OMNI_TRUST_REMOTE_CODE:-1}" == "1" ]]; then
  ARGS+=(--trust-remote-code)
fi

echo "vLLM-Omni VoxCPM2: model=$MODEL gpu=$CUDA_VISIBLE_DEVICES port=$PORT steps=$STEPS" >&2
exec "$VENV/bin/vllm" "${ARGS[@]}"
