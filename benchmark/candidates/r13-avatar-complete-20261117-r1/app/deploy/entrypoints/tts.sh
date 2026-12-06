#!/usr/bin/env bash
# Serve CosyVoice with the DH_TTS_VLLM / DH_TTS_TRT toggles.
set -euo pipefail

use_vllm="${DH_TTS_VLLM:-1}"
use_trt="${DH_TTS_TRT:-1}"

if [[ "$use_vllm" == "1" ]]; then
  python="${DH_TTS_PYTHON:-/opt/models/bin/python}"
else
  python="${DH_TTS_PYTHON:-/opt/cosyvoice/bin/python}"
fi

export COSYVOICE_VOICE_DIR=/state/voices
export TORCHINDUCTOR_CACHE_DIR=/runtime-cache/cosyvoice/torchinductor
export VLLM_CACHE_ROOT=/runtime-cache/cosyvoice/vllm
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export PYTHONPATH="/app/third_party/CosyVoice:/app/third_party/CosyVoice/third_party/Matcha-TTS${PYTHONPATH:+:$PYTHONPATH}"

# Weights live outside the image; fail fast when they are missing or truncated.
/opt/engine/bin/python /app/engine/check_models.py tts

# Hard limit: the flow decoder prefills the whole reference clip, so a longer
# reference delays the first chunk (see engine/docs/gpu5.md). Fail the container
# here instead of serving the slower profile.
ref_wav="${DH_VOICE_REF_WAV:-/app/engine/assets/voice_ref.wav}"
/opt/engine/bin/python /app/engine/check_voice_ref.py "$ref_wav"

command=(
  "$python" /app/scripts/cosyvoice_server.py
  --model_dir "${DH_TTS_MODEL_DIR:-/data/models/Fun-CosyVoice3-0.5B}"
  --prompt_wav "$ref_wav"
  --prompt_text "${DH_VOICE_REF_TEXT:?DH_VOICE_REF_TEXT must match engine/assets/voice_ref.wav}"
)

if [[ "$use_vllm" == "1" ]]; then
  command+=(--vllm)
else
  command+=(--fp16)
fi
if [[ "$use_trt" == "1" ]]; then
  command+=(--trt)
fi

exec "${command[@]}"
