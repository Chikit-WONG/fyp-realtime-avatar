#!/usr/bin/env bash
# VoxCPM2 TTS service on 127.0.0.1:8105, speaking the CosyVoice surface the
# session pipeline expects (/info, /speakers, /tts, /clone, DELETE /speakers/id).
#
# VOXCPM_BACKEND picks the model runtime behind that surface:
#
#   omni   (default) Roadmap scripts/voxcpm_omni_proxy.py, forwarding to the
#          vLLM-Omni engine in the voxcpm-omni service. Measured on gpu4:
#          first PCM 70-84 ms against the Python backend's 120-228 ms, ~10-11x
#          real time against 2.2-2.4x.
#   python the in-image scripts/voxcpm_server.py, i.e. the previous deployment.
#          Kept for the A/B and for rollback; it is the same code the
#          dh5-webrtc:0.9.0 image ran.
#
# Both arms share one voice registry (VOXCPM_VOICES_DIR) and the same two
# diffusion knobs, so switching backends does not re-clone anything.
set -euo pipefail

python="/opt/engine/bin/python"
backend="${VOXCPM_BACKEND:-omni}"
port="${VOXCPM_PORT:-8105}"
model="${VOXCPM_MODEL_DIR:-/data/models/VoxCPM2}"
voices_dir="${VOXCPM_VOICES_DIR:-/cache/chatterbox-voices}"
ref_wav="${VOXCPM_REF_WAV:-/data/models/chatterbox-20260921/reference/reference_female_50_60_clean.wav}"

# Weights live outside the image; fail fast when they are missing or truncated.
"$python" /app/engine/check_models.py tts

if [[ "$backend" == "python" ]]; then
  # PYTHONPATH is only for this arm: it points at the weights' own VoxCPM
  # source. The venv arm imports voxcpm from the environment snapshot and must
  # not shadow it.
  export PYTHONPATH="${VOXCPM_SOURCE:-/data/models/VoxCPM2/source}${PYTHONPATH:+:$PYTHONPATH}"
  exec "${VOXCPM_PYTHON:-/mnt/datadisk0/roadmap-ref2-migration-20260914/migration-assets/chatterbox-20260919/.venv-auk/bin/python}" \
    /app/scripts/voxcpm_server.py \
    --host 127.0.0.1 --port "$port" --device cuda \
    --model-dir "$model" --reference-wav "$ref_wav"
fi

if [[ "$backend" != "omni" ]]; then
  echo "unknown VOXCPM_BACKEND=$backend (expected omni or python)" >&2
  exit 1
fi

venv="${VOXCPM_OMNI_VENV:-/mnt/datadisk0/longman/venvs/voxcpm-omni}"
if [[ ! -x "$venv/bin/python" ]]; then
  echo "missing $venv/bin/python: mount the vLLM-Omni environment snapshot" >&2
  echo "(deploy/locks/gpu2/README.md records which snapshot the stack runs)" >&2
  exit 1
fi

# The engine streams VoxCPM2's native 48 kHz; the facade resamples to the 24 kHz
# the pipeline, browser and LiveAct already run on.
exec "$venv/bin/python" /app/scripts/voxcpm_omni_proxy.py \
  --host 127.0.0.1 --port "$port" \
  --engine-url "${VOXCPM_OMNI_BASE_URL:-http://127.0.0.1:${VOXCPM_OMNI_PORT:-8106}}" \
  --voices-dir "$voices_dir" \
  --reference-wav "$ref_wav" \
  --speaker-id "${VOXCPM_SPEAKER_ID:-spk_hindi_video_783e}" \
  --sample-rate "${TTS_SAMPLE_RATE:-24000}"
