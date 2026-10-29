#!/usr/bin/env bash
# CosyVoice + vLLM 加速环境（上游要求 vllm==0.11.0 / transformers==4.57.1 / numpy==1.26.4，torch 2.8）。
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH
export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://mirrors.ustc.edu.cn/pypi/simple}"
export UV_HTTP_TIMEOUT=600
UV_CMD="${ROADMAP_UV:-uv}"
[[ -x .venv-tts-vllm/bin/python ]] || "$UV_CMD" venv --python 3.10 .venv-tts-vllm -q
"$UV_CMD" pip install --python .venv-tts-vllm/bin/python "vllm==0.11.0" "transformers==4.57.1" "numpy==1.26.4" "torchaudio==2.8.0" \
  conformer diffusers fastapi uvicorn hydra-core HyperPyYAML inflect librosa lightning matplotlib modelscope omegaconf onnx \
  onnxruntime openai-whisper pyarrow pydantic pyworld rich soundfile x-transformers wetext wget gdown "setuptools<80" ninja
echo "TTS-VLLM ENV OK"
