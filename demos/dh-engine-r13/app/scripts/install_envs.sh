#!/usr/bin/env bash
# 顺序安装隔离环境；任意步骤失败立即返回非零状态。
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH
export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://mirrors.ustc.edu.cn/pypi/simple}"
export UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=8
UV_CMD="${ROADMAP_UV:-uv}"

if ! command -v "$UV_CMD" >/dev/null 2>&1; then
  echo "缺少 uv；请先安装 uv，再运行此脚本。" >&2
  exit 127
fi
if [[ "${1:-}" == "--mock" ]]; then
  [[ $# -eq 1 ]] || { echo "用法: $0 [--mock]" >&2; exit 2; }
  [[ -x .venv/bin/python ]] || "$UV_CMD" venv --python 3.10 .venv -q
  "$UV_CMD" pip install --python .venv/bin/python -r requirements/mock.txt
  echo "CPU mock 环境就绪；启动: MODE=mock ./scripts/start_server.sh"
  exit 0
fi
[[ $# -eq 0 ]] || { echo "用法: $0 [--mock]" >&2; exit 2; }

echo "=== [1/3] TTS env (.venv-tts) ==="
[[ -x .venv-tts/bin/python ]] || "$UV_CMD" venv --python 3.10 .venv-tts -q
"$UV_CMD" pip install --python .venv-tts/bin/python torch torchaudio conformer diffusers fastapi uvicorn hydra-core HyperPyYAML \
  inflect librosa lightning matplotlib modelscope omegaconf onnx onnxruntime openai-whisper pyarrow pydantic pyworld rich \
  soundfile transformers x-transformers wetext wget gdown

echo "=== [2/3] main env (.venv) ==="
[[ -x .venv/bin/python ]] || "$UV_CMD" venv --python 3.10 .venv -q
"$UV_CMD" pip install --python .venv/bin/python -r requirements.txt

echo "=== [3/3] vLLM env (.venv-vllm) ==="
[[ -x .venv-vllm/bin/python ]] || "$UV_CMD" venv --python 3.10 .venv-vllm -q
"$UV_CMD" pip install --python .venv-vllm/bin/python vllm
echo "=== ALL DONE ==="
