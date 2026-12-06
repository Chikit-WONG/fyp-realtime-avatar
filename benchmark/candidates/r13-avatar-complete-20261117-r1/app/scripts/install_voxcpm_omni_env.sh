#!/usr/bin/env bash
# VoxCPM2 的 vLLM-Omni 环境。和 CosyVoice 那套旧 vLLM 环境分开装：vllm 与
# vllm-omni 的主次版本必须一致，混装会把两边的推理链一起弄坏。
set -euo pipefail
cd "$(dirname "$0")/.."

export PATH="$HOME/.local/bin:$PATH"
export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://pypi.org/simple}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.cache-runtime/uv-voxcpm-omni}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/.uv-python}"

UV_CMD="${ROADMAP_UV:-uv}"
VENV="${VOXCPM_OMNI_VENV:-$PWD/.venv-voxcpm-omni}"
PYTHON_VERSION="${VOXCPM_OMNI_PYTHON_VERSION:-3.12}"
VLLM_VERSION="${VLLM_VERSION:-0.30.0}"
VLLM_OMNI_VERSION="${VLLM_OMNI_VERSION:-0.30.0}"

[[ -x "$VENV/bin/python" ]] || "$UV_CMD" venv --python "$PYTHON_VERSION" "$VENV" -q

"$UV_CMD" pip install --python "$VENV/bin/python" "vllm==$VLLM_VERSION" --torch-backend=auto
"$UV_CMD" pip install --python "$VENV/bin/python" "vllm-omni==$VLLM_OMNI_VERSION"
"$UV_CMD" pip install --python "$VENV/bin/python" \
  "voxcpm>=2.0" fastapi "uvicorn[standard]" httpx numpy soundfile python-multipart soxr ninja

"$VENV/bin/python" - <<'PY'
import importlib.metadata as md

for package in ("vllm", "vllm-omni", "voxcpm"):
    print(f"{package}=={md.version(package)}")
PY

echo "VOXCPM-OMNI ENV OK: $VENV"
