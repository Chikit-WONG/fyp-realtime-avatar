# Base runtime for the dh5 stack: CUDA-enabled Ubuntu 22.04 plus every Python
# environment the services run in (/opt/models = /opt/engine, /opt/cosyvoice,
# /opt/qwen) and the TensorRT runtime. The application image (deploy/Dockerfile)
# only layers code on top of this one, so a code-only change never rebuilds a
# dependency layer. It carries no model weights (AGENTS.md rule 8): weights live
# in /data/models and are mounted read-only at run time.
#
# Built by deploy/build-core.sh, which prefetches every wheel closure and the
# CosyVoice source first, then builds this file with networking disabled.
ARG CUDA_BASE=nvidia/cuda:12.8.1-devel-ubuntu22.04
FROM ${CUDA_BASE}

# Re-declared inside the stage: an ARG declared before FROM is only visible to
# the FROM line itself.
ARG APT_MIRROR=mirrors.cloud.tencent.com

ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs

# Mirrors the image this replaces: python3.10 + the multimedia/codec libraries
# the ASR and TTS paths need. apt goes through the in-region mirror as well —
# archive.ubuntu.com runs at about 1 MB/s from here.
RUN sed -i -e "s|http://archive.ubuntu.com/ubuntu|https://${APT_MIRROR}/ubuntu|g" \
           -e "s|http://security.ubuntu.com/ubuntu|https://${APT_MIRROR}/ubuntu|g" \
           -e "s|http://ports.ubuntu.com/ubuntu-ports|https://${APT_MIRROR}/ubuntu-ports|g" \
           /etc/apt/sources.list \
    && apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-dev python3-venv python3-pip build-essential git curl ca-certificates \
      ffmpeg libsox3 sox libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install pip==25.2 setuptools==79.0.1 wheel==0.45.1 ninja==1.13.0

WORKDIR /app
COPY deploy/core/requirements-core.txt /tmp/core.txt
COPY deploy/core/requirements-cosyvoice.txt /tmp/cosyvoice.txt
# The engine's own dependency lists stay in engine/ (one authoritative copy) and
# are read from the repository root context, exactly like the two lists above.
COPY engine/requirements.txt /tmp/dh-requirements.txt
COPY engine/requirements-trt.txt /tmp/trt.txt
COPY engine/requirements-qwen.txt /tmp/qwen.txt

# /opt/engine (gateway, ASR, VAD, turn detection) is the /opt/models venv:
# CosyVoice runs with vLLM from the same environment in the default setup.
RUN --network=none --mount=from=wheels,target=/wheels \
    python3 -m venv /opt/models && \
    /opt/models/bin/pip install --no-index --find-links=/wheels/core -r /tmp/core.txt && \
    ln -s /opt/models /opt/engine
# Engine runtime dependencies (aiortc, Pillow), on top of the same venv.
RUN --network=none --mount=from=wheels,target=/wheels \
    /opt/engine/bin/pip install --no-index --find-links=/wheels/runtime -r /tmp/dh-requirements.txt
# TensorRT runtime for the TTS path (DH_TTS_TRT=1).
RUN --network=none --mount=from=wheels,target=/wheels \
    /opt/engine/bin/pip install --no-index --find-links=/wheels/trt -r /tmp/trt.txt
# CosyVoice's standalone venv, used when DH_TTS_VLLM=0.
RUN --network=none --mount=from=wheels,target=/wheels \
    python3 -m venv /opt/cosyvoice && \
    /opt/cosyvoice/bin/pip install --no-index --find-links=/wheels/cosyvoice -r /tmp/cosyvoice.txt
# Qwen uses a separate venv so CosyVoice can keep vLLM 0.11 / torch 2.8.
RUN --network=none --mount=from=wheels,target=/wheels \
    python3 -m venv /opt/qwen && \
    /opt/qwen/bin/pip install --no-index --find-links=/wheels/qwen -U pip setuptools wheel && \
    /opt/qwen/bin/pip install --no-index --find-links=/wheels/qwen torch==2.13.0 && \
    /opt/qwen/bin/pip install --no-index --find-links=/wheels/qwen -r /tmp/qwen.txt && \
    /opt/qwen/bin/python -c "import torch, vllm; assert '+cu130' in torch.__version__, torch.__version__; assert vllm.__version__.startswith('0.28')"

# CosyVoice source, pinned by the Roadmap submodule, and the TTS server script
# the tts service launches. The source lives in the `sources` build context
# (deploy/build-core.sh fills it), hence --from=sources.
COPY --from=sources CosyVoice /app/third_party/CosyVoice
COPY third_party/Roadmap/scripts/cosyvoice_server.py /app/scripts/cosyvoice_server.py

ENV PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ENV PATH=/opt/engine/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
