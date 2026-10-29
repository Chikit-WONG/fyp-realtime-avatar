#!/bin/bash
# All commands execute inside the already-owned allocation and genuine Conda.
set -euo pipefail
export R="$LIVEACT_ROOT" B="$FYP_ROOT" E="$FYP_CONDA_ROOT"
[ "$R" = /data/user/ckwong627/workdir/fyp-liveact-e-20261022-r3 ] && [ ! -L "$R" ] || { echo 'Unexpected E-candidate runtime root'; exit 2; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 AWS_EC2_METADATA_DISABLED=true
export HF_HOME="$R/cache/hf" TORCH_HOME="$R/cache/torch" TRITON_CACHE_DIR="$R/cache/triton" TORCHINDUCTOR_CACHE_DIR="$R/cache/torchinductor"
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$R/cache/xdg" NUMBA_CACHE_DIR="$R/cache/numba" CUDA_CACHE_PATH="$R/cache/cuda"
export TORCH_EXTENSIONS_DIR="$R/cache/torch-extensions" MPLCONFIGDIR="$R/cache/matplotlib" TMPDIR="$R/cache/tmp"
export LD_LIBRARY_PATH="${FYP_CUDA_COMPAT:-}/.singularity.d/libs"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export CUDA_HOME=/usr/local/cuda-12.8 C_INCLUDE_PATH=/usr/local/cuda-12.8/include
export PATH="$CUDA_HOME/bin:$E/liveact/bin:$PATH" PYTHONPATH="$R/deployment:$R/source/LiveAct"
export FYP_COMPILE=0 FYP_ATTENTION=sdpa FYP_STATIC_CACHE=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
action="$1"; shift
case "$action" in
 renderer)
  [[ "$2" = --report-dir=/* ]] || { echo 'Missing renderer report directory'; exit 2; }
  export FYP_BACKEND="$1" FYP_BACKEND_REPORT_DIR="${2#--report-dir=}"
  cd "$R/source/LiveAct"
  exec "$E/liveact/bin/python" -m torch.distributed.run --standalone --nproc_per_node=2 "$R/deployment/run_renderer.py" \
   --ckpt_dir "$R/models/LiveAct" --wav2vec_dir "$R/models/chinese-wav2vec2-base" \
   --size '320*544' --fp8_kv_cache --seed 42 --port 19600 --video_save_path "$R/results/videos";;
 gpucheck)
  [[ "$2" = --report-dir=/* ]] || { echo 'Missing GPU gate report directory'; exit 2; }
  cd "$R/source/LiveAct"
  exec "$E/liveact/bin/python" -m torch.distributed.run --standalone --nproc_per_node=2 "$R/deployment/check_gpu_backend.py" \
   --mode "$1" --vendor-root "$R/vendor/SoulX-LiveAct_CuDNN" --report-dir "${2#--report-dir=}";;
 qwen)
  export CUDA_HOME=/data/apps/cuda/13.0 PATH="/data/apps/cuda/13.0/bin:$E/qwen/bin:$PATH"
  exec "$E/qwen/bin/python" -m sglang.launch_server --model-path "$B/models/Qwen3.6-35B-A3B-FP8" --served-model-name qwen3.6-35b \
   --host 127.0.0.1 --port 19410 --context-length 8192 --mem-fraction-static 0.66 --max-total-tokens 8192 --max-mamba-cache-size 8 \
   --attention-backend triton --reasoning-parser qwen3 --enable-multimodal --mm-feature-transport cpu --disable-cuda-graph --max-running-requests 1 \
   --default-chat-template-kwargs '{"enable_thinking":false}';;
 asr)
  export ASR_MODEL="$B/models/nemotron-3.5-asr-streaming-0.6b" PYTHONPATH="$R/deployment"
  exec "$E/asr/bin/python" -m uvicorn asr_service:app --host 127.0.0.1 --port 19767 --no-access-log;;
 tts)
  export PYTHONPATH="$R/deployment:$B/source/CosyVoice:$B/source/CosyVoice/third_party/Matcha-TTS"
  export FYP_WETEXT_DIR="$B/models/wetext" TTS_MODEL="$B/models/Fun-CosyVoice3-0.5B-2512" VOICE_WAV="$R/assets/voice.wav" VOICE_TEXT="$R/assets/voice.txt"
  export PATH="$E/cosyvoice/bin:$PATH"
  export LD_LIBRARY_PATH="$E/cosyvoice/lib/python3.12/site-packages/nvidia/cudnn/lib:$E/cosyvoice/lib/python3.12/site-packages/nvidia/cublas/lib:$LD_LIBRARY_PATH"
  exec "$E/cosyvoice/bin/python" -m uvicorn tts_service:app --host 127.0.0.1 --port 19501 --no-access-log;;
 gateway|idle|warmup|controller|quality|boundary)
  set -a; source "$R/deployment/runtime.env"; set +a
  export PYTHONPATH="$R/deployment"
  case "$action" in
   gateway)
    [[ "$FYP_GATEWAY_MODULE" = app || "$FYP_GATEWAY_MODULE" = app_e ]] || exit 2
    exec "$E/liveact/bin/python" -m uvicorn "$FYP_GATEWAY_MODULE:app" --host 0.0.0.0 --port 19220 --no-access-log;;
   idle) exec "$E/liveact/bin/python" -m uvicorn idle_service:app --host 0.0.0.0 --port 19221 --no-access-log;;
   warmup) exec "$E/liveact/bin/python" "$R/deployment/startup_warmup.py" --root "$R" --job-id "$SLURM_JOB_ID" --audio "$WARMUP_AUDIO";;
   controller) exec "$E/liveact/bin/python" "$R/deployment/ablation_controller.py" "$@";;
   quality) exec "$E/liveact/bin/python" "$R/deployment/ablation_controller.py" quality "$@";;
   boundary) exec "$E/liveact/bin/python" "$R/deployment/validated_boundary_acceptance.py" "$@";;
  esac;;
 metadata) exec "$E/liveact/bin/python" "$R/deployment/integrated_metadata.py" "$@";;
 *) echo "Unknown integration action" >&2; exit 2;;
esac
