#!/bin/bash
set -euo pipefail
R=$LIVEACT_ROOT
M=$FYP_MANUAL_ROOT
E=$FYP_CONDA_ROOT
[ "$M" = /data/user/ckwong627/workdir/fyp-liveact-r6b-experience-20261025-r8 ] && [ ! -L "$M" ] || exit 2
[ "$R" = /data/user/ckwong627/workdir/fyp-liveact-e-20261022-r3 ] && [ ! -L "$R" ] || exit 2
[ "$E" = /data/user/ckwong627/workdir/fyp-senior-study-20261015/liveact-candidate/envs ] || exit 2
if [ "$1" = pathprobe ]; then
 export PYTHONDONTWRITEBYTECODE=1
 exec "$E/liveact/bin/python" -I "$M/renderer_bootstrap.py" --probe-job-paths
fi
if [ "$1" = audioequivalence ]; then
 # A real target-Conda CPU tensor/resample check; no model or CUDA use.
 [ -z "${CUDA_VISIBLE_DEVICES:-}" ] || exit 2
 export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
 export PATH="$E/liveact/bin:$PATH"
 export PYTHONPATH="$M/deployment:$M:$R/deployment"
 exec "$E/liveact/bin/python" "$M/deployment/verify_target_audio.py" \
  --root "$M" --job-id "$SLURM_JOB_ID" --out "$M/results/$SLURM_JOB_ID/audio-snapshot-equivalence.json" \
  --audio-features "$R/deployment/audio_features.py" --demo "$R/source/LiveAct/demo.py"
fi
if [ "$1" = warmup ]; then
 export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
 export PYTHONPATH="$M:$M/deployment:$R/deployment"
 set -a; source "$R/deployment/runtime.env"; set +a
 exec "$E/liveact/bin/python" "$M/r4_warmup.py"
fi
if [ "$1" = gateway ]; then
 export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
 export PYTHONPATH="$M:$M/deployment:$R/deployment"
 set -a; source "$R/deployment/runtime.env"; set +a
 exec "$E/liveact/bin/python" -m uvicorn manual_gateway:app --host 0.0.0.0 --port 19220 --no-access-log
fi
if [ "$1" = renderer ] || [ "$1" = fp8preflight ]; then
 # Same environment and model arguments as the hash-pinned G renderer. Only
 # the explicit per-rank bootstrap entry point changes; old files stay intact.
 export B="$FYP_ROOT"
 export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 AWS_EC2_METADATA_DISABLED=true
 export HF_HOME="$M/cache/hf" TORCH_HOME="$M/cache/torch" TRITON_CACHE_DIR="$M/cache/triton" TORCHINDUCTOR_CACHE_DIR="$M/cache/torchinductor"
 export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$M/cache/xdg" NUMBA_CACHE_DIR="$M/cache/numba" CUDA_CACHE_PATH="$M/cache/cuda"
 export TORCH_EXTENSIONS_DIR="$M/cache/torch-extensions" MPLCONFIGDIR="$M/cache/matplotlib" TMPDIR="$M/cache/tmp"
 export LD_LIBRARY_PATH="${FYP_CUDA_COMPAT:-}/.singularity.d/libs"
 export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
 export CUDA_HOME=/usr/local/cuda-12.8 C_INCLUDE_PATH=/usr/local/cuda-12.8/include
 export PATH="$CUDA_HOME/bin:$E/liveact/bin:$PATH" PYTHONPATH="$M:$M/deployment:$R/deployment:$R/source/LiveAct"
 export FYP_COMPILE=0 FYP_ATTENTION=sdpa FYP_STATIC_CACHE=1
 unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
 action="$1"; shift
 [ "$1" = cudnn_norm ] && [[ "$2" = --report-dir=/* ]] || exit 2
 export FYP_BACKEND="$1" FYP_BACKEND_REPORT_DIR="${2#--report-dir=}"
 cd "$R/source/LiveAct"
 if [ "$action" = fp8preflight ]; then
  exec "$E/liveact/bin/python" -m torch.distributed.run --standalone --nproc_per_node=2 "$M/fp8_preflight.py" --report-dir "$FYP_BACKEND_REPORT_DIR"
 fi
 exec "$E/liveact/bin/python" -m torch.distributed.run --standalone --nproc_per_node=2 "$M/renderer_bootstrap.py" \
  --ckpt_dir "$R/models/LiveAct" --wav2vec_dir "$R/models/chinese-wav2vec2-base" \
  --size '320*544' --fp8_kv_cache --seed 42 --port 19600 --video_save_path "$M/results/$SLURM_JOB_ID/videos"
fi
case "$1" in
 qwen|asr|tts) export PYTHONPATH="$M";exec "$E/liveact/bin/python" -B "$M/common_service.py" "$1";;
 gpucheck)
  shift
  [[ "$2" = --report-dir=/* ]] || exit 2
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
  export HF_HOME="$M/cache/hf" TORCH_HOME="$M/cache/torch" TRITON_CACHE_DIR="$M/cache/triton" TORCHINDUCTOR_CACHE_DIR="$M/cache/torchinductor" XDG_CACHE_HOME="$M/cache/xdg" NUMBA_CACHE_DIR="$M/cache/numba" CUDA_CACHE_PATH="$M/cache/cuda" TORCH_EXTENSIONS_DIR="$M/cache/torch-extensions" MPLCONFIGDIR="$M/cache/matplotlib" TMPDIR="$M/cache/tmp"
  export LD_LIBRARY_PATH="${FYP_CUDA_COMPAT:-}/.singularity.d/libs" CUDA_HOME=/usr/local/cuda-12.8 C_INCLUDE_PATH=/usr/local/cuda-12.8/include
  export PATH="$CUDA_HOME/bin:$E/liveact/bin:$PATH" PYTHONPATH="$R/deployment:$R/source/LiveAct"
  export FYP_COMPILE=0 FYP_ATTENTION=sdpa FYP_STATIC_CACHE=1
  cd "$R/source/LiveAct"
  exec "$E/liveact/bin/python" -m torch.distributed.run --standalone --nproc_per_node=2 "$R/deployment/check_gpu_backend.py" --mode "$1" --vendor-root "$R/vendor/SoulX-LiveAct_CuDNN" --report-dir "${2#--report-dir=}";;
 idle) export PYTHONPATH="$R/deployment";set -a;source "$R/deployment/runtime.env";set +a;exec "$E/liveact/bin/python" -m uvicorn idle_service:app --host 0.0.0.0 --port 19221 --no-access-log;;
 *) exit 2;;
esac
