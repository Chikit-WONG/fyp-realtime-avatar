# Sourced by the start_* scripts. With GPU_MPS=1 every GPU process joins one
# CUDA MPS server, so LLM, TTS, ASR and the LiveAct VAE run their kernels side
# by side on GPU1 instead of time-slicing whole contexts.
#
# The daemon only sees MPS_GPUS; client CUDA_VISIBLE_DEVICES indices are
# relative to that list, so keep it 0,1 while clients use the physical 0/1.
# An MPS server failure takes every client down with it; stop the daemon with
# `echo quit | CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe nvidia-cuda-mps-control`.
if [[ "${GPU_MPS:-0}" == "1" ]]; then
  MPS_DIR="${MPS_DIR:-/tmp/mps-roadmap}"
  export CUDA_MPS_PIPE_DIRECTORY="$MPS_DIR/pipe" CUDA_MPS_LOG_DIRECTORY="$MPS_DIR/log"
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  if ! pgrep -u "$(id -u)" -f '^nvidia-cuda-mps-control -d' >/dev/null; then
    CUDA_VISIBLE_DEVICES="${MPS_GPUS:-0,1}" nvidia-cuda-mps-control -d
  fi
fi
