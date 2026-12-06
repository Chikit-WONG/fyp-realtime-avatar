#!/usr/bin/env bash
set -euo pipefail

# Rule 9: this service validates its own super-resolution checkpoint before
# starting, read-only.  Everything is driven by LIVEACT_SR_* variables so a new
# backend only has to declare its kind and checkpoint, not more shell:
#
#   LIVEACT_SR_SCALE        <2 means SR is off and nothing is checked
#   LIVEACT_SR_KIND         backend name, for the log line only
#   LIVEACT_SR_WEIGHTS      checkpoint path (must be readable)
#   LIVEACT_SR_MIN_BYTES    minimum plausible size (default 1e6); a deployment
#                           raises it to its own checkpoint size, e.g. 2e7 for
#                           the BasicVSR++ one
#   LIVEACT_SR_FORK_SAFE_PYTHON
#                           1 (default when SR is on) exports the torch.compile
#                           variables below, 0 skips them
#
# "start-liveact --preflight" runs just this part and exits, which is what the
# compose command of the liveact service calls: that service overrides the image
# entrypoint and runs demo.py itself, and without the check the deployment would
# only fail later, inside the worker.
sr_preflight() {
  if (( ${LIVEACT_SR_SCALE:-0} < 2 )); then
    return 0
  fi
  local weights="${LIVEACT_SR_WEIGHTS:-}" kind="${LIVEACT_SR_KIND:-unknown}"
  local min_bytes="${LIVEACT_SR_MIN_BYTES:-1000000}"
  if [[ -z "$weights" || ! -s "$weights" ]]; then
    echo "LIVEACT_SR_SCALE=${LIVEACT_SR_SCALE} (kind=${kind}) needs a readable LIVEACT_SR_WEIGHTS, got '${weights}'" >&2
    return 1
  fi
  local have
  have=$(stat -c%s "$weights")
  if (( have < min_bytes )); then
    echo "SR checkpoint looks missing or truncated: $weights is ${have} bytes (< LIVEACT_SR_MIN_BYTES=${min_bytes})" >&2
    return 1
  fi
  echo "SR checkpoint ok: kind=${kind} $weights (${have} bytes)"
  if [[ "${LIVEACT_SR_FORK_SAFE_PYTHON:-1}" != "0" ]]; then
    # torch.compile inside this worker must not fork: PyTorch symbolizes its C++
    # backtraces by shelling out to addr2line (popen = fork), which deadlocks in
    # this ~160-thread process (the worker freezes and demo.py then blocks
    # reading the VAE socket).  dladdr symbolizes in-process; the other two keep
    # the inductor compile pool from being warmed inside the process.
    export TORCH_SYMBOLIZE_MODE="${TORCH_SYMBOLIZE_MODE:-dladdr}"
    export TORCH_WARM_POOL="${TORCH_WARM_POOL:-0}"
    export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
    echo "fork-safe compile env: TORCH_SYMBOLIZE_MODE=$TORCH_SYMBOLIZE_MODE TORCH_WARM_POOL=$TORCH_WARM_POOL TORCHINDUCTOR_COMPILE_THREADS=$TORCHINDUCTOR_COMPILE_THREADS"
  fi
}

if [[ "${1:-}" == "--preflight" ]]; then
  sr_preflight
  exit $?
fi
sr_preflight
export SOULX_MODEL_ROOT=/data/models SOULX_MODEL_CACHE_ROOT=/data/models/.cache/soulx-liveact
# LiveAct pins every model cache under /data/models and overwrites the HF and
# torch cache variables itself, so setting those here has no effect. Only
# CUDA_CACHE_PATH and XDG_CACHE_HOME survive for it to use. The cache root holds
# the verified LPIPS AlexNet weight and must be mounted writable.
export CUDA_CACHE_PATH=/cache/compile/liveact-cuda XDG_CACHE_HOME=/cache/liveact
mkdir -p "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME" /state/runs /state/gallery
exec torchrun --nproc_per_node=1 --master_port=29550 demo.py \
  --ckpt_dir /data/models/liveact/LiveAct \
  --wav2vec_dir /data/models/liveact/chinese-wav2vec2-base \
  --mask_model_dir /data/models/liveact/BiRefNet_lite-matting \
  --size '256*416' --host 0.0.0.0 --port 5010 --seed 42 --fp8_kv_cache \
  --mask_device cuda:1 --pipeline_vae_device cuda:1 \
  --artifact_root /state/runs --gallery_root /state/gallery \
  --chunk-schedule "${DH_CHUNK_SCHEDULE:-1,5,2}"
