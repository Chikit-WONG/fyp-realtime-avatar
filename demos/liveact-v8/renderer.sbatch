#!/bin/bash
#SBATCH --job-name=fyp-renderer-lab
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=320G
#SBATCH --time=01:00:00
set -euo pipefail
umask 077
module load apptainer/1.4.5
R=/data/user/ckwong627/workdir/fyp-renderer-lab-20260926
L=/data/user/ckwong627/workdir/fyp-liveact-20260923
: "${RENDERER:?Choose musetalk, flashtalk or liveact}"
B=/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922
C="$B/containers/python312-bookworm-dev.sif"
cd "$R/deployment"
bash "$R/deployment/preflight.sh" "$RENDERER"
set -a
source "$R/deployment/runtime.env"
set +a
export LIVEACT_ROOT="$R" LAB_ROOT="$R" FYP_ROOT="$B" RENDERER PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 AWS_EC2_METADATA_DISABLED=true
export HF_HOME="$R/cache/hf" TORCH_HOME="$R/cache/torch" APPTAINER_CACHEDIR="$R/cache/apptainer"
export TRITON_CACHE_DIR="$R/cache/triton" TORCHINDUCTOR_CACHE_DIR="$R/cache/torchinductor"
export PYTHONPATH="$R/deployment"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy SLACK_BOT_TOKEN SLACK_CHANNEL
IFS=',' read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
if [ "$RENDERER" = liveact ]; then test "${#gpus[@]}" -eq 3; else test "${#gpus[@]}" -eq 2; fi
pids=()
monitor_pid=''
cleanup(){ trap - EXIT INT TERM; for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; if [ -n "$monitor_pid" ]; then kill "$monitor_pid" 2>/dev/null || true; fi; wait || true; }
trap cleanup EXIT INT TERM
nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 > "$R/logs/gpu-$SLURM_JOB_ID.csv" 2>&1 &
monitor_pid=$!
driver_major=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
FYP_CUDA_COMPAT=""
if [ "$driver_major" -lt 580 ]; then FYP_CUDA_COMPAT="$B/compat/usr/local/cuda-13.0/compat:"; fi
service(){
 local gpu="$1" command="$2" log="$3"
 APPTAINERENV_CUDA_VISIBLE_DEVICES="$gpu" apptainer --config "$L/runtime/apptainer.conf" exec --nv --cleanenv --home "$R/container-home:/home/ckwong627" \
  --bind "$R:$R,$L:$L,$B:$B,/usr/local/cuda-12.8:/usr/local/cuda-12.8:ro,/data/apps/cuda/13.0:/data/apps/cuda/13.0:ro" \
  --env "LIVEACT_ROOT=$R,LAB_ROOT=$R,RENDERER=$RENDERER,FYP_ROOT=$B,FYP_CUDA_COMPAT=$FYP_CUDA_COMPAT,SLURM_JOB_ID=$SLURM_JOB_ID" "$C" bash -c '
    set -euo pipefail
    export R="$LIVEACT_ROOT" B="$FYP_ROOT"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 AWS_EC2_METADATA_DISABLED=true
    export HF_HOME="$R/cache/hf" TORCH_HOME="$R/cache/torch" TRITON_CACHE_DIR="$R/cache/triton" TORCHINDUCTOR_CACHE_DIR="$R/cache/torchinductor"
    export LD_LIBRARY_PATH="${FYP_CUDA_COMPAT}/.singularity.d/libs"
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
    unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
    exec bash -euo pipefail -c "$1"
  ' bash "$command" > "$R/logs/$log-$SLURM_JOB_ID.log" 2>&1 &
 pids+=("$!")
}
if [ "$RENDERER" = liveact ]; then
service "${gpus[1]},${gpus[2]}" '
 export CUDA_HOME=/usr/local/cuda-12.8 FYP_COMPILE=0 FYP_ATTENTION=sdpa
 export PATH="$CUDA_HOME/bin:$R/envs/liveact/bin:$PATH" PYTHONPATH="$R/deployment:$R/source/LiveAct"
 cd "$R/source/LiveAct"
 python -c "import torch; from model_liveact.model_memory_sp import USE_SAGEATTN; from yunchang.kernels import AttnType; assert torch.cuda.device_count()==2; assert not USE_SAGEATTN; assert AttnType.TORCH_FLASH; print('\''Renderer GPU and SDPA preflight passed'\'', flush=True)"
 exec python -m torch.distributed.run --standalone --nproc_per_node=2 demo.py \
  --ckpt_dir "$R/models/LiveAct" --wav2vec_dir "$R/models/chinese-wav2vec2-base" \
  --size "320*544" --fp8_kv_cache --port 19600 --video_save_path "$R/results/videos"
' renderer
else
service "${gpus[1]}" '
 export PYTHONPATH="$R/deployment" FYP_COMPILE=0
 export CUDA_HOME=/usr/local/cuda-12.8 C_INCLUDE_PATH=/usr/local/cuda-12.8/include
 export PATH="$CUDA_HOME/bin:$R/envs/liveact/bin:$PATH"
 exec python "$R/deployment/renderer_service.py"
' renderer
fi
service "${gpus[0]}" '
 export CUDA_HOME=/data/apps/cuda/13.0 PATH="/data/apps/cuda/13.0/bin:$B/envs/qwen-container/bin:$PATH"
 exec python -m sglang.launch_server --model-path "$B/models/Qwen3.6-35B-A3B-FP8" --served-model-name qwen3.6-35b \
 --host 127.0.0.1 --port 19410 --context-length 8192 --mem-fraction-static 0.66 --max-total-tokens 8192 --max-mamba-cache-size 8 \
 --attention-backend triton --reasoning-parser qwen3 --enable-multimodal --mm-feature-transport cpu --disable-cuda-graph --max-running-requests 1 \
 --default-chat-template-kwargs '\''{"enable_thinking":false}'\''
' qwen
service "${gpus[0]}" '
 export ASR_MODEL="$B/models/nemotron-3.5-asr-streaming-0.6b" PYTHONPATH="$R/deployment"
 exec "$R/envs/asr/bin/python" -m uvicorn asr_service:app --host 127.0.0.1 --port 19767 --no-access-log
' independent-asr
service "${gpus[0]}" '
 export PYTHONPATH="$R/deployment:$B/source/CosyVoice:$B/source/CosyVoice/third_party/Matcha-TTS"
 export FYP_WETEXT_DIR="$B/models/wetext" TTS_MODEL="$B/models/Fun-CosyVoice3-0.5B-2512" VOICE_WAV="$R/assets/voice.wav" VOICE_TEXT="$R/assets/voice.txt"
 export LD_LIBRARY_PATH="$B/envs/cosyvoice/lib/python3.12/site-packages/nvidia/cudnn/lib:$B/envs/cosyvoice/lib/python3.12/site-packages/nvidia/cublas/lib:$LD_LIBRARY_PATH"
 exec "$B/envs/cosyvoice/bin/python" -m uvicorn tts_service:app --host 127.0.0.1 --port 19501 --no-access-log
' independent-tts

for attempt in $(seq 1 600); do
 for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null || { echo "Service exited: $pid"; exit 1; }; done
 ready=1
 for port in 19410 19501 19767; do curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1 || ready=0; done
 curl -fsS --max-time 2 http://127.0.0.1:19600/fyp/health >/dev/null 2>&1 || ready=0
 if [ "$ready" -eq 1 ]; then break; fi
 sleep 2
done
test "$ready" -eq 1
service '' '
 set -a;source "$R/deployment/runtime.env";set +a
 export PYTHONPATH="$R/deployment"
 exec "$R/envs/liveact/bin/python" -m uvicorn app:app --host 0.0.0.0 --port 19220 --no-access-log
' gateway
if [ "$RENDERER" = liveact ]; then
service '' '
 set -a;source "$R/deployment/runtime.env";set +a
 export PYTHONPATH="$R/deployment"
 exec "$R/envs/liveact/bin/python" -m uvicorn idle_service:app --host 0.0.0.0 --port 19221 --no-access-log
' idle-service
fi
for attempt in $(seq 1 30); do curl -fsS http://127.0.0.1:19220/health >/dev/null && break || sleep 2; done
# Tests run inside this allocation and end it immediately on completion/failure.
# Interactive launches use LAB_MODE=interactive and the original one-hour cap.
if [ "${LAB_MODE:-test}" = test ]; then
 APPTAINERENV_LAB_ROOT="$R" APPTAINERENV_RENDERER="$RENDERER" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID" APPTAINERENV_FYP_DEMO_KEY="$FYP_DEMO_KEY" \
 apptainer --config "$L/runtime/apptainer.conf" exec --cleanenv --bind "$R:$R,$L:$L,$B:$B" "$C" \
 "$R/envs/liveact/bin/python" "$R/deployment/validate_dialogue.py" \
 >"$R/logs/validation-$RENDERER-$SLURM_JOB_ID.log" 2>&1
else
 wait -n "${pids[@]}"
fi

