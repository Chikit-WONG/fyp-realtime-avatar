#!/bin/bash
#SBATCH --job-name=fyp-e-candidate
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:3
#SBATCH --mem=320G
#SBATCH --time=01:40:00
set -euo pipefail
export FYP_JOB_STARTED_EPOCH=$(date +%s)
umask 077
module load apptainer/1.4.5
R=${CANDIDATE_ROOT:?Provide the isolated integrated candidate root}
E=${FYP_CONDA_ROOT:?Provide the existing accepted genuine Conda environment root}
O=/data/user/ckwong627/workdir/fyp-renderer-lab-20260926
L=/data/user/ckwong627/workdir/fyp-liveact-20260923
B=/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922
C="$B/containers/python312-bookworm-dev.sif"
[ "$R" = /data/user/ckwong627/workdir/fyp-liveact-e-20261022-r3 ] && [ ! -L "$R" ] || { echo 'Unexpected E-candidate root'; exit 2; }
[[ "$E" = /data/user/ckwong627/workdir/*/envs ]] && [ ! -L "$E" ] || { echo 'Unexpected Conda root'; exit 2; }
export CANDIDATE_ROOT="$R" FYP_CONDA_ROOT="$E"
export FYP_REQUIRE_WARMUP=1 FYP_FIRST_BUFFER_S=.55 FYP_CONTROL_ENABLED=0
export FYP_IDLE_PORT=${FYP_IDLE_PORT:-18196} FYP_BROWSER_ORIGIN=${FYP_BROWSER_ORIGIN:-http://127.0.0.1:18190}
export FYP_BROWSER_WINDOW_S=300 FYP_BLOCK_TIMEOUT_S=1800
export FYP_RUN_LABEL=setup FYP_EXPERIMENT_ARM=setup FYP_EXPERIMENT_BLOCK=setup
export FYP_AUDIO_ADMISSION=validated_stream FYP_GATEWAY_MODULE=app FYP_BACKEND=cudnn_norm
export FYP_JOB_LIMIT_SECONDS=${FYP_JOB_LIMIT_SECONDS:-6000}
export FYP_PRIOR_ROUND_SECONDS=${FYP_PRIOR_ROUND_SECONDS:-11903}
[[ "$FYP_JOB_LIMIT_SECONDS" =~ ^[0-9]+$ ]] && [ "$FYP_JOB_LIMIT_SECONDS" -gt 60 ] && [ "$FYP_JOB_LIMIT_SECONDS" -le 6000 ] || exit 2
[[ "$FYP_PRIOR_ROUND_SECONDS" =~ ^[0-9]+$ ]] && [ "$FYP_PRIOR_ROUND_SECONDS" -ge 11903 ] || exit 2
[ "$((FYP_PRIOR_ROUND_SECONDS+FYP_JOB_LIMIT_SECONDS))" -le 18000 ] || { echo 'Cumulative CNY36 reservation exceeded'; exit 2; }
: "${WARMUP_AUDIO:?Provide the frozen short 16 kHz mono PCM16 audio fixture}"
export WARMUP_AUDIO
mkdir -p "$R/logs" "$R/results" "$R/cache/tmp" "$R/container-home"
OUT="$R/results/$SLURM_JOB_ID"
[ ! -e "$OUT" ] || { echo 'Refusing to overwrite existing job results'; exit 2; }
mkdir "$OUT"
export APPTAINER_CACHEDIR="$R/cache/apptainer"
export FYP_VALIDATE_TRANSITIONS=0
bash "$R/deployment/candidate_preflight.sh"
test -s "$R/fixtures/frozen/manifest.json"
test -s "$R/common-metadata-input.json"
test -s "$R/deployment/ablation_controller.py"
test -s "$R/deployment/app_e.py"
test -s "$R/deployment/reply_audio_budget_e.py"
IFS=',' read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
test "${#gpus[@]}" -eq 3
nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=name,memory.used --format=csv,noheader,nounits > "$OUT/gpu-start.txt"
awk -F, 'BEGIN{ok=1;n=0} {n++;if($1 !~ /H100/ || $2+0>2000)ok=0} END{exit !(ok && n==3)}' "$OUT/gpu-start.txt"
driver_major=$(nvidia-smi --id="${gpus[0]}" --query-gpu=driver_version --format=csv,noheader | cut -d. -f1)
compat=''
if [ "$driver_major" -lt 580 ]; then compat="$B/compat/usr/local/cuda-13.0/compat:"; fi
# This node can host unrelated allocations. Refuse every pre-existing service
# port before launching anything; a successful foreign /health is not readiness.
python3 -I - <<'PY'
import socket
ports = (19410, 19501, 19767, 19600, 19220, 19221)
for port in ports:
    with socket.socket() as probe:
        probe.settimeout(1)
        try:
            probe.connect(('127.0.0.1', port))
        except ConnectionRefusedError:
            continue
        except OSError as error:
            raise SystemExit(f'Cannot establish that service port {port} is free: {type(error).__name__}')
        raise SystemExit(f'Service port {port} is already occupied; no foreign process will be touched')
print('All six integration service ports were free before startup')
PY
source "$R/deployment/owned_processes.sh"
owned_processes_init 15
common_pids=(); arm_pids=()
container(){
 local gpu="$1"; shift
 APPTAINERENV_CUDA_VISIBLE_DEVICES="$gpu" apptainer --config "$L/runtime/apptainer.conf" exec --nv --cleanenv \
  --home "$R/container-home:/home/ckwong627" \
  --bind "$R:$R,$E:$E:ro,$O:$O:ro,$L:$L:ro,$B:$B:ro,/usr/local/cuda-12.8:/usr/local/cuda-12.8:ro,/data/apps/cuda/13.0:/data/apps/cuda/13.0:ro" \
  --env "LIVEACT_ROOT=$R,LAB_ROOT=$R,RENDERER=liveact,FYP_ROOT=$B,FYP_CONDA_ROOT=$E,FYP_CUDA_COMPAT=$compat,SLURM_JOB_ID=$SLURM_JOB_ID,SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-${SLURM_NODELIST:-}},FYP_REQUIRE_WARMUP=1,FYP_FIRST_BUFFER_S=$FYP_FIRST_BUFFER_S,FYP_CONTROL_ENABLED=0,FYP_IDLE_PORT=$FYP_IDLE_PORT,FYP_BROWSER_ORIGIN=$FYP_BROWSER_ORIGIN,FYP_RUN_LABEL=$FYP_RUN_LABEL,FYP_EXPERIMENT_ARM=$FYP_EXPERIMENT_ARM,FYP_EXPERIMENT_BLOCK=$FYP_EXPERIMENT_BLOCK,FYP_AUDIO_ADMISSION=$FYP_AUDIO_ADMISSION,FYP_GATEWAY_MODULE=$FYP_GATEWAY_MODULE,FYP_BACKEND=$FYP_BACKEND,FYP_JOB_LIMIT_SECONDS=$FYP_JOB_LIMIT_SECONDS,FYP_PRIOR_ROUND_SECONDS=$FYP_PRIOR_ROUND_SECONDS,FYP_JOB_STARTED_EPOCH=$FYP_JOB_STARTED_EPOCH,FYP_BROWSER_WINDOW_S=300,FYP_BLOCK_TIMEOUT_S=1800,WARMUP_AUDIO=$WARMUP_AUDIO" \
  "$C" bash "$R/deployment/integrated_container.sh" "$@"
}
export -f container
export R E O L B C compat
start(){
 local scope="$1" gpu="$2" log="$3"; shift 3
 owned_start bash -c 'container "$@"' bash "$gpu" "$@" > "$R/logs/$log-$SLURM_JOB_ID.log" 2>&1
 if [ "$scope" = common ]; then common_pids+=("$OWNED_LAST_PID"); else arm_pids+=("$OWNED_LAST_PID"); fi
}
check_alive(){
 local pid
 for pid in "${common_pids[@]}" "${arm_pids[@]}"; do
  owned_same "$pid" "${OWNED_START[$pid]}" "$pid" || { echo "Owned service exited ($pid)" >&2; return 1; }
 done
}
ready(){
 local url="$1" tries="$2" renderer_log="${3:-}"
 for ((attempt=0; attempt<tries; attempt++)); do
  check_alive
  if [ -n "$renderer_log" ] && grep -qE '\[Warmup\].*failed:|torch.distributed.elastic.multiprocessing.errors.ChildFailedError' "$renderer_log"; then
   echo 'Renderer initialization failed' >&2; return 1
  fi
  if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then return 0; fi
  sleep 2
 done
 echo "Readiness deadline exceeded: $url" >&2; return 1
}
stop_arm(){
 # Use the same checked PID/start-time/session cleanup as full job exit.
 # Shrink only the target list; identities remain recorded for final cleanup.
 local -a saved=("${OWNED_PIDS[@]}")
 OWNED_PIDS=("${arm_pids[@]}")
 owned_cleanup
 OWNED_PIDS=("${saved[@]}")
 arm_pids=()
 for port in 19600 19220 19221; do
  if (echo > "/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
   echo "Previous arm listener survived cleanup on $port" >&2; return 1
  fi
 done
}
owned_start nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,index,uuid,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits -l 5 > "$R/logs/gpu-$SLURM_JOB_ID.csv" 2>&1
common_pids+=("$OWNED_LAST_PID")
container "$CUDA_VISIBLE_DEVICES" metadata "--out=$OUT" > "$R/logs/metadata-$SLURM_JOB_ID.log" 2>&1
for gate in cudnn_norm; do
 container "${gpus[1]},${gpus[2]}" gpucheck "$gate" "--report-dir=$OUT/gpu-preflight-$gate" > "$R/logs/gpu-preflight-$gate-$SLURM_JOB_ID.log" 2>&1
done
start common "${gpus[0]}" qwen qwen
start common "${gpus[0]}" asr asr
start common "${gpus[0]}" tts tts
for port in 19410 19501 19767; do ready "http://127.0.0.1:$port/health" 420; done
# Prepare frozen spoken inputs once after TTS is ready. These are replayed
# through the browser VAD, not substituted for actual response inference.
container '' controller prepare-fixtures --job-id "$SLURM_JOB_ID" > "$R/logs/fixtures-$SLURM_JOB_ID.log" 2>&1
while true; do
 check_alive
 next_code=0
 next=$(container '' controller next-block --job-id "$SLURM_JOB_ID") || next_code=$?
 if [ "$next_code" -eq 3 ]; then break; fi
 [ "$next_code" -eq 0 ] || { echo 'Controller refused next block' >&2; exit "$next_code"; }
 IFS=$'\t' read -r block backend gateway admission buffer extra <<< "$next"
 [[ "$block" =~ ^(smoke-r0-g|main-r[12]-(e|g))$ ]] && [ -z "${extra:-}" ] || { echo 'Invalid block configuration' >&2; exit 2; }
 [[ "$backend" = cudnn_norm && "$buffer" = 0.55 ]] || exit 2
 if [[ "${block##*-}" = e ]]; then
  [[ "$gateway" = app_e && "$admission" = early_chunks ]] || exit 2
 else
  [[ "$gateway" = app && "$admission" = validated_stream ]] || exit 2
 fi
 export FYP_RUN_LABEL="$block" FYP_EXPERIMENT_BLOCK="$block" FYP_EXPERIMENT_ARM="${block##*-}"
 export FYP_BACKEND="$backend" FYP_GATEWAY_MODULE="$gateway" FYP_AUDIO_ADMISSION="$admission" FYP_FIRST_BUFFER_S="$buffer"
 echo "Starting $block backend=$backend gateway=$gateway audio=$admission buffer=$buffer"
 start arm "${gpus[1]},${gpus[2]}" "renderer-$block" renderer "$backend" "--report-dir=$OUT/$block-backend"
 # Expose the control plane while the renderer loads. The browser sees warming
 # and keeps its heartbeat; inference remains gated until real warmup completes.
 start arm '' "gateway-$block" gateway
 start arm '' "idle-$block" idle
 ready http://127.0.0.1:19220/health 45
 ready http://127.0.0.1:19221/openapi.json 45
 ready http://127.0.0.1:19600/fyp/health 420 "$R/logs/renderer-$block-$SLURM_JOB_ID.log"
 container '' warmup > "$R/logs/startup-warmup-$block-$SLURM_JOB_ID.log" 2>&1
 container '' controller ready --job-id "$SLURM_JOB_ID" --block-id "$block"
 block_started=$SECONDS
 while true; do
  check_alive
  [ "$((SECONDS-block_started))" -lt 1800 ] || { echo 'Block exceeded hard 30-minute watchdog' >&2; exit 4; }
  state=$(container '' controller status --job-id "$SLURM_JOB_ID" --block-id "$block")
  case "$state" in
   complete) break;;
   running) sleep 2;;
   *) echo "Controller stopped block: $state" >&2; exit 4;;
  esac
 done
 # Matched frozen-PCM quality clips are separate from native E2E trials.
 # Generate only once for each main arm, with that arm's warmed renderer.
 if [[ "$block" = main-r1-* ]]; then
  container '' quality --job-id "$SLURM_JOB_ID" --block-id "$block" > "$R/logs/quality-$block-$SLURM_JOB_ID.log" 2>&1
 fi
 # Keep boundary acceptance separate from latency statistics and reuse the
 # already-warm candidate services. A failed suite stops before the next block.
 if [[ "$block" = main-r1-g ]]; then
  container '' boundary --root "$R" --job-id "$SLURM_JOB_ID" --block-id "$block" --arm g > "$R/logs/boundary-$block-$SLURM_JOB_ID.log" 2>&1
  container '' controller boundary-check --job-id "$SLURM_JOB_ID" --block-id "$block"
 fi
 stop_arm
 echo "Completed $block; gateway and renderer processes released."
done
container '' controller finish --job-id "$SLURM_JOB_ID"
printf 'All controller blocks completed; leaving allocation for Slurm cleanup.\n' > "$OUT/ablation.complete"
echo 'Ablation sequence complete; releasing all owned GPU services.'
