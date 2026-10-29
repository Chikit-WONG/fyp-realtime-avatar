#!/bin/bash
#SBATCH --job-name=fyp-liveact-r6b-experience-r8
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:3
#SBATCH --mem=320G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@60
set -euo pipefail
umask 077
module load apptainer/1.4.5
R=/data/user/ckwong627/workdir/fyp-liveact-e-20261022-r3
M=${FYP_MANUAL_ROOT:?Provide the manual launcher root}
[ "$M" = /data/user/ckwong627/workdir/fyp-liveact-r6b-experience-20261025-r8 ] && [ ! -L "$M" ] && [ "$(readlink -f "$M")" = "$M" ] || exit 2
[[ "${SLURM_JOB_ID:-}" =~ ^[1-9][0-9]*$ ]] || exit 2
# Check all submitted runtime and overlay payload hashes and the frozen G runtime first.
python3 -I "$M/remote_control.py" check-runtime
E=/data/user/ckwong627/workdir/fyp-senior-study-20261015/liveact-candidate/envs
O=/data/user/ckwong627/workdir/fyp-renderer-lab-20260926
L=/data/user/ckwong627/workdir/fyp-liveact-20260923
B=/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922
C="$B/containers/python312-bookworm-dev.sif"
[ "$R" = /data/user/ckwong627/workdir/fyp-liveact-e-20261022-r3 ] && [ ! -L "$R" ] || { echo 'Unexpected E-candidate root'; exit 2; }
[[ "$E" = /data/user/ckwong627/workdir/*/envs ]] && [ ! -L "$E" ] || { echo 'Unexpected Conda root'; exit 2; }
export CANDIDATE_ROOT="$R" FYP_CONDA_ROOT="$E"
export FYP_REQUIRE_WARMUP=1 FYP_FIRST_BUFFER_S=.55 FYP_CONTROL_ENABLED=0
export FYP_IDLE_PORT=${FYP_IDLE_PORT:-18196} FYP_BROWSER_ORIGIN=${FYP_BROWSER_ORIGIN:-http://127.0.0.1:18190}
export FYP_BROWSER_WINDOW_S=0
export FYP_REFERENCE_CATALOG="$M/assets/references/catalog.json"
export FYP_RUN_LABEL=continuity-r6b FYP_EXPERIMENT_ARM=anchor FYP_EXPERIMENT_BLOCK=voice-idle
export FYP_AUDIO_ADMISSION=validated_stream FYP_GATEWAY_MODULE=app FYP_BACKEND=cudnn_norm
export FYP_CONTINUITY_SPLICE=1 FYP_CONTINUITY_MAX_AHEAD_FRAMES=64 FYP_CONTINUITY_SESSION_LIMIT_SECONDS=180
export FYP_BINARY_MEDIA_V1=1 FYP_AUDIO_STAGE_TIMING=1 FYP_AUDIO_PLAN_SNAPSHOT=1
export FYP_JOB_LIMIT_SECONDS=2700
[[ "${FYP_EXPERIENCE_RESERVATION:-}" =~ ^r-[0-9a-f]{32}$ ]] || exit 2
# Slurm StartTime, including any prolog, owns the deadline. Never extend it by
# starting this script's stopwatch after the allocation already began.
FYP_JOB_STARTED_EPOCH=$(python3 -I - <<'PY'
from datetime import datetime
import os,re,subprocess,time
text=subprocess.check_output(['scontrol','show','job','--oneliner',os.environ['SLURM_JOB_ID']],text=True,timeout=10)
fields=dict(re.findall(r'(\w+)=([^ ]+)',text.strip()))
assert fields.get('JobId')==os.environ['SLURM_JOB_ID'] and fields.get('JobState')=='RUNNING'
assert fields.get('JobName')=='fyp-liveact-r6b-experience-r8' and fields.get('WorkDir')==os.environ['FYP_MANUAL_ROOT']
assert fields.get('Command')==os.environ['FYP_MANUAL_ROOT']+'/interactive.sbatch' and fields.get('Account')=='ckwong627' and fields.get('Partition')=='acd_u' and fields.get('UserId','').split('(')[0]=='ckwong627'
assert fields.get('NumCPUs')=='24' and fields.get('Requeue')=='0' and fields.get('Restarts')=='0' and 'gres/gpu=3' in fields.get('AllocTRES','').split(',')
assert fields.get('Comment')==os.environ['FYP_EXPERIENCE_RESERVATION']+':'+os.environ['FYP_MANUAL_PAYLOAD_SHA256']
import sys
sys.path.insert(0,os.environ['FYP_MANUAL_ROOT'])
from experience_guard import owned_receipt
receipt=owned_receipt(os.environ['SLURM_JOB_ID'],os.environ['FYP_EXPERIENCE_RESERVATION']);assert receipt['payload_sha256']==os.environ['FYP_MANUAL_PAYLOAD_SHA256']
match=re.fullmatch(r'(?:(\d+)-)?(\d+):(\d+):(\d+)',fields['TimeLimit'])
assert match
day,hour,minute,second=(int(v or 0) for v in match.groups())
limit=day*86400+hour*3600+minute*60+second
assert limit==int(os.environ['FYP_JOB_LIMIT_SECONDS']) and limit==2700
start=int(datetime.fromisoformat(fields['StartTime']).timestamp())
assert 0<=time.time()-start<limit-60
print(start)
PY
)
export FYP_JOB_STARTED_EPOCH
WARMUP_AUDIO="$R/fixtures/voice-input-16k.wav"
export WARMUP_AUDIO
mkdir -p "$M/cache/tmp" "$M/home" "$M/results" "$M/logs"
OUT="$M/results/$SLURM_JOB_ID"
[ ! -e "$OUT" ] && [ ! -L "$OUT" ] || { echo 'Refusing to overwrite existing job results'; exit 2; }
mkdir "$OUT"
export OUT
LIVEACT_ROOT="$R" python3 -I "$M/renderer_bootstrap.py" --prepare-job-paths
mkdir "$OUT/videos"
plan_json=$(python3 -I "$M/remote_control.py" install-plan)
FYP_REFERENCE_VALIDATION_PLAN=$(printf '%s' "$plan_json" | python3 -c 'import json,sys;print(json.load(sys.stdin)["path"])')
FYP_REFERENCE_VALIDATION_SHA256=$(printf '%s' "$plan_json" | python3 -c 'import json,sys;print(json.load(sys.stdin)["sha256"])')
export FYP_REFERENCE_VALIDATION_PLAN FYP_REFERENCE_VALIDATION_SHA256
export APPTAINER_CACHEDIR="$M/cache/apptainer"
export FYP_VALIDATE_TRANSITIONS=0
timeout --signal=TERM --kill-after=5s 180s bash "$M/candidate_preflight.sh"
test -s "$WARMUP_AUDIO"
export FYP_GPU_IDENTITY_REPORT="$M/logs/gpu-identity-$SLURM_JOB_ID.json"
# Preserve the exact inherited Slurm mask throughout discovery. CUDA's own
# ordered UUIDs are the only permitted replacement, after all strict guards.
timeout --signal=TERM --kill-after=5s 90s python3 -I "$M/cuda_gpu_identity.py" \
 --root "$M" --job-id "$SLURM_JOB_ID" --out "$FYP_GPU_IDENTITY_REPORT"
identity=$(python3 -I - <<'PY'
import hashlib,json,os
from pathlib import Path
p=Path(os.environ['FYP_GPU_IDENTITY_REPORT']); raw=p.read_bytes(); v=json.loads(raw)
assert v['passed'] is True and v['cuda_device_count']==3
assert v['job_id']==os.environ['SLURM_JOB_ID'] and v['root']==os.environ['FYP_MANUAL_ROOT']
assert v['original_cuda_visible_devices']==os.environ['CUDA_VISIBLE_DEVICES']
print(','.join(v['ordered_uuids']))
print(hashlib.sha256(raw).hexdigest())
print(int(v['nvml_queries'][0]['validated']['driver_version'].split('.')[0]))
PY
)
mapfile -t identity_fields <<< "$identity"
[ "${#identity_fields[@]}" -eq 3 ] || exit 2
export CUDA_VISIBLE_DEVICES="${identity_fields[0]}" FYP_GPU_IDENTITY_SHA256="${identity_fields[1]}"
IFS=',' read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
test "${#gpus[@]}" -eq 3
driver_major="${identity_fields[2]}"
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
 local -a gpu_flags=(--nv)
 # Both CPU probes run without NVIDIA binding and with an empty CUDA mask.
 if [ "$1" = pathprobe ] || [ "$1" = audioequivalence ]; then
  [ -z "$gpu" ] || return 2
  gpu_flags=()
 fi
 APPTAINERENV_CUDA_VISIBLE_DEVICES="$gpu" apptainer --config "$L/runtime/apptainer.conf" exec "${gpu_flags[@]}" --cleanenv \
  --home "$M/home:/home/ckwong627" \
  --bind "$M:$M,$R:$R:ro,$R/source:$R/source:ro,$R/models:$R/models:ro,$R/deployment:$R/deployment:ro,$R/vendor:$R/vendor:ro,$OUT/uploads:$R/source/LiveAct/uploads:rw,$OUT/hls_output:$R/source/LiveAct/hls_output:rw,$E:$E:ro,$O:$O:ro,$L:$L:ro,$B:$B:ro,/usr/local/cuda-12.8:/usr/local/cuda-12.8:ro,/data/apps/cuda/13.0:/data/apps/cuda/13.0:ro" \
  --env "FYP_MANUAL_ROOT=$M,LIVEACT_ROOT=$R,LAB_ROOT=$R,RENDERER=liveact,FYP_ROOT=$B,FYP_CONDA_ROOT=$E,FYP_CUDA_COMPAT=$compat,SLURM_JOB_ID=$SLURM_JOB_ID,SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-${SLURM_NODELIST:-}},FYP_REQUIRE_WARMUP=1,FYP_FIRST_BUFFER_S=$FYP_FIRST_BUFFER_S,FYP_CONTROL_ENABLED=0,FYP_IDLE_PORT=$FYP_IDLE_PORT,FYP_BROWSER_ORIGIN=$FYP_BROWSER_ORIGIN,FYP_RUN_LABEL=$FYP_RUN_LABEL,FYP_EXPERIMENT_ARM=$FYP_EXPERIMENT_ARM,FYP_EXPERIMENT_BLOCK=$FYP_EXPERIMENT_BLOCK,FYP_AUDIO_ADMISSION=$FYP_AUDIO_ADMISSION,FYP_GATEWAY_MODULE=$FYP_GATEWAY_MODULE,FYP_BACKEND=$FYP_BACKEND,FYP_JOB_LIMIT_SECONDS=$FYP_JOB_LIMIT_SECONDS,FYP_JOB_STARTED_EPOCH=$FYP_JOB_STARTED_EPOCH,FYP_GPU_IDENTITY_REPORT=$FYP_GPU_IDENTITY_REPORT,FYP_GPU_IDENTITY_SHA256=$FYP_GPU_IDENTITY_SHA256,FYP_BROWSER_WINDOW_S=0,FYP_REFERENCE_VALIDATION_PLAN=${FYP_REFERENCE_VALIDATION_PLAN:-},FYP_REFERENCE_VALIDATION_SHA256=${FYP_REFERENCE_VALIDATION_SHA256:-},FYP_REFERENCE_CATALOG=$FYP_REFERENCE_CATALOG,WARMUP_AUDIO=$WARMUP_AUDIO,FYP_CONTINUITY_SPLICE=$FYP_CONTINUITY_SPLICE,FYP_CONTINUITY_MAX_AHEAD_FRAMES=$FYP_CONTINUITY_MAX_AHEAD_FRAMES,FYP_CONTINUITY_SESSION_LIMIT_SECONDS=$FYP_CONTINUITY_SESSION_LIMIT_SECONDS,FYP_BINARY_MEDIA_V1=$FYP_BINARY_MEDIA_V1,FYP_AUDIO_STAGE_TIMING=$FYP_AUDIO_STAGE_TIMING,FYP_AUDIO_PLAN_SNAPSHOT=$FYP_AUDIO_PLAN_SNAPSHOT,FYP_MANUAL_PAYLOAD_SHA256=$FYP_MANUAL_PAYLOAD_SHA256" \
  "$C" bash "$M/manual_container.sh" "$@"
}
export -f container
export R M E O L B C compat
owned_start timeout --signal=TERM --kill-after=5s 45s bash -c 'container "" pathprobe' > "$OUT/path-probe.json" 2> "$M/logs/path-probe-$SLURM_JOB_ID.log"
wait "$OWNED_LAST_PID"
owned_start timeout --signal=TERM --kill-after=5s 120s bash -c 'container "" audioequivalence' > "$M/logs/audio-snapshot-equivalence-$SLURM_JOB_ID.log" 2>&1
wait "$OWNED_LAST_PID"
python3 -I - <<'PY'
import os,sys,time
from pathlib import Path
root=Path(os.environ['FYP_MANUAL_ROOT']); sys.path.insert(0,str(root))
from remote_control import verified_audio_equivalence
assert os.environ['FYP_AUDIO_PLAN_SNAPSHOT']=='1'
verified_audio_equivalence(root,os.environ['SLURM_JOB_ID'],int(os.environ['FYP_JOB_STARTED_EPOCH']),time.time(),os.environ['FYP_MANUAL_PAYLOAD_SHA256'])
PY
start(){
 local scope="$1" gpu="$2" log="$3"; shift 3
 owned_start bash -c 'container "$@"' bash "$gpu" "$@" > "$M/logs/$log-$SLURM_JOB_ID.log" 2>&1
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
  [ "$(( $(date +%s) - FYP_JOB_STARTED_EPOCH ))" -lt "$((FYP_JOB_LIMIT_SECONDS-60))" ] || { echo "Allocation deadline near; stopping"; return 1; }
  if [ -n "$renderer_log" ] && grep -qE '\[Warmup\].*failed:|torch.distributed.elastic.multiprocessing.errors.ChildFailedError' "$renderer_log"; then
   echo 'Renderer initialization failed' >&2; return 1
  fi
  if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then return 0; fi
  sleep 2
 done
 echo "Readiness deadline exceeded: $url" >&2; return 1
}
# Both actual FP8 import/forward workers must pass BEFORE speech/LLM startup.
# Each gate is an isolated owned session with a short hard timeout. A failure
# terminates this allocation without loading any full model or blind retry.
owned_start timeout --signal=TERM --kill-after=5s 180s bash -c 'container "$@"' bash \
 "${gpus[1]},${gpus[2]}" fp8preflight cudnn_norm "--report-dir=$OUT/fp8-preflight" > "$M/logs/fp8-preflight-$SLURM_JOB_ID.log" 2>&1
wait "$OWNED_LAST_PID"
owned_start timeout --signal=TERM --kill-after=5s 240s bash -c 'container "$@"' bash \
 "${gpus[1]},${gpus[2]}" gpucheck cudnn_norm "--report-dir=$OUT/gpu-preflight" > "$M/logs/gpu-preflight-$SLURM_JOB_ID.log" 2>&1
wait "$OWNED_LAST_PID"
# Only one G backend and one genuine inference warmup; no experiment controller.
start common "${gpus[0]}" qwen qwen
start common "${gpus[0]}" asr asr
start common "${gpus[0]}" tts tts
for port in 19410 19501 19767; do ready "http://127.0.0.1:$port/health" 420; done
start arm "${gpus[1]},${gpus[2]}" renderer renderer cudnn_norm "--report-dir=$OUT/backend"
start arm '' gateway gateway
start arm '' idle idle
ready http://127.0.0.1:19220/health 45
ready http://127.0.0.1:19221/openapi.json 45
ready http://127.0.0.1:19600/fyp/health 420 "$M/logs/renderer-$SLURM_JOB_ID.log"
owned_start timeout --signal=TERM --kill-after=5s 240s bash -c 'container "" warmup' > "$M/logs/startup-warmup-$SLURM_JOB_ID.log" 2>&1
wait "$OWNED_LAST_PID"
check_alive
session_deadline=$(python3 -I - <<'PY'
import hashlib,json,os,sys,time,urllib.request
from pathlib import Path
out=Path(os.environ['OUT']); ready=int(time.time()); start=int(os.environ['FYP_JOB_STARTED_EPOCH'])
limit=int(os.environ['FYP_JOB_LIMIT_SECONDS']); deadline=min(start+limit-60,ready+1800)
assert deadline>=ready+180, 'Not enough allocation time remains for a three-minute validation'
assert limit==2700, 'Experience allocation differs from 45 minutes'
sys.path.insert(0,os.environ['FYP_MANUAL_ROOT'])
from remote_control import verified_audio_equivalence
verified_audio_equivalence(Path(os.environ['FYP_MANUAL_ROOT']),os.environ['SLURM_JOB_ID'],start,ready,os.environ['FYP_MANUAL_PAYLOAD_SHA256'])
warmup_path=out/'r4-warmup.json'
assert warmup_path.is_file() and not warmup_path.is_symlink() and warmup_path.stat().st_size<=65536
warmup=json.loads(warmup_path.read_text())
assert warmup.get('passed') is True and warmup.get('job_id')==os.environ['SLURM_JOB_ID']
assert warmup.get('root')==os.environ['FYP_MANUAL_ROOT']
dialogue=warmup.get('dialogue_warmup',{})
assert isinstance(dialogue,dict) and warmup.get('real_streaming_tts') is True
assert dialogue.get('passed') is True and dialogue.get('path')=='DialoguePlanner production ASR/Qwen/tts-stream'
assert dialogue.get('real_asr') is True and dialogue.get('real_vision_llm') is True and dialogue.get('real_streaming_tts') is True
assert type(dialogue.get('complete_clauses')) is int and 1<=dialogue['complete_clauses']<=64
assert type(dialogue.get('samples')) is int and 0<dialogue['samples']<=60*48000
assert type(warmup.get('finished_epoch')) in (int,float) and start<=warmup['finished_epoch']<=ready+2
manifest=Path(os.environ['FYP_REFERENCE_CATALOG'])
catalog=json.loads(manifest.read_bytes()); catalog_sha=hashlib.sha256(manifest.read_bytes()).hexdigest()
references={entry['id']:entry['sha256'] for entry in catalog['references']}
assert set(references)=={'original','official_neutral','official_neutral_office','charlie','gloria'}
for entry in catalog['references']:
    assert hashlib.sha256((manifest.parent/entry['path']).read_bytes()).hexdigest()==entry['sha256']
# No readiness publication unless both real imports AND both FP8 forwards passed.
for rank in (0,1):
    for name in (f'compat-fp8-preflight-rank{rank}.json',f'compat-renderer-rank{rank}.json',f'fp8-preflight/fp8-forward-rank{rank}.json'):
        value=json.loads((out/name).read_text())
        assert value['job_id']==os.environ['SLURM_JOB_ID'] and value['rank']==rank and value['passed'] is True
    evidence=json.loads((out/f'compat-renderer-rank{rank}.json').read_text())['reference_policy_validation']
    assert evidence['pose_policy']=='anchored_reference'
    assert evidence['reference_input_sha256']=='83f745e79892daf682857aaaf182a9f20748c0f4ffbf03fb527c0ffcf73b76d4'
    assert evidence['validation_plan_job_id']==os.environ['SLURM_JOB_ID']
    assert evidence['validation_plan_sha256']==os.environ['FYP_REFERENCE_VALIDATION_SHA256']
    assert evidence['catalog_sha256']==catalog_sha and evidence['references']==references
with urllib.request.urlopen('http://127.0.0.1:19600/fyp/health',timeout=5) as response:
    health=json.load(response)
assert health.get('ready') is True and health.get('busy') is False
assert health.get('pose_policy')=='anchored_reference' and health.get('pose_continuation') is False
assert health.get('reference_input_sha256')==health.get('effective_reference_sha256')=='83f745e79892daf682857aaaf182a9f20748c0f4ffbf03fb527c0ffcf73b76d4'
assert health.get('catalog_sha256')==catalog_sha
v=dict(job_id=os.environ['SLURM_JOB_ID'],root=os.environ['FYP_MANUAL_ROOT'],payload_sha256=os.environ['FYP_MANUAL_PAYLOAD_SHA256'],ready=True,state='READY',mode='continuity-r6b',backend='cudnn_norm',
       pose_policy='anchored_reference',reference_input_sha256='83f745e79892daf682857aaaf182a9f20748c0f4ffbf03fb527c0ffcf73b76d4',
       validation_plan_sha256=os.environ['FYP_REFERENCE_VALIDATION_SHA256'],
       catalog_sha256=catalog_sha,references=references,
       audio_admission='validated_stream',planner_audio_admission='complete_clause',first_buffer_s=.55,
       continuity_splice=True,max_render_ahead_frames=64,continuity_session_limit_seconds=180,
       audio_plan_snapshot=True,audio_equivalence_passed=True,audio_equivalence_file='audio-snapshot-equivalence.json',
       warmup_file='r4-warmup.json',warmup_passed=True,ready_epoch=ready,allocation_started_epoch=start,
       allocation_limit_seconds=limit,hard_deadline_epoch=start+limit,session_deadline_epoch=deadline,experience_deadline_epoch=deadline,
       interactive_seconds=1800)
p=out/'ready.json'; temporary=out/'ready.json.tmp'
with temporary.open('x') as stream:
    json.dump(v,stream,indent=2); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
os.link(temporary,p); temporary.unlink()
print(deadline)
PY
)
# Reserve 60 seconds for owned-process teardown. Slurm's hard walltime remains
# the final cleanup bound, including uninterruptible kernel workers.
stop_reason=experience_deadline
while [ "$(date +%s)" -lt "$session_deadline" ]; do
 check_alive
 if [ -e "$OUT/manual-stop-request.json" ] || [ -L "$OUT/manual-stop-request.json" ]; then
  [ -f "$OUT/manual-stop-request.json" ] && [ ! -L "$OUT/manual-stop-request.json" ] && [ -O "$OUT/manual-stop-request.json" ] || exit 2
  # Only the authenticated gateway creates this exact current-job sentinel.
  # Existence is sufficient, so observing its initial partial JSON is harmless.
  stop_reason=user_requested
  break
 fi
 sleep 2
done
printf '{"job_id":"%s","state":"STOPPING","reason":"%s","stopped_epoch":%s}\n' "$SLURM_JOB_ID" "$stop_reason" "$(date +%s)" > "$OUT/stopped.json"
echo 'Manual experience ended; releasing owned services.'
