#!/bin/bash
#SBATCH --job-name=fyp-musetalk-interactive-r8c
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=192G
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@60
set -euo pipefail
umask 077
M=/data/user/ckwong627/workdir/fyp-musetalk-interactive-20261025-r8c
R=/data/user/ckwong627/workdir/fyp-liveact-e-20261022-r3
E=/data/user/ckwong627/workdir/fyp-senior-study-20261015/liveact-candidate/envs
B=/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922
O=/data/user/ckwong627/workdir/fyp-renderer-lab-20260926
L=/data/user/ckwong627/workdir/fyp-liveact-20260923
C="$B/containers/python312-bookworm-dev.sif"
[ "${FYP_MANUAL_ROOT:-}" = "$M" ] && [ ! -L "$M" ] && [ "$(readlink -f "$M")" = "$M" ] || exit 2
[[ "${SLURM_JOB_ID:-}" =~ ^[1-9][0-9]*$ ]] || exit 2
[[ "${FYP_MANUAL_PAYLOAD_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] || exit 2
[[ "${FYP_R8C_RESERVATION:-}" =~ ^r-[0-9a-f]{32}$ ]] || exit 2
python3 -I "$M/runtime_guard.py" payload
python3 -I "$M/runtime_guard.py" runtime
FYP_HARD_DEADLINE_EPOCH=$(python3 -I - <<'PY'
from datetime import datetime
import json,os,re,subprocess,time
from pathlib import Path
v=dict(re.findall(r'(\w+)=([^ ]+)',subprocess.check_output(['scontrol','show','job','--oneliner',os.environ['SLURM_JOB_ID']],text=True,timeout=10)))
r='/data/user/ckwong627/workdir/fyp-musetalk-interactive-20261025-r8c'
assert v['JobId']==os.environ['SLURM_JOB_ID'] and v['JobName']=='fyp-musetalk-interactive-r8c' and v['UserId'].split('(')[0]=='ckwong627' and v['Account']=='ckwong627'
assert v['Partition']=='acd_u' and v['JobState']=='RUNNING' and v['WorkDir']==r and v['Command']==r+'/interactive.sbatch'
assert v['NumCPUs']=='16' and v['NumNodes']=='1' and v['TimeLimit']=='00:40:00' and v['Requeue']=='0' and v['Restarts']=='0'
assert 'gres/gpu=2' in v['AllocTRES'].split(',')
assert v['Comment']==os.environ['FYP_R8C_RESERVATION']+':'+os.environ['FYP_MANUAL_PAYLOAD_SHA256']
receipt=json.loads((Path(r)/'logs'/('job-'+os.environ['SLURM_JOB_ID']+'.json')).read_bytes())
assert receipt==dict(job_id=os.environ['SLURM_JOB_ID'],reservation_id=os.environ['FYP_R8C_RESERVATION'],payload_sha256=os.environ['FYP_MANUAL_PAYLOAD_SHA256'],root=r,job_name='fyp-musetalk-interactive-r8c',gpus=2,maximum_seconds=2400,cpus=16,memory_gb=192)
assert any(x in v.get('ReqTRES',v.get('TRES','')).split(',') for x in ('mem=192G','mem=196608M'))
p=json.loads((Path(r)/'cpu-preflight-before-allocation.json').read_bytes())
assert p['passed'] is True and p['gpu_used'] is False and p['payload_sha256']==os.environ['FYP_MANUAL_PAYLOAD_SHA256']
assert p['root']==r and 0<=time.time()-p['finished_epoch']<=86400
import hashlib
assert p['models']['manifest_sha256']==hashlib.sha256((Path(r)/'runtime-model-pins.json').read_bytes()).hexdigest()
started=datetime.fromisoformat(v['StartTime']).timestamp();assert 0<=time.time()-started<2340
print(int(started)+2400)
PY
)
export FYP_HARD_DEADLINE_EPOCH
OUT="$M/results/$SLURM_JOB_ID"
[ ! -e "$OUT" ] && [ ! -L "$OUT" ] || exit 2
mkdir -p "$M/results" "$M/logs" "$M/home" "$M/cache/apptainer"
mkdir "$OUT"
module load apptainer/1.4.5
export APPTAINER_CACHEDIR="$M/cache/apptainer"
container(){
 local gpu="$1" action="$2"
 local -a flags=(--nv)
 if [ "$action" = cpu ]; then [ -z "$gpu" ] || return 2; flags=(); fi
 APPTAINERENV_CUDA_VISIBLE_DEVICES="$gpu" apptainer --config "$L/runtime/apptainer.conf" exec "${flags[@]}" --cleanenv \
  --home "$M/home:/home/ckwong627" \
  --bind "$M:$M,$R:$R:ro,$E:$E:ro,$B:$B:ro,$O:$O:ro,$L:$L:ro,/usr/local/cuda-12.8:/usr/local/cuda-12.8:ro,/data/apps/cuda/13.0:/data/apps/cuda/13.0:ro" \
  --env "FYP_MANUAL_ROOT=$M,FYP_MANUAL_PAYLOAD_SHA256=$FYP_MANUAL_PAYLOAD_SHA256,SLURM_JOB_ID=$SLURM_JOB_ID,FYP_HARD_DEADLINE_EPOCH=$FYP_HARD_DEADLINE_EPOCH,FYP_CUDA_COMPAT=${compat:-},FYP_MUSE_CONFIG=$OUT/model-config.json,PYTHONDONTWRITEBYTECODE=1" \
  "$C" bash "$M/run_container.sh" "$action"
}
export -f container
export M R E B O L C OUT
# Discovery keeps the exact inherited mask. Only its verified ordered physical
# UUIDs are used as one-device child masks after the identity proof succeeds.
container "$CUDA_VISIBLE_DEVICES" identity > "$OUT/identity-summary.json"
mapfile -t identity < <(python3 -I - <<'PY'
import json,os
from pathlib import Path
v=json.loads((Path(os.environ['OUT'])/'gpu-identity.json').read_bytes())
assert v['passed'] is True and v['cuda_device_count']==2 and v['job_id']==os.environ['SLURM_JOB_ID']
assert v['payload_sha256']==os.environ['FYP_MANUAL_PAYLOAD_SHA256'] and v['original_cuda_visible_devices']==os.environ['CUDA_VISIBLE_DEVICES']
print(v['ordered_uuids'][0]);print(v['ordered_uuids'][1]);print(v['nvml'][0]['driver_version'].split('.')[0])
PY
)
[ "${#identity[@]}" -eq 3 ] || exit 2
compat=''; if [ "${identity[2]}" -lt 580 ]; then compat="$B/compat/usr/local/cuda-13.0/compat:"; fi
export compat
python3 -I "$M/runtime_guard.py" ports
python3 -I - <<'PY'
import json,os
from pathlib import Path
m=Path(os.environ['FYP_MANUAL_ROOT']);v=json.loads((Path(os.environ['OUT'])/'gpu-identity.json').read_bytes())
config=dict(source_root='/data/user/ckwong627/workdir/fyp-renderer-lab-20260926/source/MuseTalk',model_root='/data/user/ckwong627/workdir/fyp-renderer-lab-20260926/models/MuseTalk',reference=str(m/'assets/official_neutral.png'),expected_cuda_uuid=v['ordered_uuids'][1])
with (Path(os.environ['OUT'])/'model-config.json').open('x') as stream:json.dump(config,stream)
PY
source "$M/owned_processes.sh"
owned_processes_init 15
start(){
 local name="$1" gpu="$2"
 owned_start bash -c 'container "$1" "$2"' r8-owned "$gpu" "$name" > "$OUT/$name.log" 2>&1
 python3 -I "$M/monitor.py" register --service "$name" --pid "$OWNED_LAST_PID"
}
start qwen "${identity[0]}"
start asr "${identity[0]}"
start tts "${identity[0]}"
python3 -I "$M/monitor.py" wait-upstream
start gateway "${identity[1]}"
python3 -I "$M/monitor.py" watch
# EXIT trap TERM/KILLs only the four identities created above. Slurm remains
# the hard allocation boundary, including model/worker failures or SIGKILL.
