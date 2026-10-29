#!/bin/bash
# Explicit standalone CPU-only command. Never invokes Slurm or --nv.
set -euo pipefail
M=/data/user/ckwong627/workdir/fyp-musetalk-interactive-20261025-r8c
R=/data/user/ckwong627/workdir/fyp-liveact-e-20261022-r3
E=/data/user/ckwong627/workdir/fyp-senior-study-20261015/liveact-candidate/envs
B=/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922
O=/data/user/ckwong627/workdir/fyp-renderer-lab-20260926
L=/data/user/ckwong627/workdir/fyp-liveact-20260923
[ ! -L "$M" ] && [ "$(readlink -f "$M")" = "$M" ] || exit 2
sha=$(python3 -I - "$M" <<'PY'
import json,re,sys
from pathlib import Path
p=Path(sys.argv[1]);v=json.loads((p/'deployment-manifest.json').read_bytes())
assert v['root']==str(p) and re.fullmatch('[0-9a-f]{64}',v['payload_sha256'])
print(v['payload_sha256'])
PY
)
module load apptainer/1.4.5
mkdir -p "$M/home" "$M/cache/apptainer"
export APPTAINER_CACHEDIR="$M/cache/apptainer"
exec apptainer --config "$L/runtime/apptainer.conf" exec --cleanenv \
 --home "$M/home:/home/ckwong627" \
 --bind "$M:$M,$R:$R:ro,$E:$E:ro,$B:$B:ro,$O:$O:ro,$L:$L:ro,/usr/local/cuda-12.8:/usr/local/cuda-12.8:ro,/data/apps/cuda/13.0:/data/apps/cuda/13.0:ro" \
 --env "CUDA_VISIBLE_DEVICES=,NVIDIA_VISIBLE_DEVICES=none,FYP_MANUAL_ROOT=$M,FYP_MANUAL_PAYLOAD_SHA256=$sha,PYTHONDONTWRITEBYTECODE=1" \
 "$B/containers/python312-bookworm-dev.sif" bash "$M/cpu_probe.sh"
