#!/bin/bash
set -euo pipefail
R=/data/user/ckwong627/workdir/fyp-renderer-lab-20260926
L=/data/user/ckwong627/workdir/fyp-liveact-20260923
B=/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922
variant=${1:?renderer required}
case "$variant" in
 musetalk)
  for file in musetalkV15/musetalk.json musetalkV15/unet.pth sd-vae/config.json sd-vae/diffusion_pytorch_model.safetensors whisper/config.json whisper/model.safetensors whisper/preprocessor_config.json; do
   test -s "$R/models/MuseTalk/$file"; test -s "$R/models/MuseTalk/$file.verified"
  done;;
 flashtalk) test -f "$R/logs/models.complete";;
 liveact) test -s "$R/models/LiveAct/config.json";;
 *) echo 'Unknown renderer';exit 2;;
esac
module load apptainer/1.4.5
apptainer --config "$L/runtime/apptainer.conf" exec --cleanenv --bind "$R:$R,$L:$L,$B:$B" \
 "$B/containers/python312-bookworm-dev.sif" "$R/envs/liveact/bin/python" "$R/deployment/check_cpu.py" "$variant"
