#!/bin/bash
set -euo pipefail
R=${CANDIDATE_ROOT:?Set isolated candidate root}
M=${FYP_MANUAL_ROOT:?Provide new experience root}
[ "$M" = /data/user/ckwong627/workdir/fyp-liveact-r6b-experience-20261025-r8 ] && [ ! -L "$M" ] || exit 2
E=${FYP_CONDA_ROOT:?Provide accepted genuine Conda environment root}
O=/data/user/ckwong627/workdir/fyp-renderer-lab-20260926
L=/data/user/ckwong627/workdir/fyp-liveact-20260923
B=/data/user/ckwong627/workdir/fyp-resona-hpc3-20260922
[ "$R" = /data/user/ckwong627/workdir/fyp-liveact-e-20261022-r3 ] && [ ! -L "$R" ] || exit 2
[[ "$E" = /data/user/ckwong627/workdir/*/envs ]] && [ ! -L "$E" ] || exit 2
for file in "$R/models/LiveAct/config.json" "$R/assets/avatar.png" "$R/deployment/runtime.env" "$R/source/LiveAct/demo.py"; do test -s "$file"; done
test ! -L "$R/source/LiveAct"  # Engine must be an isolated source copy.
test -d "$E" && test ! -L "$E"
for env_name in liveact asr qwen cosyvoice; do
 env_prefix="$E/$env_name"
 test -d "$env_prefix" && test ! -L "$env_prefix"
 test -s "$env_prefix/conda-meta/history" && test -x "$env_prefix/bin/python"
 test ! -e "$env_prefix/pyvenv.cfg"
done
if [ "${FYP_REQUIRE_WARMUP:-1}" = 1 ] || [ "${FYP_VALIDATE_TRANSITIONS:-1}" = 1 ]; then test -s "${WARMUP_AUDIO:?Supply short 16 kHz PCM16 WAV}"; fi
mkdir -p "$M/home" "$M/cache/tmp"
module load apptainer/1.4.5
# All four interpreters must belong to accepted genuine Conda prefixes, mounted read only.
# This is standard-library-only validation; it does not import models or CUDA.
for env_name in liveact asr qwen cosyvoice; do
 env_prefix="$E/$env_name"
 APPTAINERENV_CUDA_VISIBLE_DEVICES='' apptainer --config "$L/runtime/apptainer.conf" exec --cleanenv --home "$M/home:/home/ckwong627" \
 --env "PYTHONDONTWRITEBYTECODE=1,FYP_EXPECTED_CONDA_PREFIX=$env_prefix,FYP_PREFLIGHT_ROOT=$R,FYP_CONDA_ROOT=$E" \
 --bind "$M:$M,$R:$R:ro,$E:$E:ro,$O:$O:ro,$L:$L:ro,$B:$B:ro" "$B/containers/python312-bookworm-dev.sif" "$env_prefix/bin/python" -c '
import json,os,sys
from pathlib import Path
expected=Path(os.environ["FYP_EXPECTED_CONDA_PREFIX"])
root=Path(os.environ["FYP_PREFLIGHT_ROOT"]).resolve()
assert not expected.is_symlink() and not expected.parent.is_symlink(), "Conda prefixes must not be symlinks"
expected=expected.resolve()
assert expected.parent == Path(os.environ["FYP_CONDA_ROOT"]).resolve(), "Conda prefix escaped candidate envs"
assert (expected/"conda-meta/history").is_file() and not (expected/"pyvenv.cfg").exists(), "A true Conda prefix is required"
assert Path(sys.prefix).resolve()==expected and Path(sys.base_prefix).resolve()==expected, "Python prefix is not this Conda environment"
assert Path(sys.executable).resolve().is_relative_to(expected), "Python executable escaped its Conda prefix"
records=[json.loads(p.read_text()) for p in (expected/"conda-meta").glob("python-*.json")]
assert any(p.get("name")=="python" and p.get("version","").startswith("%s.%s." % sys.version_info[:2]) for p in records), "Conda Python package record missing or mismatched"
assert sys.version_info[:2]==(3,12), "The migrated baseline environments require Python 3.12"
print("Conda prefix validated:",expected.name,sys.version.split()[0])'
done
if [ "${FYP_REQUIRE_WARMUP:-1}" = 1 ] || [ "${FYP_VALIDATE_TRANSITIONS:-1}" = 1 ]; then
 APPTAINERENV_CUDA_VISIBLE_DEVICES='' apptainer --config "$L/runtime/apptainer.conf" exec --cleanenv --home "$M/home:/home/ckwong627" \
 --env "PYTHONDONTWRITEBYTECODE=1,FYP_PREFLIGHT_ROOT=$R,FYP_PREFLIGHT_AUDIO=$WARMUP_AUDIO" --bind "$M:$M,$R:$R:ro,$E:$E:ro,$O:$O:ro,$L:$L:ro,$B:$B:ro" \
 "$B/containers/python312-bookworm-dev.sif" "$E/liveact/bin/python" -c \
 'import os,sys; from pathlib import Path; sys.path.insert(0,os.environ["FYP_PREFLIGHT_ROOT"]+"/deployment"); from warmup_probe import read_audio; _,m=read_audio(Path(os.environ["FYP_PREFLIGHT_AUDIO"])); print("Warmup WAV format passed:",m["duration_s"],"seconds")'
fi
APPTAINERENV_CUDA_VISIBLE_DEVICES='' apptainer --config "$L/runtime/apptainer.conf" exec --cleanenv --home "$M/home:/home/ckwong627" \
 --env "PYTHONDONTWRITEBYTECODE=1,XDG_CACHE_HOME=$M/cache/xdg,NUMBA_CACHE_DIR=$M/cache/numba,TMPDIR=$M/cache/tmp,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,HF_HOME=$M/cache/hf,TORCH_HOME=$M/cache/torch" \
 --bind "$M:$M,$R:$R:ro,$E:$E:ro,$O:$O:ro,$L:$L:ro,$B:$B:ro" \
 "$B/containers/python312-bookworm-dev.sif" "$E/liveact/bin/python" "$R/deployment/check_cpu.py" liveact
