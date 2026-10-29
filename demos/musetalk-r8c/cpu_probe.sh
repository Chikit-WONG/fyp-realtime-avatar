#!/bin/bash
set -euo pipefail
M=/data/user/ckwong627/workdir/fyp-musetalk-interactive-20261025-r8c
[ "${FYP_MANUAL_ROOT:-}" = "$M" ] || exit 2
export CUDA_VISIBLE_DEVICES=''
exec bash "$M/run_container.sh" cpu
