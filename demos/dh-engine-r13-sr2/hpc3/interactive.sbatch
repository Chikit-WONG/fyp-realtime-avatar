#!/bin/bash
#SBATCH --job-name=fyp-dh-sr-ab-r14
#SBATCH --account=ckwong627
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:3
#SBATCH --mem=256G
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --exclude=ACD1-12,ACD1-13,ACD1-59
#SBATCH --signal=B:TERM@60
set -euo pipefail
umask 077
module load apptainer/1.4.5
R=/data/user/ckwong627/workdir/fyp-dh-engine-sr2-ab-20261026-r1
[ "$(readlink -f "$R")" = "$R" ] && [ ! -L "$R" ] || exit 2
cd "$R"
exec python3 -I -B "$R/payload/orchestrator.py"
