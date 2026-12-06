#!/bin/bash
#SBATCH --job-name=fyp-r13-midterm-rec
#SBATCH --account=ckwong627
#SBATCH --partition=acd_ue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:3
#SBATCH --mem=256G
#SBATCH --time=01:40:00
#SBATCH --no-requeue
#SBATCH --exclude=ACD1-12,ACD1-13,ACD1-59,ACD1-56,ACD1-18
#SBATCH --signal=B:TERM@60
set -euo pipefail
umask 077
test -n "${SLURM_JOB_ID:-}" || exit 2
module load apptainer/1.4.5
R=/data/user/ckwong627/workdir/fyp-r13-midterm-recording-20261126-r1
[ "$(readlink -f "$R")" = "$R" ] && [ ! -L "$R" ] || exit 2
cd "$R"
exec python3 -I -B "$R/payload/full_controller.py"
