#!/bin/bash
#SBATCH --job-name=fyp-r13-restart-latency
#SBATCH --account=ckwong627
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:3
#SBATCH --mem=256G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --exclude=ACD1-12,ACD1-13,ACD1-59,ACD1-56
#SBATCH --signal=B:TERM@60
set -euo pipefail
umask 077
module load apptainer/1.4.5
R=/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261112-r2
[ "$(readlink -f "$R")" = "$R" ] && [ ! -L "$R" ] || exit 2
cd "$R"
exec python3 -I -B "$R/payload/window_controller.py"
