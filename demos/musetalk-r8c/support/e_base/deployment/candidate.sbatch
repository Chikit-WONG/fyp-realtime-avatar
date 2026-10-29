#!/bin/bash
#SBATCH --job-name=fyp-integrated
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:3
#SBATCH --mem=320G
#SBATCH --time=01:00:00
set -euo pipefail
case "${FYP_BACKEND:-cudnn_norm}" in
 baseline) export FYP_RUN_ARMS=baseline;;
 cudnn_norm) export FYP_RUN_ARMS=candidate;;
 *) echo 'FYP_BACKEND must be baseline or cudnn_norm'; exit 2;;
esac
exec bash "${CANDIDATE_ROOT:?}/deployment/integrated_ab.sbatch"
