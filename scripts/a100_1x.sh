#!/bin/bash
#SBATCH --job-name=test-1xa100
#SBATCH --gpus-per-node=a100:1
#SBATCH --time=00:10:00

set -euo pipefail
echo "host=$(hostname) cluster=${CLUV_CLUSTER:-local} job_id=${SLURM_JOB_ID:-none} data_dir=${CLUV_DATA_DIR:-unset}"
nvidia-smi -L || true
ls -la "${CLUV_DATA_DIR:-./sample_data}" || true
