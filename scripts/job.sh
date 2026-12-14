#!/bin/bash
#SBATCH --job-name=dirty-cluv-smoke
#SBATCH --time=00:01:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G

echo "host=$(hostname) cluster=${CLUV_CLUSTER:-local} data_dir=${CLUV_DATA_DIR:-unset}"
ls -la "${CLUV_DATA_DIR:-./sample_data}" || true
