#!/bin/bash
#SBATCH --job-name=mnist-gpu-classifier
#SBATCH --account=aip-alikarim
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/mnist-gpu-classifier_%j.out
#
# Train a CNN digit classifier on MNIST using one L40S GPU on Vulcan.
#
#   sbatch scripts/train_mnist_gpu.sh
#
# The MNIST IDX files are read from sample_data/mnist (no network needed), and
# outputs (model + metrics.json) go to logs/<jobid>/ on $SCRATCH via the
# project's `logs` symlink. Override with MNIST_DATA_DIR / MNIST_OUTPUT_DIR.
#
# This script is self-contained: on its first run it builds a small venv on
# $SCRATCH and installs THIS project (whose dependencies -- torch, numpy --
# are declared in pyproject.toml) from the offline Alliance wheelhouse. No
# internet, no work on the login node, nothing installed into $HOME.
# Verified on Vulcan with `module spider` / `sinfo -h -o %G --Node`:
#   python/3.14.2, gcc/12.3, cuda/13.2, gpu:l40s:1 (NVIDIA L40S 48GB).
set -euo pipefail

# Slurm executes batch scripts from a spool copy, so BASH_SOURCE is NOT the
# project path. SLURM_SUBMIT_DIR (where sbatch was invoked) is reliable.
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# Compute nodes have no internet. Keep every cache on $SCRATCH / $SLURM_TMPDIR
# and never let anything download at runtime.
export XDG_CACHE_HOME="$SLURM_TMPDIR/cache"
export HF_HOME="$SCRATCH/hf_cache"
export TORCH_HOME="$SLURM_TMPDIR/torch_cache"
export PYTHONDONTWRITEBYTECODE=1

# Module stack verified with `module spider` on Vulcan. torch (CUDA 13.2 build)
# in the venv uses the runtime libs provided by cuda/13.2.
module --force purge
module load StdEnv/2023 gcc/12.3 cuda/13.2 python/3.14.2

VENV_DIR="${MNIST_VENV:-$SCRATCH/venvs/cluv-test-mnist}"
if [ ! -x "$VENV_DIR/bin/python" ]; then
    echo "Building GPU venv at $VENV_DIR and installing cluv-test (offline wheelhouse)"
    python -m venv "$VENV_DIR"
    "$VENV_DIR/bin/pip" install --no-index --upgrade pip
    # Install the project itself so dependencies come from pyproject.toml.
    # PIP_CONFIG_FILE (injected by the cluster) provides the wheelhouse
    # find-links for both the runtime deps (torch, numpy) and the hatchling
    # build backend; --no-index keeps everything fully offline.
    "$VENV_DIR/bin/pip" install --no-index "$PROJECT_ROOT"
fi
source "$VENV_DIR/bin/activate"

echo "host=$(hostname) job_id=${SLURM_JOB_ID:-none} cluster=${CC_CLUSTER:-unknown}"
echo "python=$(python --version 2>&1) torch=$(python -c 'import torch; print(torch.__version__)' 2>&1)"
nvidia-smi -L || true

DATA_DIR="${MNIST_DATA_DIR:-$PROJECT_ROOT/sample_data/mnist}"
OUTPUT_DIR="${MNIST_OUTPUT_DIR:-$PROJECT_ROOT/logs/$SLURM_JOB_ID}"

# `mnist-train` is the console script declared in pyproject.toml
# (cluv_test.mnist_classifier:main); the project is installed in the venv.
mnist-train \
    --data-dir "$DATA_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --device cuda \
    --epochs "${MNIST_EPOCHS:-5}" \
    --batch-size "${MNIST_BATCH_SIZE:-128}" \
    --num-workers 2

echo "Done. Results in $OUTPUT_DIR"
