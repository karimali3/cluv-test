#!/bin/bash
# Fetch the original MNIST IDX files into sample_data/mnist/.
#
# Run this from a LOGIN node (which has internet access) -- compute nodes are
# offline, so the data must be staged before submitting the training job.
# The files are the standard Yann LeCun / torchvision MNIST mirrors.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${1:-$PROJECT_ROOT/sample_data/mnist}"
BASE_URL="https://ossci-datasets.s3.amazonaws.com/mnist"

FILES=(
    train-images-idx3-ubyte.gz
    train-labels-idx1-ubyte.gz
    t10k-images-idx3-ubyte.gz
    t10k-labels-idx1-ubyte.gz
)

mkdir -p "$DATA_DIR"
for f in "${FILES[@]}"; do
    if [ -s "$DATA_DIR/$f" ]; then
        echo "[ok]      $f already present"
        continue
    fi
    echo "[fetch]   $f"
    curl -fsSL --retry 3 --max-time 180 "$BASE_URL/$f" -o "$DATA_DIR/$f"
    gzip -t "$DATA_DIR/$f"
done

echo "MNIST is ready in $DATA_DIR:"
ls -lh "$DATA_DIR"
