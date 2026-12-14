# cluv-test

## MNIST digit classifier (GPU)

A small CNN that classifies MNIST handwritten digits, trained on a GPU via Slurm.

### What's in the repo

- `sample_data/mnist/` — the four original MNIST IDX/gzip files (60k train / 10k
  test). See `sample_data/mnist/README.md` for provenance and checksums. Data is
  staged in the repo so compute nodes (no internet) can read it locally.
- `pyproject.toml` — declares the runtime dependencies (`torch`, `numpy`) and
  the `mnist-train` console script. `[tool.uv]` points `uv` at the Alliance CVMFS
  wheelhouse so `uv sync` / `uv run` also work offline on compute nodes.
- `src/cluv_test/mnist_classifier.py` — the classifier. Reads the IDX files
  directly with NumPy (no `torchvision`, no runtime download), builds a compact
  CNN, trains/evaluates on CUDA, and writes `mnist_cnn.pt` + `metrics.json`.
- `scripts/download_mnist.sh` — (re)fetches the MNIST files on a login node.
- `scripts/train_mnist_gpu.sh` — self-contained Slurm job: on first run it builds
  a venv on `$SCRATCH` and installs **this project** (`pip install --no-index .`)
  from the offline wheelhouse, so dependencies come from `pyproject.toml`, then
  runs `mnist-train` on one NVIDIA L40S GPU.

### Usage

```bash
# 1. Data (only if the files are missing) -- on a login node with internet:
bash scripts/download_mnist.sh

# 2. Submit the GPU training job (from the project root):
sbatch scripts/train_mnist_gpu.sh
```

Outputs (model + `metrics.json`) are written under `logs/<jobid>/`, which is a
symlink to `$SCRATCH/logs/cluv-test` (configured in `pyproject.toml`).

Environment variables (optional overrides): `MNIST_DATA_DIR`,
`MNIST_OUTPUT_DIR`, `MNIST_VENV`, `MNIST_EPOCHS`, `MNIST_BATCH_SIZE`.

Because this is a `uv`/`cluv` project, you can equivalently use
`uv sync` / `uv run mnist-train` (with `UV_OFFLINE=1`, already set under
`[tool.cluv.env]`). Both paths resolve `torch`/`numpy` from the CVMFS wheelhouse
configured in `[tool.uv].find-links` — no PyPI/internet needed.

### Cluster notes (Vulcan)

- GPU type discovered with `sinfo -h -o "%G" --Node | sort -u` → `gpu:l40s:4`;
  the job requests `--gres=gpu:l40s:1`.
- Module versions verified with `module spider`: `python/3.14.2`, `gcc/12.3`,
  `cuda/13.2`. `torch` comes from the wheelhouse (CUDA 13.2 build).
- No `--partition` is set — the Lua submit plugin auto-routes by `--time`.
- All job I/O stays on `$SCRATCH`; caches are redirected to `$SLURM_TMPDIR`.
