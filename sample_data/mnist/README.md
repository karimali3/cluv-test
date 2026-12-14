# MNIST handwritten digits

The original IDX/gzip files used by the digit classifier
(`src/cluv_test/mnist_classifier.py`). All four files are required:

| File | Contents |
|---|---|
| `train-images-idx3-ubyte.gz` | 60,000 training images (28x28, grayscale) |
| `train-labels-idx1-ubyte.gz` | 60,000 training labels (0-9) |
| `t10k-images-idx3-ubyte.gz` | 10,000 test images |
| `t10k-labels-idx1-ubyte.gz` | 10,000 test labels |

## Provenance

Downloaded from the torchvision canonical mirror
`https://ossci-datasets.s3.amazonaws.com/mnist/<file>` (Yann LeCun's MNIST).
Compute nodes have no internet access, so the data is checked in / staged
here and the training job reads it locally with no download step.

Re-fetch (on a login node, which has internet) with:

```bash
bash scripts/download_mnist.sh
```

## SHA-256 checksums

```
440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609  train-images-idx3-ubyte.gz
3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c  train-labels-idx1-ubyte.gz
8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6  t10k-images-idx3-ubyte.gz
f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6  t10k-labels-idx1-ubyte.gz
```

Verify with `cd sample_data/mnist && sha256sum -c` (paste the lines, or use
`sha256sum *.gz` and compare).
