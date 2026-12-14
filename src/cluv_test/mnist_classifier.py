"""Train a small CNN digit classifier on the MNIST dataset.

This module is intentionally self-contained: it reads the original IDX/gzip files
directly (see ``scripts/download_mnist.sh``) instead of relying on ``torchvision``
or downloading anything at runtime. That keeps the job fully offline on compute
nodes that have no internet access.

Run directly::

    python src/cluv_test/mnist_classifier.py --data-dir sample_data/mnist \
        --output-dir logs/<jobid> --device cuda

or as a module (with ``src`` on PYTHONPATH)::

    python -m cluv_test.mnist_classifier --device cuda
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Canonical mean/std of the MNIST training set, used to standardize the inputs.
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def _read_idx_gz(path: Path) -> np.ndarray:
    """Read a gzip-compressed IDX file into a NumPy array.

    Handles both the 3-dimensional image files (magic 2051) and the
    1-dimensional label files (magic 2049). All multi-byte integers in the
    header are big-endian.
    """
    with gzip.open(path, "rb") as fh:
        magic, count = struct.unpack(">II", fh.read(8))
        if magic == 2051:  # images: <count> <rows> <cols> <pixels...>
            rows, cols = struct.unpack(">II", fh.read(8))
            data = np.frombuffer(fh.read(), dtype=np.uint8)
            return data.reshape(count, 1, rows, cols)
        if magic == 2049:  # labels: <count> <labels...>
            data = np.frombuffer(fh.read(), dtype=np.uint8)
            return data.reshape(count)
        raise ValueError(f"{path}: unexpected IDX magic number {magic}")


def load_mnist(data_dir: Path) -> tuple[TensorDataset, TensorDataset]:
    """Load train/test ``TensorDataset`` objects from a directory of IDX.gz files."""
    files = {
        "train_images": "train-images-idx3-ubyte.gz",
        "train_labels": "train-labels-idx1-ubyte.gz",
        "test_images": "t10k-images-idx3-ubyte.gz",
        "test_labels": "t10k-labels-idx1-ubyte.gz",
    }
    paths = {key: data_dir / name for key, name in files.items()}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing MNIST IDX files:\n  "
            + "\n  ".join(missing)
            + "\nRun scripts/download_mnist.sh to fetch them."
        )

    def to_dataset(img_key: str, lbl_key: str) -> TensorDataset:
        images = torch.from_numpy(_read_idx_gz(paths[img_key]).copy()).float() / 255.0
        images = (images - MNIST_MEAN) / MNIST_STD
        labels = torch.from_numpy(_read_idx_gz(paths[lbl_key]).copy()).long()
        return TensorDataset(images, labels)

    return to_dataset("train_images", "train_labels"), to_dataset(
        "test_images", "test_labels"
    )


class DigitClassifier(nn.Module):
    """A compact CNN for 28x28 grayscale digit images."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14 -> 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Return (mean loss, accuracy) over a data loader."""
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += criterion(logits, labels).item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum / total, correct / total


def train(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Hard-require the GPU when requested so a misconfigured job never silently
    # falls back to (slow) CPU training.
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is False. "
            "Check that the job requested a GPU (--gres) and loaded the CUDA module."
        )
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Device: {device} | torch {torch.__version__}", flush=True)

    train_ds, test_ds = load_mnist(args.data_dir)
    print(
        f"Loaded {len(train_ds)} train / {len(test_ds)} test samples from {args.data_dir}",
        flush=True,
    )

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
    )

    model = DigitClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    best_acc = 0.0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, seen = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=pin), labels.to(
                device, non_blocking=pin
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        train_loss = running_loss / seen
        _, train_acc = evaluate(model, train_loader, device)
        test_loss, test_acc = evaluate(model, test_loader, device)
        best_acc = max(best_acc, test_acc)
        epoch_row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "test_loss": round(test_loss, 5),
            "test_acc": round(test_acc, 5),
        }
        history.append(epoch_row)
        print(
            f"epoch {epoch:2d}/{args.epochs} | train_loss {train_loss:.4f} "
            f"train_acc {train_acc * 100:.2f}% | test_loss {test_loss:.4f} "
            f"test_acc {test_acc * 100:.2f}%",
            flush=True,
        )

    elapsed = time.time() - start
    model_path = args.output_dir / "mnist_cnn.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "test_acc": best_acc,
            "epochs": args.epochs,
        },
        model_path,
    )

    metrics = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "train_samples": len(train_ds),
        "test_samples": len(test_ds),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "best_test_acc": round(best_acc, 5),
        "final_test_acc": history[-1]["test_acc"],
        "elapsed_seconds": round(elapsed, 2),
        "history": history,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(
        f"\nBest test accuracy: {best_acc * 100:.2f}% in {elapsed:.1f}s\n"
        f"Saved model -> {model_path}\nSaved metrics -> {args.output_dir / 'metrics.json'}",
        flush=True,
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("MNIST_DATA_DIR", "sample_data/mnist")),
        help="Directory containing the four MNIST IDX.gz files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("MNIST_OUTPUT_DIR", "logs")),
        help="Where to write the trained model and metrics.json.",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
