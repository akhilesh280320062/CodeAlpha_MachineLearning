"""Download and parse the EMNIST Balanced dataset (47 classes: 0-9, A-Z, a-z)."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path
import numpy as np
import requests

BASE_URL = "https://huggingface.co/datasets/Royc30ne/emnist-balanced/resolve/main"
FILES = [
    "emnist-balanced-mapping.txt",
    "emnist-balanced-train-images-idx3-ubyte.gz",
    "emnist-balanced-train-labels-idx1-ubyte.gz",
    "emnist-balanced-test-images-idx3-ubyte.gz",
    "emnist-balanced-test-labels-idx1-ubyte.gz",
]

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw" / "emnist_balanced"
CACHE_PATH = BASE_DIR / "data" / "emnist_balanced_cache.npz"


def download_file(url: str, dest: Path) -> None:
    """Stream-download a dataset file with progress output."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        next_report = 20
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 128):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 1024 * 1024:
                        pct = int(downloaded * 100 / total)
                        if pct >= next_report:
                            print(
                                f"  {dest.name}: {pct}% ({downloaded / (1024 * 1024):.1f} MB)",
                                flush=True,
                            )
                            next_report += 20


def read_idx_images_gz(path: Path) -> np.ndarray:
    """Parse gzipped IDX3 uint8 image tensor and fix EMNIST transpose orientation."""
    with gzip.open(path, "rb") as f:
        magic, n_imgs, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected IDX3 magic number {magic} in {path}")
        buf = f.read(n_imgs * rows * cols)
    imgs = np.frombuffer(buf, dtype=np.uint8).reshape(n_imgs, rows, cols)
    # EMNIST raw files are transposed (col-major); transpose (H, W) -> upright orientation
    return np.transpose(imgs, (0, 2, 1)).copy()


def read_idx_labels_gz(path: Path) -> np.ndarray:
    """Parse gzipped IDX1 label array."""
    with gzip.open(path, "rb") as f:
        magic, n_labels = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected IDX1 magic number {magic} in {path}")
        buf = f.read(n_labels)
    return np.frombuffer(buf, dtype=np.uint8).copy()


def load_mapping(path: Path) -> list[str]:
    """Parse emnist-balanced-mapping.txt into index -> character list."""
    mapping: dict[int, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                idx, ascii_code = int(parts[0]), int(parts[1])
                mapping[idx] = chr(ascii_code)
    return [mapping[i] for i in range(len(mapping))]


def download_and_prepare_emnist(force_download: bool = False) -> dict[str, np.ndarray]:
    """Download EMNIST Balanced files if missing and save an upright compressed cache."""
    if CACHE_PATH.exists() and not force_download:
        data = np.load(CACHE_PATH, allow_pickle=False)
        return {k: data[k] for k in data.files}

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname in FILES:
        dest = RAW_DIR / fname
        if not dest.exists() or force_download:
            print(f"Downloading {fname}...", flush=True)
            download_file(f"{BASE_URL}/{fname}", dest)

    X_train = read_idx_images_gz(RAW_DIR / "emnist-balanced-train-images-idx3-ubyte.gz")
    y_train = read_idx_labels_gz(RAW_DIR / "emnist-balanced-train-labels-idx1-ubyte.gz")
    X_test = read_idx_images_gz(RAW_DIR / "emnist-balanced-test-images-idx3-ubyte.gz")
    y_test = read_idx_labels_gz(RAW_DIR / "emnist-balanced-test-labels-idx1-ubyte.gz")
    class_names = np.array(load_mapping(RAW_DIR / "emnist-balanced-mapping.txt"))

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_PATH,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        class_names=class_names,
    )
    print(
        f"Cached EMNIST Balanced -> {CACHE_PATH} | "
        f"Train: {X_train.shape}, Test: {X_test.shape}, Classes: {len(class_names)}",
        flush=True,
    )
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "class_names": class_names,
    }


if __name__ == "__main__":
    ds = download_and_prepare_emnist()
    print("Classes:", "".join(ds["class_names"].tolist()))
