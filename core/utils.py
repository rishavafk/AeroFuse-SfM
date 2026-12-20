# ============================================================
# core/utils.py — Shared utility functions
# ============================================================

import logging
import sys
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np


def setup_logger(name: str, log_file: Optional[Path] = None, verbose: bool = True) -> logging.Logger:
    """Create a logger that writes to console and optionally to a file."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", "%H:%M:%S")

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG if verbose else logging.WARNING)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler (optional)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="a")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def get_image_paths(directory: Path, extensions: set, limit: Optional[int] = None) -> List[Path]:
    """
    Return sorted image paths from a directory.
    Optionally subsample to `limit` images spread across the full sequence.
    """
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Image directory not found: {directory}")

    all_paths = sorted([
        p for p in directory.iterdir()
        if p.suffix in extensions
    ])

    if not all_paths:
        raise ValueError(f"No images found in {directory} with extensions {extensions}")

    if limit is not None and limit < len(all_paths):
        # Spread evenly across the full sequence (important for UAV coverage)
        indices = np.linspace(0, len(all_paths) - 1, limit, dtype=int)
        all_paths = [all_paths[i] for i in indices]

    return all_paths


def load_image_rgb(path: Path, max_dim: Optional[int] = None) -> np.ndarray:
    """
    Load image as RGB numpy array. Optionally resize so the longest
    dimension is at most max_dim.
    """
    img = cv2.imread(str(path))
    if img is None:
        raise IOError(f"Failed to load image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if max_dim is not None:
        h, w = img.shape[:2]
        scale = max_dim / max(h, w)
        if scale < 1.0:
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return img


def load_image_gray(path: Path, max_dim: Optional[int] = None) -> np.ndarray:
    """Load image as grayscale numpy array."""
    img = load_image_rgb(path, max_dim)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def ensure_dirs(*dirs):
    """Create directories if they don't exist."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


class Timer:
    """Simple context manager for timing blocks."""
    def __init__(self, label: str = ""):
        self.label = label
        self.elapsed = 0.0

    def __enter__(self):
        self._start = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self._start

    def __str__(self):
        return f"{self.label}: {self.elapsed:.2f}s"
