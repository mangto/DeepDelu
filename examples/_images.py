"""Synthetic grayscale geometry and a dependency-free PGM preview."""

from pathlib import Path

import numpy as np


def shapes():
    y, x = np.mgrid[:16, :16] - 7.5
    masks = [x*x + y*y < 25, (abs(x) < 5) & (abs(y) < 5),
             abs(x) + abs(y) < 7, (abs(x) < 2) | (abs(y) < 2)]
    return 2. * np.stack(masks)[:, None] - 1.


def save_strip(path, batch):
    """Write a horizontal strip of (N, 1, H, W) samples in [-1, 1]."""
    strip = np.concatenate(batch[:, 0], axis=1)
    pixels = np.rint((strip.clip(-1, 1) + 1) * 127.5).astype(np.uint8)
    height, width = pixels.shape
    Path(path).write_bytes(f"P5\n{width} {height}\n255\n".encode() + pixels.tobytes())
