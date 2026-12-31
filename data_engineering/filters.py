"""Image filters tried in V2 Task 04. Input and output: uint8 grayscale (H, W)."""

from __future__ import annotations

import cv2
import numpy as np


def clahe(image: np.ndarray) -> np.ndarray:
    """Local contrast enhancement; the clip limit keeps it from amplifying noise."""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)


def lee(image: np.ndarray, size: int = 7) -> np.ndarray:
    """Lee speckle filter: smooths even tissue, leaves edges alone.

    Speckle grows with brightness, so its strength is estimated from this image as
    the median of local variance / local mean^2.
    """
    x = image.astype(np.float32)
    mean = cv2.blur(x, (size, size))
    var = np.maximum(cv2.blur(x * x, (size, size)) - mean * mean, 0)
    tissue = mean > 10  # black background has no speckle and would bias the estimate
    if not tissue.any():
        return image.copy()
    noise = np.median(var[tissue] / mean[tissue] ** 2) * mean * mean
    keep = np.clip((var - noise) / np.maximum(var, 1e-6), 0, 1)
    return np.clip(np.rint(mean + keep * (x - mean)), 0, 255).astype(np.uint8)


FILTERS = {"clahe": clahe, "lee": lee}
FILTER_NAMES = ("none", *FILTERS)


def apply_filter(image: np.ndarray, name: str = "none") -> np.ndarray:
    if name == "none":
        return image
    if name not in FILTERS:
        raise ValueError(f"image_filter must be one of {FILTER_NAMES}, got {name!r}")
    return FILTERS[name](image)
