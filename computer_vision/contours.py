"""Find individual nodules (contours + boxes) in a binary mask.

A TN3K mask can hold more than one nodule, so every function here returns a list.
Shared by the YOLO label export (models/detection) and the measurement step.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Blobs smaller than this (in pixels of the mask being processed) are treated as
# noise: JPG artefacts in reference masks or speckle in predicted masks.
DEFAULT_MIN_AREA = 20


@dataclass(frozen=True)
class Nodule:
    """One connected nodule region."""

    contour: np.ndarray  # (N, 1, 2) int32, OpenCV format, x/y in pixels
    bbox: tuple[int, int, int, int]  # x, y, w, h (axis-aligned, pixels)
    area: float  # pixel count of the filled region


def binarize(mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Accept {0,1}, {0,255} or probability masks; return uint8 {0,1} (H, W)."""
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[0] if mask.shape[0] == 1 else mask[..., 0]
    if mask.dtype == np.uint8 and mask.max(initial=0) > 1:
        return (mask > 127).astype(np.uint8)
    return (mask > threshold).astype(np.uint8)


def find_nodules(mask: np.ndarray, min_area: float = DEFAULT_MIN_AREA) -> list[Nodule]:
    """Return one Nodule per outer contour, largest first.

    Holes inside a nodule are not separate nodules (RETR_EXTERNAL), and the
    area counts filled pixels so a ring-shaped prediction is not under-measured.
    """
    binary = binarize(mask)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    nodules = []
    for c in contours:
        filled = np.zeros_like(binary)
        cv2.drawContours(filled, [c], -1, 1, thickness=cv2.FILLED)
        area = float(filled.sum())
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        nodules.append(Nodule(contour=c, bbox=(x, y, w, h), area=area))
    nodules.sort(key=lambda n: n.area, reverse=True)
    return nodules
