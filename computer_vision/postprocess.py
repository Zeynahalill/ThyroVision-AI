"""Morphological clean-up of predicted masks (V2 Task 04)."""

from __future__ import annotations

import cv2
import numpy as np

from .contours import binarize


def clean_mask(mask: np.ndarray, kernel_frac: float = 0.02, min_share: float = 0.1) -> np.ndarray:
    """Fill holes, smooth ragged edges and drop crumbs. Returns uint8 {0, 1}.

    kernel_frac: smoothing kernel as a share of the longer image side.
    min_share: pieces smaller than this share of the largest piece are removed.
    Real second nodules are kept on purpose, so this is not "keep the largest only".
    """
    m = binarize(mask)
    k = max(3, round(kernel_frac * max(m.shape)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    smooth = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
    if not smooth.any():  # nodule smaller than the kernel: keep it rather than erase it
        smooth = m
    contours, _ = cv2.findContours(smooth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pieces = [cv2.drawContours(np.zeros_like(m), [c], -1, 1, cv2.FILLED) for c in contours]
    out = np.zeros_like(m)
    if pieces:
        areas = [int(p.sum()) for p in pieces]
        for piece, area in zip(pieces, areas):
            if area >= min_share * max(areas):
                out |= piece
    return out
