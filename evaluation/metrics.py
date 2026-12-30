"""Per-image segmentation metrics on binary masks."""

from __future__ import annotations

import torch

EPS = 1e-6


def confusion(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Per-image TP, FP, FN, TN counts. Inputs: (B, 1, H, W) with values 0/1."""
    pred = pred.flatten(1).float()
    target = target.flatten(1).float()
    tp = (pred * target).sum(1)
    fp = (pred * (1 - target)).sum(1)
    fn = ((1 - pred) * target).sum(1)
    tn = ((1 - pred) * (1 - target)).sum(1)
    return tp, fp, fn, tn


def segmentation_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    """Dice, IoU, precision and recall per image (same smoothing as training/validation.py)."""
    tp, fp, fn, _ = confusion(pred, target)
    return {
        "dice": (2 * tp + EPS) / (2 * tp + fp + fn + EPS),
        "iou": (tp + EPS) / (tp + fp + fn + EPS),
        "precision": (tp + EPS) / (tp + fp + EPS),
        "recall": (tp + EPS) / (tp + fn + EPS),
        "fp_pixels": fp,
        "fn_pixels": fn,
    }


def binarize(logits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    return (torch.sigmoid(logits.float()) >= threshold).float()
