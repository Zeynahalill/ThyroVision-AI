"""Reduced-precision inference: FP16 on CUDA, BF16 on CPU."""

from __future__ import annotations

import copy
from contextlib import nullcontext

import torch
import torch.nn as nn

PRECISIONS = ("fp32", "fp16")


def effective_precision(precision: str, device: torch.device) -> str:
    """CPUs have no fast FP16 kernels, so 'fp16' runs as bfloat16 there."""
    if precision == "fp16" and device.type != "cuda":
        return "bf16"
    return precision


class InferenceRunner:
    """Wraps a model so every call runs in the chosen precision and returns FP32 logits."""

    def __init__(self, model: nn.Module, device: torch.device, precision: str = "fp32", half_weights: bool = True):
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        self.device = device
        self.precision = effective_precision(precision, device)
        self.model = copy.deepcopy(model).to(device).eval()
        # full .half() is faster than autocast on GPU; BatchNorm stays stable in eval mode
        self.half = self.precision == "fp16" and half_weights
        if self.half:
            self.model.half()

    def _context(self):
        if self.precision == "fp16" and not self.half:
            return torch.autocast("cuda", dtype=torch.float16)
        if self.precision == "bf16":
            return torch.autocast("cpu", dtype=torch.bfloat16)
        return nullcontext()

    @torch.inference_mode()
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        images = images.to(self.device, non_blocking=True)
        if self.half:
            images = images.half()
        with self._context():
            logits = self.model(images)
        return logits.float()
