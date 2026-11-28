"""Pre-processing and augmentation (image and mask transformed together)."""

from __future__ import annotations

import albumentations as A
import cv2
import numpy as np
import torch

RESIZE_MODES = ("resize", "letterbox")


def _geometry(image_size: int, resize_mode: str) -> list[A.BasicTransform]:
    if resize_mode == "resize":
        return [A.Resize(image_size, image_size, interpolation=cv2.INTER_LINEAR)]
    if resize_mode == "letterbox":
        # keeps aspect ratio, better for measurements
        return [
            A.LongestMaxSize(max_size=image_size, interpolation=cv2.INTER_LINEAR),
            A.PadIfNeeded(image_size, image_size, border_mode=cv2.BORDER_CONSTANT),
        ]
    raise ValueError(f"resize_mode must be one of {RESIZE_MODES}, got {resize_mode!r}")


def build_transforms(
    train: bool,
    image_size: int = 256,
    mean: float = 0.5,
    std: float = 0.25,
    resize_mode: str = "resize",
    augment: bool = True,
) -> A.Compose:
    """Augment only when train=True; val/test just resize and normalise."""
    ops: list[A.BasicTransform] = _geometry(image_size, resize_mode)
    if train and augment:
        # no vertical flip: ultrasound images have a fixed top side
        ops += [
            A.HorizontalFlip(p=0.5),
            A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-15, 15), p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        ]
    ops.append(A.Normalize(mean=(mean,), std=(std,), max_pixel_value=255.0))
    return A.Compose(ops)


def to_tensors(image: np.ndarray, mask: np.ndarray, in_channels: int = 1):
    """Convert to (C, H, W) image and (1, H, W) mask tensors."""
    img = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
    if img.ndim == 3:
        img = img[..., 0]
    img = img.unsqueeze(0)
    if in_channels == 3:
        img = img.repeat(3, 1, 1)  # for ImageNet-pretrained encoders
    elif in_channels != 1:
        raise ValueError("in_channels must be 1 or 3")
    msk = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32)).unsqueeze(0)
    return img, msk


def denormalize(image: torch.Tensor | np.ndarray, mean: float, std: float) -> np.ndarray:
    """Normalised image back to displayable uint8 (H, W)."""
    arr = image.detach().cpu().numpy() if isinstance(image, torch.Tensor) else np.asarray(image)
    if arr.ndim == 3:
        arr = arr[0]
    return np.clip((arr * std + mean) * 255.0, 0, 255).astype(np.uint8)


def restore_mask(
    mask: np.ndarray, orig_size: tuple[int, int], resize_mode: str = "resize"
) -> np.ndarray:
    """Resize a predicted mask back to the original (H, W)."""
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[0]
    h, w = int(orig_size[0]), int(orig_size[1])
    s = mask.shape[0]
    if resize_mode == "letterbox":
        scale = s / max(h, w)
        nh, nw = round(h * scale), round(w * scale)
        top, left = (s - nh) // 2, (s - nw) // 2
        mask = mask[top : top + nh, left : left + nw]
    elif resize_mode != "resize":
        raise ValueError(f"resize_mode must be one of {RESIZE_MODES}")
    return cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
