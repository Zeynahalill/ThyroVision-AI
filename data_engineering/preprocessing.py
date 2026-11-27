"""Reading TN3K images/masks and matching them into pairs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MASK_THRESHOLD = 127  # TN3K masks are JPG, so threshold away compression noise


@dataclass(frozen=True)
class Sample:
    """One image/mask pair, paths relative to the dataset root."""

    id: str
    image: str
    mask: str


def _sort_key(path: Path):
    # numeric order so official fold indices point to the right file
    return (0, int(path.stem), "") if path.stem.isdigit() else (1, 0, path.stem)


def list_images(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    files = [p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(files, key=_sort_key)


def find_pairs(root: str | Path, subset: str) -> tuple[list[Sample], dict[str, list[str]]]:
    """Match <subset>-image with <subset>-mask by file stem."""
    root = Path(root)
    images = list_images(root / f"{subset}-image")
    masks = {p.stem: p for p in list_images(root / f"{subset}-mask")}

    samples, missing_mask = [], []
    for img in images:
        mask = masks.pop(img.stem, None)
        if mask is None:
            missing_mask.append(img.name)
            continue
        samples.append(
            Sample(
                id=f"{subset}/{img.stem}",
                image=img.relative_to(root).as_posix(),
                mask=mask.relative_to(root).as_posix(),
            )
        )
    report = {
        "images_without_mask": missing_mask,
        "masks_without_image": sorted(p.name for p in masks.values()),
    }
    return samples, report


def read_image(path: str | Path) -> np.ndarray:
    """Read an image as uint8 grayscale (H, W)."""
    # imdecode instead of imread: supports non-ASCII Windows paths
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise IOError(f"Could not read image: {path}")
    return image


def read_mask(path: str | Path) -> np.ndarray:
    """Read a mask as uint8 with values {0, 1}."""
    return (read_image(path) > MASK_THRESHOLD).astype(np.uint8)
