"""PyTorch Dataset and DataLoaders shared by all modules."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .augmentation import build_transforms, to_tensors
from .filters import apply_filter
from .preprocessing import read_image, read_mask
from .split_dataset import load_split

DEFAULT_ROOT = "data/raw/tn3k"
DEFAULT_SPLIT_FILE = "data/splits/tn3k_split.json"
SUBSETS = ("train", "val", "test")


class TN3KDataset(Dataset):
    """Returns dict: image (C,H,W), mask (1,H,W) in {0,1}, id, orig_size [H,W]."""

    def __init__(
        self,
        root: str | Path,
        subset: str,
        split_file: str | Path = DEFAULT_SPLIT_FILE,
        transform=None,
        in_channels: int = 1,
        image_filter: str = "none",
    ):
        if subset not in SUBSETS:
            raise ValueError(f"subset must be one of {SUBSETS}, got {subset!r}")
        self.root = Path(root)
        self.subset = subset
        self.split = load_split(split_file)
        self.records = self.split[subset]
        self.transform = transform
        self.in_channels = in_channels
        self.image_filter = image_filter

    @property
    def stats(self) -> dict:
        return self.split["stats"]

    def __len__(self) -> int:
        return len(self.records)

    def load_raw(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Original image and mask without transforms."""
        rec = self.records[index]
        return read_image(self.root / rec["image"]), read_mask(self.root / rec["mask"])

    def __getitem__(self, index: int) -> dict:
        image, mask = self.load_raw(index)
        image = apply_filter(image, self.image_filter)
        orig_size = torch.tensor(image.shape[:2], dtype=torch.long)
        if self.transform is not None:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        else:
            image = image.astype(np.float32) / 255.0
        image_t, mask_t = to_tensors(image, mask, self.in_channels)
        return {
            "image": image_t,
            "mask": mask_t,
            "id": self.records[index]["id"],
            "orig_size": orig_size,
        }


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def get_datasets(
    root: str | Path = DEFAULT_ROOT,
    split_file: str | Path = DEFAULT_SPLIT_FILE,
    image_size: int = 256,
    in_channels: int = 1,
    resize_mode: str = "resize",
    augment: bool = True,
    image_filter: str = "none",
) -> dict[str, TN3KDataset]:
    stats = load_split(split_file)["stats"]
    datasets = {}
    for subset in SUBSETS:
        tf = build_transforms(
            train=subset == "train",
            image_size=image_size,
            mean=stats["mean"],
            std=stats["std"],
            resize_mode=resize_mode,
            augment=augment,
        )
        datasets[subset] = TN3KDataset(root, subset, split_file, tf, in_channels, image_filter)
    return datasets


def get_dataloaders(
    root: str | Path = DEFAULT_ROOT,
    split_file: str | Path = DEFAULT_SPLIT_FILE,
    batch_size: int = 8,
    image_size: int = 256,
    in_channels: int = 1,
    resize_mode: str = "resize",
    augment: bool = True,
    num_workers: int = 2,
    seed: int = 42,
    image_filter: str = "none",
) -> dict[str, DataLoader]:
    """Train/val/test loaders. On Windows call inside `if __name__ == "__main__":`."""
    datasets = get_datasets(root, split_file, image_size, in_channels, resize_mode, augment, image_filter)
    generator = torch.Generator().manual_seed(seed)
    common = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_seed_worker,
        persistent_workers=num_workers > 0,
    )
    return {
        "train": DataLoader(datasets["train"], shuffle=True, drop_last=True, generator=generator, **common),
        "val": DataLoader(datasets["val"], shuffle=False, **common),
        "test": DataLoader(datasets["test"], shuffle=False, **common),
    }
