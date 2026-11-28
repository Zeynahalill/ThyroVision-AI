"""Task 01: loading, splitting and augmenting TN3K."""

import importlib

_EXPORTS = {
    "DEFAULT_ROOT": "dataset",
    "DEFAULT_SPLIT_FILE": "dataset",
    "TN3KDataset": "dataset",
    "get_dataloaders": "dataset",
    "get_datasets": "dataset",
    "build_transforms": "augmentation",
    "denormalize": "augmentation",
    "restore_mask": "augmentation",
    "find_pairs": "preprocessing",
    "read_image": "preprocessing",
    "read_mask": "preprocessing",
    "build_split": "split_dataset",
    "load_split": "split_dataset",
    "save_split": "split_dataset",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    # lazy imports, so `python -m data_engineering.<module>` runs cleanly
    if name in _EXPORTS:
        return getattr(importlib.import_module(f".{_EXPORTS[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
