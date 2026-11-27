"""Generate a small fake dataset with the TN3K layout for testing.

Usage: python -m data_engineering.make_dummy_dataset --out data/raw/tn3k_dummy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def fake_ultrasound(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    h, w = int(rng.integers(300, 500)), int(rng.integers(400, 650))
    image = rng.normal(70, 25, (h, w)).clip(0, 255).astype(np.uint8)
    image = cv2.GaussianBlur(image, (7, 7), 0)
    mask = np.zeros((h, w), np.uint8)
    for _ in range(int(rng.integers(1, 3))):
        center = (int(rng.integers(w * 0.25, w * 0.75)), int(rng.integers(h * 0.25, h * 0.75)))
        axes = (int(rng.integers(15, w // 6)), int(rng.integers(12, h // 6)))
        cv2.ellipse(mask, center, axes, float(rng.integers(0, 180)), 0, 360, 255, -1)
    image[mask > 0] = (image[mask > 0] * 0.45).astype(np.uint8)
    return image, mask


def write_subset(root: Path, subset: str, n: int, rng: np.random.Generator, dup_every: int) -> None:
    (root / f"{subset}-image").mkdir(parents=True, exist_ok=True)
    (root / f"{subset}-mask").mkdir(parents=True, exist_ok=True)
    image = mask = None
    for i in range(n):
        if dup_every and i % dup_every == 1 and image is not None:
            # near-duplicate "second frame of the same patient"
            image = np.clip(image.astype(int) + rng.integers(-3, 4, image.shape), 0, 255).astype(np.uint8)
        else:
            image, mask = fake_ultrasound(rng)
        cv2.imwrite(str(root / f"{subset}-image" / f"{i:04d}.jpg"), image)
        cv2.imwrite(str(root / f"{subset}-mask" / f"{i:04d}.jpg"), mask)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/raw/tn3k_dummy")
    p.add_argument("--n-trainval", type=int, default=60)
    p.add_argument("--n-test", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    root, rng = Path(args.out), np.random.default_rng(args.seed)
    write_subset(root, "trainval", args.n_trainval, rng, dup_every=5)
    write_subset(root, "test", args.n_test, rng, dup_every=0)

    idx = list(range(args.n_trainval))
    n_val = args.n_trainval // 5
    (root / "tn3k-trainval-fold0.json").write_text(json.dumps({"train": idx[n_val:], "val": idx[:n_val]}))
    print(f"dummy dataset written to {root}")


if __name__ == "__main__":
    main()
