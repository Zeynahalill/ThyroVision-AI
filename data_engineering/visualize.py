"""Save a grid of images with mask contours to check pairing and augmentation.

Usage: python -m data_engineering.visualize --subset train --augmented
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from .augmentation import build_transforms, denormalize
from .dataset import DEFAULT_ROOT, DEFAULT_SPLIT_FILE, TN3KDataset

TILE = 256


def overlay(image: np.ndarray, mask: np.ndarray, label: str) -> np.ndarray:
    img = cv2.resize(image, (TILE, TILE), interpolation=cv2.INTER_LINEAR)
    msk = cv2.resize(mask.astype(np.uint8), (TILE, TILE), interpolation=cv2.INTER_NEAREST)
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    tint = rgb.copy()
    tint[msk > 0] = (0, 200, 0)
    rgb = cv2.addWeighted(tint, 0.3, rgb, 0.7, 0)
    contours, _ = cv2.findContours(msk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, contours, -1, (0, 255, 255), 2)
    cv2.putText(rgb, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return rgb


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--split-file", default=DEFAULT_SPLIT_FILE)
    p.add_argument("--subset", choices=["train", "val", "test"], default="train")
    p.add_argument("--n", type=int, default=12, help="number of samples")
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--augmented", action="store_true", help="show each sample raw + 2 augmented versions")
    p.add_argument("--resize-mode", choices=["resize", "letterbox"], default="resize")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/samples.png")
    args = p.parse_args()

    ds = TN3KDataset(args.root, args.subset, args.split_file)
    mean, std = ds.stats["mean"], ds.stats["std"]
    tf = build_transforms(train=True, mean=mean, std=std, resize_mode=args.resize_mode)

    random.seed(args.seed)
    indices = random.sample(range(len(ds)), min(args.n, len(ds)))
    tiles = []
    for i in indices:
        image, mask = ds.load_raw(i)
        rid = ds.records[i]["id"]
        tiles.append(overlay(image, mask, rid))
        if args.augmented:
            for k in range(2):
                out = tf(image=image, mask=mask)
                tiles.append(overlay(denormalize(out["image"], mean, std), out["mask"], f"aug {k + 1}"))

    cols = 3 if args.augmented else args.cols
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r : r + cols]) for r in range(0, len(tiles), cols)]
    grid = np.vstack(rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), grid)
    print(f"saved {len(indices)} samples to {out}")


if __name__ == "__main__":
    main()
