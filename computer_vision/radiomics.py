"""Radiomics features per nodule: size and shape, brightness, texture, margin.

Texture uses 32 grey levels between the 1st and 99th percentile of the nodule, so
it does not depend on the scanner's gain. Sizes are in pixels (TN3K has no scale).
These describe the image; TN3K has no benign/malignant label, so no risk is predicted.

Usage: python -m computer_vision.radiomics --root data/raw/tn3k
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

from data_engineering.preprocessing import read_image, read_mask
from data_engineering.split_dataset import load_split

from .contours import Nodule, find_nodules
from .measurement import measure_nodule

LEVELS = 32
SHAPE = ("area", "width", "height", "long_axis", "short_axis", "aspect_ratio", "circularity", "solidity")
TEXTURE = ("contrast", "homogeneity", "energy", "correlation")


def _texture(patch: np.ndarray, inside: np.ndarray) -> dict:
    lo, hi = np.percentile(patch[inside], (1, 99))
    scaled = np.clip((patch.astype(np.float32) - lo) / max(hi - lo, 1.0), 0, 1)
    # level 0 marks pixels outside the nodule; its row and column are dropped below
    levels = np.where(inside, 1 + (scaled * (LEVELS - 1)).astype(np.uint8), 0).astype(np.uint8)
    glcm = graycomatrix(levels, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], LEVELS + 1, symmetric=True)
    glcm = glcm[1:, 1:].sum(axis=3, keepdims=True).astype(np.float64)
    total = glcm.sum()
    if total == 0:
        return {f"glcm_{t}": 0.0 for t in TEXTURE}
    return {f"glcm_{t}": float(graycoprops(glcm / total, t)[0, 0]) for t in TEXTURE}


def nodule_features(image: np.ndarray, nodule: Nodule) -> dict:
    """Features of one nodule in a uint8 grayscale image."""
    x, y, w, h = nodule.bbox
    pad = max(5, round(0.1 * nodule.area**0.5))
    y0, x0 = max(y - pad, 0), max(x - pad, 0)
    patch = image[y0 : y + h + pad, x0 : x + w + pad]
    mask = np.zeros(patch.shape, np.uint8)
    cv2.drawContours(mask, [nodule.contour], -1, 1, cv2.FILLED, offset=(-x0, -y0))
    inside = mask > 0
    ring = (cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1,) * 2)) > 0) & ~inside

    v = patch[inside].astype(np.float64)
    std = v.std()
    z = (v - v.mean()) / std if std > 0 else np.zeros_like(v)
    p = np.bincount(patch[inside], minlength=256) / v.size
    around = float(patch[ring].mean()) if ring.any() else float(v.mean())

    shape = measure_nodule(nodule).to_dict()
    return {
        **{k: shape[k] for k in SHAPE},
        "mean": float(v.mean()),
        "std": float(std),
        "skewness": float((z**3).mean()),
        "kurtosis": float((z**4).mean()),
        "entropy": float(-(p[p > 0] * np.log2(p[p > 0])).sum()),
        # below 1 = darker than the tissue around it (hypoechoic)
        "echo_ratio": float((v.mean() + 1) / (around + 1)),
        **_texture(patch, inside),
    }


def image_features(root: Path, record: dict, split: str) -> list[dict]:
    image, mask = read_image(root / record["image"]), read_mask(root / record["mask"])
    return [
        {"id": record["id"], "split": split, "nodule": i, **nodule_features(image, n)}
        for i, n in enumerate(find_nodules(mask), start=1)
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/raw/tn3k")
    p.add_argument("--split-file", default="data/splits/tn3k_split.json")
    p.add_argument("--out", default="experiments/radiomics/features.csv")
    args = p.parse_args()

    split = load_split(args.split_file)
    # the test split stays out until the final evaluation
    jobs = [(rec, s) for s in ("train", "val") for rec in split[s]]
    with ThreadPoolExecutor() as pool:
        rows = [r for rs in pool.map(lambda j: image_features(Path(args.root), *j), jobs) for r in rs]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(f"{len(rows)} nodules x {len(rows[0]) - 3} features saved to {out}")


if __name__ == "__main__":
    main()
