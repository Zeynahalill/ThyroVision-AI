"""Data quality control for TN3K: broken files, odd masks and hard examples.

Writes one CSV row per image plus a JSON summary. The test split only gets the
file-integrity checks, so nothing measured here can leak into model choices.

Usage: python -m data_engineering.quality --root data/raw/tn3k
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .dataset import DEFAULT_ROOT, DEFAULT_SPLIT_FILE
from .preprocessing import find_pairs, read_image, read_mask
from .split_dataset import load_split

# Hard-example limits, read off the TRAIN distribution (10th percentile for size
# and contrast, 5th for brightness and sharpness). They rank images, they do not
# mean that an image is unusable.
SMALL_AREA = 0.016  # nodule share of the image
LOW_CONTRAST = 0.18  # nodule vs. surrounding ring, in pooled standard deviations
DARK = 29.0  # mean grey level
BLURRY = 207.0  # Laplacian variance at 256x256
# shortcut: finds "+" calipers only. Checked by eye on 50 fresh images: 25/25 hits
# correct, 6/25 misses among the rest (faint or dotted marks), so counts are a lower
# bound. Train a small classifier if a complete list is ever needed.
CALIPER_SCORE = 0.76

FIELDS = [
    "id", "split", "height", "width", "problems", "area_ratio", "nodules", "hole_pixels",
    "contrast", "brightness", "sharpness", "caliper_score", "flags",
]


def _plus(length: int, thickness: int, pad: int = 2) -> np.ndarray:
    n = length + 2 * pad
    k = np.zeros((n, n), np.float32)
    a = (n - thickness) // 2
    k[a : a + thickness, pad : pad + length] = 1
    k[pad : pad + length, a : a + thickness] = 1
    return k


_PLUSES = [
    _plus(length, thickness)
    for thickness, lengths in ((1, (5, 7, 9, 11, 13)), (2, (8, 10, 12, 14)), (3, (9, 11, 13, 15)))
    for length in lengths
]


def caliper_score(image: np.ndarray) -> float:
    """Best match (0..1) of a bright "+" measurement mark anywhere in the image."""
    x = image.astype(np.float32)
    best = 0.0
    for t in _PLUSES:
        if min(x.shape) < t.shape[0]:
            continue
        s = cv2.matchTemplate(x, t, cv2.TM_CCOEFF_NORMED)
        c = t.shape[0] // 2
        bright = x[c : c + s.shape[0], c : c + s.shape[1]] > 110
        if bright.any():
            best = max(best, float(s[bright].max()))
    return best


def contrast(image: np.ndarray, mask: np.ndarray) -> float:
    """Contrast-to-noise ratio between the nodule and a thin ring around it."""
    r = max(5, round(0.03 * max(mask.shape)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    inside = image[mask > 0].astype(np.float64)
    ring = image[(cv2.dilate(mask, kernel) > 0) & (mask == 0)].astype(np.float64)
    if not inside.size or not ring.size:
        return 0.0
    return float(abs(inside.mean() - ring.mean()) / np.sqrt((inside.var() + ring.var()) / 2 + 1e-6))


def inspect(root: Path, record: dict, split: str) -> dict:
    """Check one image/mask pair. Unreadable files are reported, never raised."""
    row = {"id": record["id"], "split": split, "problems": "", "flags": ""}
    try:
        image, mask = read_image(root / record["image"]), read_mask(root / record["mask"])
    except (OSError, cv2.error) as e:
        return row | {"problems": f"unreadable: {type(e).__name__}"}
    row |= {"height": image.shape[0], "width": image.shape[1]}
    if image.shape != mask.shape:
        return row | {"problems": f"size mismatch: mask is {mask.shape[0]}x{mask.shape[1]}"}
    if not mask.any():
        return row | {"problems": "empty mask"}
    if split == "test":
        return row

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = cv2.drawContours(np.zeros_like(mask), contours, -1, 1, cv2.FILLED)
    row |= {
        "area_ratio": round(float(mask.mean()), 5),
        "nodules": len(contours),
        "hole_pixels": int(filled.sum()) - int(mask.sum()),
        "contrast": round(contrast(image, filled), 3),
        "brightness": round(float(image.mean()), 1),
        "sharpness": round(float(cv2.Laplacian(cv2.resize(image, (256, 256)), cv2.CV_64F).var()), 1),
        "caliper_score": round(caliper_score(image), 3),
    }
    edges = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    checks = {
        "small": row["area_ratio"] < SMALL_AREA,
        "low_contrast": row["contrast"] < LOW_CONTRAST,
        "dark": row["brightness"] < DARK,
        "blurry": row["sharpness"] < BLURRY,
        "cut_off": bool(edges.any()),  # nodule leaves the image: its size is underestimated
        "calipers": row["caliper_score"] > CALIPER_SCORE,
        "multi_nodule": row["nodules"] > 1,
    }
    row["flags"] = ";".join(name for name, hit in checks.items() if hit)
    return row


def run(root: str | Path = DEFAULT_ROOT, split_file: str | Path = DEFAULT_SPLIT_FILE) -> tuple[list[dict], dict]:
    """Inspect every image of the shared split. Returns (rows, summary)."""
    root, split = Path(root), load_split(split_file)
    jobs = [(rec, name) for name in ("train", "val", "test") for rec in split[name]]
    with ThreadPoolExecutor() as pool:
        rows = list(pool.map(lambda job: inspect(root, *job), jobs))

    unpaired = {s: {k: v for k, v in find_pairs(root, s)[1].items() if v} for s in ("trainval", "test")}
    summary = {
        "images": dict(Counter(r["split"] for r in rows)),
        "problems": [f"{r['id']}: {r['problems']}" for r in rows if r["problems"]],
        "unpaired_files": {k: v for k, v in unpaired.items() if v},
        "flags": {
            s: dict(Counter(f for r in rows if r["split"] == s for f in r["flags"].split(";") if f).most_common())
            for s in ("train", "val")
        },
    }
    return rows, summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--split-file", default=DEFAULT_SPLIT_FILE)
    p.add_argument("--out", default="experiments/data_quality")
    args = p.parse_args()

    rows, summary = run(args.root, args.split_file)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "quality.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
