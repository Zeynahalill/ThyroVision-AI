"""Reproducible train/val/test split for TN3K (method: docs/dataset.md).

Usage: python -m data_engineering.split_dataset --root data/raw/tn3k
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .preprocessing import Sample, find_pairs, read_image, read_mask

SPLIT_VERSION = 1


def dhash(image: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """64-bit difference hash as a bool vector."""
    small = cv2.resize(image, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def group_near_duplicates(hashes: np.ndarray, threshold: int) -> list[int]:
    """Group images whose hash distance is <= threshold (union-find)."""
    n = len(hashes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    h = hashes.astype(np.uint8)
    for i in range(n - 1):
        dist = np.count_nonzero(h[i + 1 :] != h[i], axis=1)
        for j in np.nonzero(dist <= threshold)[0]:
            ri, rj = find(i), find(i + 1 + int(j))
            if ri != rj:
                parent[rj] = ri

    roots: dict[int, int] = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(n)]


def cross_duplicates(a: np.ndarray, b: np.ndarray, threshold: int) -> int:
    """Count hashes in a that have a near-duplicate in b."""
    if len(a) == 0 or len(b) == 0:
        return 0
    a8, b8 = a.astype(np.uint8), b.astype(np.uint8)
    return int(sum(np.any(np.count_nonzero(b8 != row, axis=1) <= threshold) for row in a8))


def _size_bins(area_ratios: list[float], n_bins: int = 3) -> list[int]:
    edges = np.quantile(area_ratios, np.linspace(0, 1, n_bins + 1)[1:-1])
    return [int(np.searchsorted(edges, r, side="right")) for r in area_ratios]


def grouped_split(
    groups: list[int], area_ratios: list[float], val_ratio: float, seed: int
) -> tuple[list[int], list[int]]:
    """Assign whole groups to train/val, stratified by nodule size."""
    members: dict[int, list[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        members[g].append(idx)

    group_ids = sorted(members)
    group_area = [float(np.mean([area_ratios[i] for i in members[g]])) for g in group_ids]
    group_bin = dict(zip(group_ids, _size_bins(group_area)))

    rng = random.Random(seed)
    train_idx, val_idx = [], []
    for b in sorted(set(group_bin.values())):
        in_bin = [g for g in group_ids if group_bin[g] == b]
        rng.shuffle(in_bin)
        target = val_ratio * sum(len(members[g]) for g in in_bin)
        taken = 0
        for g in in_bin:
            if taken < target:
                val_idx.extend(members[g])
                taken += len(members[g])
            else:
                train_idx.extend(members[g])
    return sorted(train_idx), sorted(val_idx)


def official_split(root: Path, fold: int) -> tuple[list[int], list[int]]:
    path = root / f"tn3k-trainval-fold{fold}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found. Use --method grouped instead.")
    data = json.loads(path.read_text())
    return sorted(int(i) for i in data["train"]), sorted(int(i) for i in data["val"])


def build_split(
    root: str | Path,
    method: str = "grouped",
    val_ratio: float = 0.15,
    seed: int = 42,
    fold: int = 0,
    dhash_threshold: int = 6,
    log=print,
) -> dict:
    """Scan and validate the dataset, then return the split as a dict."""
    root = Path(root)
    trainval, tv_report = find_pairs(root, "trainval")
    test, test_report = find_pairs(root, "test")
    for name, rep in (("trainval", tv_report), ("test", test_report)):
        for key, files in rep.items():
            if files:
                log(f"[warn] {name}: {len(files)} {key.replace('_', ' ')} (e.g. {files[:3]})")

    log(f"Scanning {len(trainval)} trainval + {len(test)} test pairs ...")
    tv_info = [_inspect(root, s) for s in trainval]
    test_info = [_inspect(root, s) for s in test]
    problems = [p for info in tv_info + test_info for p in info["problems"]]
    for p in problems[:20]:
        log(f"[warn] {p}")
    if len(problems) > 20:
        log(f"[warn] ... and {len(problems) - 20} more problems")

    tv_hashes = np.stack([i["hash"] for i in tv_info]) if tv_info else np.zeros((0, 64), bool)
    test_hashes = np.stack([i["hash"] for i in test_info]) if test_info else np.zeros((0, 64), bool)
    groups = group_near_duplicates(tv_hashes, dhash_threshold)
    areas = [i["area_ratio"] for i in tv_info]

    if method == "grouped":
        train_idx, val_idx = grouped_split(groups, areas, val_ratio, seed)
    elif method == "official":
        train_idx, val_idx = official_split(root, fold)
        if max(train_idx + val_idx, default=-1) >= len(trainval):
            raise ValueError("Official fold indices exceed the number of trainval images.")
    else:
        raise ValueError(f"Unknown split method: {method!r}")

    # stats from train only, to avoid leaking val/test information
    mean, std = _intensity_stats(root, [trainval[i] for i in train_idx])
    leaked_groups = len({groups[i] for i in train_idx} & {groups[i] for i in val_idx})
    test_dups = cross_duplicates(test_hashes, tv_hashes, dhash_threshold)

    def record(sample: Sample, group: int | None = None) -> dict:
        rec = {"id": sample.id, "image": sample.image, "mask": sample.mask}
        if group is not None:
            rec["group"] = group
        return rec

    return {
        "version": SPLIT_VERSION,
        "dataset": "TN3K",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": method,
        "seed": seed,
        "val_ratio": val_ratio,
        "fold": fold if method == "official" else None,
        "dhash_threshold": dhash_threshold,
        "stats": {"mean": mean, "std": std},
        "counts": {
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test),
            "duplicate_groups_trainval": len(set(groups)),
            "groups_shared_by_train_and_val": leaked_groups,
            "test_images_with_near_duplicate_in_trainval": test_dups,
            "empty_masks": sum(1 for i in tv_info + test_info if i["area_ratio"] == 0),
        },
        "train": [record(trainval[i], groups[i]) for i in train_idx],
        "val": [record(trainval[i], groups[i]) for i in val_idx],
        "test": [record(s) for s in test],
    }


def _inspect(root: Path, sample: Sample) -> dict:
    problems = []
    image = read_image(root / sample.image)
    mask = read_mask(root / sample.mask)
    if image.shape != mask.shape:
        problems.append(f"{sample.id}: image {image.shape} != mask {mask.shape}")
    area = float(mask.mean())
    if area == 0:
        problems.append(f"{sample.id}: empty mask")
    return {"hash": dhash(image), "area_ratio": area, "problems": problems}


def _intensity_stats(root: Path, samples: list[Sample]) -> tuple[float, float]:
    """Pixel mean/std in [0, 1]."""
    total, total_sq, count = 0.0, 0.0, 0
    for s in samples:
        img = read_image(root / s.image).astype(np.float64) / 255.0
        total += img.sum()
        total_sq += np.square(img).sum()
        count += img.size
    if count == 0:
        return 0.5, 0.25
    mean = total / count
    std = float(np.sqrt(max(total_sq / count - mean**2, 1e-12)))
    return round(float(mean), 6), round(std, 6)


def save_split(split: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=1, ensure_ascii=False))
    return path


def load_split(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Split file {path} not found. Run: python scripts/prepare_data.py --root <tn3k folder>"
        )
    split = json.loads(path.read_text())
    if split.get("version") != SPLIT_VERSION:
        raise ValueError(f"Unsupported split file version: {split.get('version')}")
    return split


def main() -> None:
    p = argparse.ArgumentParser(description="Validate TN3K and write the shared split file.")
    p.add_argument("--root", default="data/raw/tn3k")
    p.add_argument("--out", default="data/splits/tn3k_split.json")
    p.add_argument("--method", choices=["grouped", "official"], default="grouped")
    p.add_argument("--fold", type=int, default=0, help="official fold index")
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dhash-threshold", type=int, default=6)
    args = p.parse_args()

    split = build_split(args.root, args.method, args.val_ratio, args.seed, args.fold, args.dhash_threshold)
    path = save_split(split, args.out)

    c = split["counts"]
    fold = f" (fold {split['fold']})" if split["fold"] is not None else ""
    print("\n=== TN3K split ===")
    print(f"method       : {split['method']}{fold}")
    print(f"train/val/test: {c['train']} / {c['val']} / {c['test']}")
    print(f"mean / std   : {split['stats']['mean']:.4f} / {split['stats']['std']:.4f} (train only)")
    print(f"dup. groups  : {c['duplicate_groups_trainval']} groups in trainval")
    print(f"train<->val  : {c['groups_shared_by_train_and_val']} near-duplicate groups shared")
    print(f"test leakage : {c['test_images_with_near_duplicate_in_trainval']} test images look like a trainval image")
    print(f"empty masks  : {c['empty_masks']}")
    print(f"saved to     : {path}")


if __name__ == "__main__":
    main()
