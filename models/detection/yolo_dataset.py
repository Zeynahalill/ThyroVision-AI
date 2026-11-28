"""Convert TN3K masks into a YOLO detection dataset (one box per nodule).

Uses the shared split (data/splits/tn3k_split.json), so YOLO trains/validates on
exactly the same images as the segmentation models. Images are copied at their
original size; Ultralytics resizes them itself.

Usage:
    python -m models.detection.yolo_dataset --root data/raw/tn3k --out data/processed/yolo_tn3k
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

from computer_vision.contours import DEFAULT_MIN_AREA, find_nodules
from data_engineering.preprocessing import read_mask
from data_engineering.split_dataset import load_split

DEFAULT_ROOT = "data/raw/tn3k"
DEFAULT_SPLIT_FILE = "data/splits/tn3k_split.json"
DEFAULT_OUT = "data/processed/yolo_tn3k"
SUBSETS = ("train", "val", "test")
CLASS_NAMES = {0: "nodule"}


def mask_to_yolo_lines(mask, min_area: float = DEFAULT_MIN_AREA) -> list[str]:
    """YOLO label lines 'cls cx cy w h' (normalised to 0..1) for one mask."""
    h, w = mask.shape[:2]
    lines = []
    for n in find_nodules(mask, min_area=min_area):
        x, y, bw, bh = n.bbox
        cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
    return lines


def _file_name(sample_id: str, suffix: str) -> str:
    # "trainval/0012" -> "trainval_0012.jpg": unique across trainval and test
    return sample_id.replace("/", "_") + suffix


def build_yolo_dataset(
    root: str | Path = DEFAULT_ROOT,
    split_file: str | Path = DEFAULT_SPLIT_FILE,
    out: str | Path = DEFAULT_OUT,
    min_area: float = DEFAULT_MIN_AREA,
    log=print,
) -> dict:
    """Write images/, labels/ and data.yaml under `out`. Returns per-subset counts."""
    root, out = Path(root), Path(out)
    split = load_split(split_file)
    stats = {}
    for subset in SUBSETS:
        img_dir, lbl_dir = out / "images" / subset, out / "labels" / subset
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        n_images = n_boxes = n_multi = n_empty = 0
        for rec in split[subset]:
            src = root / rec["image"]
            lines = mask_to_yolo_lines(read_mask(root / rec["mask"]), min_area=min_area)
            shutil.copy2(src, img_dir / _file_name(rec["id"], src.suffix.lower()))
            (lbl_dir / _file_name(rec["id"], ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            n_images += 1
            n_boxes += len(lines)
            n_multi += len(lines) > 1
            n_empty += not lines
        stats[subset] = {"images": n_images, "boxes": n_boxes, "multi_nodule": n_multi, "no_box": n_empty}
        log(f"{subset:5s}: {n_images} images, {n_boxes} boxes, {n_multi} multi-nodule, {n_empty} without box")

    data_yaml = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        # official TN3K test set: final evaluation only, never for tuning
        "test": "images/test",
        "names": CLASS_NAMES,
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    log(f"saved {out / 'data.yaml'}")
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--split-file", default=DEFAULT_SPLIT_FILE)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--min-area", type=float, default=DEFAULT_MIN_AREA)
    args = p.parse_args()
    build_yolo_dataset(args.root, args.split_file, args.out, args.min_area)


if __name__ == "__main__":
    main()
