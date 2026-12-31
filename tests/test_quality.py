"""Tests for data_engineering.quality. Run with: pytest -q tests/test_quality.py"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_engineering.quality import CALIPER_SCORE, caliper_score, contrast, inspect, run  # noqa: E402
from data_engineering.split_dataset import SPLIT_VERSION, save_split  # noqa: E402


def speckle(shape=(300, 400)) -> np.ndarray:
    img = np.random.default_rng(0).normal(70, 25, shape).clip(0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (5, 5), 0)


def write(root: Path, name: str, image, mask, subset="trainval") -> dict:
    for kind, arr in (("image", image), ("mask", mask)):
        (root / f"{subset}-{kind}").mkdir(parents=True, exist_ok=True)
        if arr is not None:
            cv2.imencode(".png", arr)[1].tofile(str(root / f"{subset}-{kind}" / f"{name}.png"))
    return {"id": f"{subset}/{name}", "image": f"{subset}-image/{name}.png", "mask": f"{subset}-mask/{name}.png"}


def disc(center=(200, 150), r=40, shape=(300, 400)) -> np.ndarray:
    return cv2.circle(np.zeros(shape, np.uint8), center, r, 255, -1)


def test_caliper_marks_are_found_and_plain_speckle_is_not():
    img = speckle()
    assert caliper_score(img) < CALIPER_SCORE
    cv2.drawMarker(img, (120, 90), 255, cv2.MARKER_CROSS, 9, 1)
    assert caliper_score(img) > CALIPER_SCORE


def test_contrast_is_high_for_dark_nodule_and_near_zero_for_invisible_one():
    img, mask = speckle(), disc() // 255
    assert contrast(img, mask) < 0.2
    img[mask > 0] = img[mask > 0] // 4
    assert contrast(img, mask) > 1.5


def test_integrity_problems_are_reported_not_raised(tmp_path):
    img = speckle()
    cases = {
        "size mismatch": write(tmp_path, "a", img, disc()[:200]),
        "empty mask": write(tmp_path, "b", img, np.zeros_like(img)),
        "unreadable": write(tmp_path, "c", img, None),
    }
    corrupt = write(tmp_path, "d", img, disc())
    (tmp_path / corrupt["image"]).write_bytes(b"not an image")
    for expected, rec in [*cases.items(), ("unreadable", corrupt)]:
        assert inspect(tmp_path, rec, "train")["problems"].startswith(expected)


def test_hard_example_flags(tmp_path):
    small = inspect(tmp_path, write(tmp_path, "s", speckle(), disc(r=12)), "train")
    assert "small" in small["flags"] and "cut_off" not in small["flags"]
    two = cv2.circle(disc(), (0, 40), 30, 255, -1)
    flags = inspect(tmp_path, write(tmp_path, "m", speckle(), two), "val")["flags"].split(";")
    assert {"multi_nodule", "cut_off"} <= set(flags)


def test_test_split_only_gets_integrity_checks(tmp_path):
    rec = write(tmp_path, "0", speckle(), disc(r=12))
    held_out = write(tmp_path, "0", speckle(), disc(r=12), subset="test")
    write(tmp_path, "orphan", speckle(), None)
    split = save_split({"version": SPLIT_VERSION, "train": [rec], "val": [], "test": [held_out]}, tmp_path / "s.json")
    rows, summary = run(tmp_path, split)
    test_row = next(r for r in rows if r["split"] == "test")
    assert test_row["flags"] == "" and "area_ratio" not in test_row and "contrast" not in test_row
    assert summary["flags"]["train"]["small"] == 1 and summary["problems"] == []
    assert summary["unpaired_files"]["trainval"]["images_without_mask"] == ["orphan.png"]
