"""Tests for mask clean-up and radiomics (V2 Task 04)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from computer_vision.contours import find_nodules  # noqa: E402
from computer_vision.postprocess import clean_mask  # noqa: E402
from computer_vision.radiomics import nodule_features  # noqa: E402


def disc(center=(128, 128), r=40, shape=(256, 256)) -> np.ndarray:
    return cv2.circle(np.zeros(shape, np.uint8), center, r, 1, -1)


def test_clean_mask_fills_holes_and_removes_crumbs():
    good = disc()
    bad = good.copy()
    cv2.circle(bad, (128, 128), 10, 0, -1)  # hole
    cv2.circle(bad, (220, 40), 4, 1, -1)  # crumb
    out = clean_mask(bad)
    assert len(find_nodules(out, 0)) == 1
    assert (out != good).mean() < 0.002


def test_clean_mask_keeps_a_second_nodule_and_a_tiny_only_nodule():
    two = disc((80, 80), 35) | disc((190, 190), 20)
    assert len(find_nodules(clean_mask(two))) == 2
    tiny = disc(r=1)
    assert clean_mask(tiny).any()
    assert not clean_mask(np.zeros((64, 64), np.uint8)).any()


def features(image, mask):
    return nodule_features(image, find_nodules(mask)[0])


def test_brightness_features_on_a_known_nodule():
    img = np.full((256, 256), 99, np.uint8)
    img[disc() > 0] = 49
    f = features(img, disc())
    assert f["mean"] == 49 and f["std"] == 0 and f["entropy"] == 0
    assert f["echo_ratio"] == pytest.approx(0.5)


def test_texture_separates_smooth_from_noisy_and_ignores_gain():
    rng = np.random.default_rng(0)
    noise = rng.integers(20, 100, (256, 256), dtype=np.uint8)
    smooth = cv2.GaussianBlur(noise, (0, 0), 4)
    fn, fs = features(noise, disc()), features(smooth, disc())
    assert fs["glcm_homogeneity"] > fn["glcm_homogeneity"]
    assert fs["glcm_correlation"] > 0.8 > fn["glcm_correlation"]
    louder = features(noise * 2, disc())
    assert louder["glcm_contrast"] == pytest.approx(fn["glcm_contrast"], rel=0.05)


def test_pixels_outside_the_nodule_do_not_change_texture():
    img = np.random.default_rng(1).integers(20, 100, (256, 256), dtype=np.uint8)
    other = img.copy()
    other[disc() == 0] = 255
    a, b = features(img, disc()), features(other, disc())
    assert all(a[k] == b[k] for k in a if k.startswith("glcm") or k in ("mean", "entropy"))


def test_nodule_at_the_image_border_and_tiny_nodule_work():
    img = np.random.default_rng(2).integers(0, 255, (120, 120), dtype=np.uint8)
    for m in (disc((0, 0), 30, (120, 120)), disc((60, 60), 3, (120, 120)), np.ones((120, 120), np.uint8)):
        assert all(np.isfinite(v) for v in features(img, m).values())
