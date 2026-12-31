"""Tests for the V2 image filters. Run with: pytest -q tests/test_filters.py"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_engineering.filters import FILTER_NAMES, apply_filter, clahe, lee  # noqa: E402


def speckled_step() -> tuple[np.ndarray, np.ndarray]:
    """Dark and bright half with multiplicative noise, as in ultrasound."""
    clean = np.full((200, 200), 60, np.float32)
    clean[:, 100:] = 160
    noise = np.random.default_rng(0).gamma(25, 1 / 25, clean.shape)
    return clean, np.clip(clean * noise, 0, 255).astype(np.uint8)


def test_lee_removes_speckle_but_keeps_the_edge():
    clean, noisy = speckled_step()
    out = lee(noisy).astype(np.float32)
    flat = np.s_[20:180, 20:80]
    assert out[flat].std() < 0.5 * noisy[flat].std()
    assert np.abs(out - clean).mean() < 0.6 * np.abs(noisy - clean).mean()
    step = out[:, 104:108].mean() - out[:, 92:96].mean()
    assert step > 0.85 * 100
    assert step > cv2.blur(noisy, (15, 15))[:, 104:108].mean() - cv2.blur(noisy, (15, 15))[:, 92:96].mean()


def test_clahe_raises_contrast_of_a_faint_disc():
    img = cv2.circle(np.full((256, 256), 60, np.uint8), (128, 128), 40, 66, -1)
    img = cv2.add(img, np.random.default_rng(0).integers(0, 4, img.shape, dtype=np.uint8))
    gap = lambda a: float(a[128, 110:146].mean()) - float(a[40, 110:146].mean())
    assert gap(clahe(img)) > gap(img)


@pytest.mark.parametrize("name", FILTER_NAMES)
def test_filters_keep_shape_type_and_survive_black_images(name):
    for img in (speckled_step()[1][:, :150], np.zeros((40, 60), np.uint8)):
        before = img.copy()
        out = apply_filter(img, name)
        assert out.shape == img.shape and out.dtype == np.uint8
        assert np.array_equal(img, before)  # the caller's image is not modified


def test_unknown_filter_is_rejected():
    with pytest.raises(ValueError, match="image_filter"):
        apply_filter(np.zeros((4, 4), np.uint8), "sharpen")


def test_segmenter_uses_the_filter_stored_in_the_checkpoint(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from computer_vision import segmentation
    from models.baseline.unet import UNet

    cfg = {"in_channels": 1, "out_channels": 1, "features": (4, 8, 16, 32)}
    ckpt = tmp_path / "m.pth"
    torch.save({"model_state_dict": UNet(**cfg).state_dict(), "model_config": cfg,
                "training_config": {"image_size": 64, "image_filter": "lee"}}, ckpt)
    seen = []
    monkeypatch.setattr(segmentation, "apply_filter", lambda im, name: seen.append(name) or im)
    split = Path(__file__).resolve().parents[1] / "data/splits/tn3k_split.json"
    segmentation.load_segmenter(ckpt, "cpu", split).predict(speckled_step()[1])
    assert seen == ["lee"]
