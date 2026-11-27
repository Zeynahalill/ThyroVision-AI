"""Tests for data_engineering. Run with: pytest -q tests/test_data_engineering.py"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_engineering import (  # noqa: E402
    TN3KDataset,
    build_split,
    build_transforms,
    find_pairs,
    get_dataloaders,
    restore_mask,
    save_split,
)
from data_engineering.split_dataset import group_near_duplicates  # noqa: E402


@pytest.fixture(scope="session")
def dummy(tmp_path_factory):
    root = tmp_path_factory.mktemp("tn3k")
    subprocess.run(
        [sys.executable, "-m", "data_engineering.make_dummy_dataset", "--out", str(root)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    split = build_split(root, log=lambda *_: None)
    split_file = save_split(split, root / "split.json")
    return root, split, split_file


def test_pairs_match(dummy):
    root, _, _ = dummy
    samples, report = find_pairs(root, "trainval")
    assert len(samples) == 60
    assert not report["images_without_mask"] and not report["masks_without_image"]
    assert samples[0].id == "trainval/0000" and samples[-1].id == "trainval/0059"


def test_split_is_disjoint_and_complete(dummy):
    _, split, _ = dummy
    train = {r["id"] for r in split["train"]}
    val = {r["id"] for r in split["val"]}
    test = {r["id"] for r in split["test"]}
    assert not train & val and not (train | val) & test
    assert len(train) + len(val) == 60 and len(test) == 15
    assert 0.08 < len(val) / 60 < 0.3


def test_near_duplicates_stay_together(dummy):
    _, split, _ = dummy
    assert split["counts"]["groups_shared_by_train_and_val"] == 0
    assert split["counts"]["duplicate_groups_trainval"] < 60


def test_split_is_reproducible(dummy):
    root, split, _ = dummy
    again = build_split(root, log=lambda *_: None)
    assert again["train"] == split["train"] and again["val"] == split["val"]
    other = build_split(root, seed=7, log=lambda *_: None)
    assert other["val"] != split["val"]


def test_official_split(dummy):
    root, _, _ = dummy
    split = build_split(root, method="official", fold=0, log=lambda *_: None)
    assert split["counts"]["val"] == 12 and split["val"][0]["id"] == "trainval/0000"


def test_grouping():
    a = np.zeros(64, bool)
    b = a.copy()
    b[:3] = True  # 3 bits away from a
    c = ~a  # 64 bits away
    assert group_near_duplicates(np.stack([a, b, c]), threshold=6) == [0, 0, 1]


def test_dataset_item(dummy):
    root, split, split_file = dummy
    tf = build_transforms(train=True, mean=split["stats"]["mean"], std=split["stats"]["std"])
    ds = TN3KDataset(root, "train", split_file, tf)
    item = ds[0]
    assert item["image"].shape == (1, 256, 256) and item["image"].dtype == torch.float32
    assert item["mask"].shape == (1, 256, 256)
    assert set(torch.unique(item["mask"]).tolist()) <= {0.0, 1.0}
    assert item["orig_size"].tolist() == list(ds.load_raw(0)[0].shape)


def test_three_channels(dummy):
    root, _, split_file = dummy
    ds = TN3KDataset(root, "val", split_file, build_transforms(train=False), in_channels=3)
    assert ds[0]["image"].shape == (3, 256, 256)


@pytest.mark.parametrize("mode", ["resize", "letterbox"])
def test_augmentation_keeps_image_and_mask_aligned(mode):
    # image is a copy of the mask, so bright pixels must stay on the mask
    rng = np.random.default_rng(0)
    mask = np.zeros((300, 420), np.uint8)
    mask[100:180, 150:260] = 1
    image = mask * 255
    tf = build_transforms(train=True, mean=0.0, std=1.0, resize_mode=mode, augment=True)
    for _ in range(20):
        np.random.seed(int(rng.integers(1e6)))
        out = tf(image=image, mask=mask)
        bright = out["image"] > 0.5
        agree = (bright == (out["mask"] > 0)).mean()
        assert agree > 0.98
        assert set(np.unique(out["mask"])) <= {0, 1}


@pytest.mark.parametrize("mode", ["resize", "letterbox"])
def test_restore_mask_roundtrip(mode):
    mask = np.zeros((300, 420), np.uint8)
    mask[100:180, 150:260] = 1
    out = build_transforms(train=False, resize_mode=mode)(image=mask * 255, mask=mask)["mask"]
    back = restore_mask(out, (300, 420), mode)
    assert back.shape == (300, 420)
    inter = np.logical_and(back, mask).sum()
    assert inter / np.logical_or(back, mask).sum() > 0.95  # IoU


def test_dataloaders(dummy):
    root, _, split_file = dummy
    loaders = get_dataloaders(root, split_file, batch_size=4, num_workers=0)
    batch = next(iter(loaders["train"]))
    assert batch["image"].shape == (4, 1, 256, 256)
    assert batch["mask"].shape == (4, 1, 256, 256)
    assert len(batch["id"]) == 4
    assert len(loaders["test"].dataset) == 15
