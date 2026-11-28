"""Tests for Task 04 (computer_vision + YOLO dataset export).

Run with: pytest -q tests/test_computer_vision.py
Needs only numpy, opencv-python, pyyaml and pytest (no torch, no real data).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from computer_vision.contours import binarize, find_nodules  # noqa: E402
from data_engineering.split_dataset import build_split, save_split  # noqa: E402
from models.detection.yolo_dataset import build_yolo_dataset, mask_to_yolo_lines  # noqa: E402


def two_nodule_mask() -> np.ndarray:
    m = np.zeros((200, 300), np.uint8)
    cv2.rectangle(m, (20, 30), (79, 89), 1, -1)  # 60x60, area 3600
    cv2.rectangle(m, (200, 100), (229, 139), 1, -1)  # 30x40, area 1200
    return m


# ---------- contours ----------

def test_find_nodules_separates_and_sorts_by_area():
    nodules = find_nodules(two_nodule_mask())
    assert len(nodules) == 2
    assert nodules[0].bbox == (20, 30, 60, 60) and nodules[0].area == 3600
    assert nodules[1].bbox == (200, 100, 30, 40) and nodules[1].area == 1200


def test_small_specks_are_ignored():
    m = two_nodule_mask()
    m[5:8, 5:8] = 1  # 9-pixel JPG-style speck
    assert len(find_nodules(m, min_area=20)) == 2
    assert len(find_nodules(m, min_area=0)) == 3


def test_hole_does_not_split_nodule_and_area_is_filled():
    m = np.zeros((100, 100), np.uint8)
    cv2.circle(m, (50, 50), 30, 1, -1)
    filled_area = int(m.sum())
    cv2.circle(m, (50, 50), 10, 0, -1)  # hypoechoic centre predicted as background
    nodules = find_nodules(m)
    assert len(nodules) == 1
    assert nodules[0].area == filled_area


def test_empty_mask_gives_no_nodules():
    assert find_nodules(np.zeros((64, 64), np.uint8)) == []


@pytest.mark.parametrize(
    "variant",
    [
        lambda m: m * 255,  # raw {0,255} mask from disk
        lambda m: m.astype(np.float32) * 0.9,  # sigmoid probabilities
        lambda m: m[None],  # (1, H, W) model output
    ],
)
def test_binarize_accepts_common_mask_formats(variant):
    m = two_nodule_mask()
    assert np.array_equal(binarize(variant(m)), m)


# ---------- YOLO labels ----------

def test_yolo_lines_are_normalised_centre_boxes():
    lines = mask_to_yolo_lines(two_nodule_mask())
    assert len(lines) == 2
    cls, cx, cy, w, h = lines[0].split()
    assert cls == "0"
    assert float(cx) == pytest.approx(50 / 300, abs=1e-6)  # (20 + 60/2) / 300
    assert float(cy) == pytest.approx(60 / 200, abs=1e-6)  # (30 + 60/2) / 200
    assert float(w) == pytest.approx(60 / 300, abs=1e-6)
    assert float(h) == pytest.approx(60 / 200, abs=1e-6)


@pytest.fixture(scope="module")
def dummy_yolo(tmp_path_factory):
    root = tmp_path_factory.mktemp("tn3k")
    subprocess.run(
        [sys.executable, "-m", "data_engineering.make_dummy_dataset", "--out", str(root)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    split = build_split(root, log=lambda *_: None)
    split_file = save_split(split, root / "split.json")
    out = root / "yolo"
    stats = build_yolo_dataset(root, split_file, out, log=lambda *_: None)
    return root, split, out, stats


def test_export_follows_shared_split(dummy_yolo):
    _, split, out, stats = dummy_yolo
    for subset in ("train", "val", "test"):
        images = sorted(p.stem for p in (out / "images" / subset).iterdir())
        labels = sorted(p.stem for p in (out / "labels" / subset).iterdir())
        expected = sorted(r["id"].replace("/", "_") for r in split[subset])
        assert images == labels == expected
        assert stats[subset]["images"] == len(expected)
        assert stats[subset]["no_box"] == 0  # every dummy mask has a nodule


def test_exported_boxes_match_masks(dummy_yolo):
    root, split, out, _ = dummy_yolo
    rec = split["train"][0]
    mask = cv2.imread(str(root / rec["mask"]), cv2.IMREAD_GRAYSCALE)
    h, w = mask.shape
    label = out / "labels" / "train" / (rec["id"].replace("/", "_") + ".txt")
    boxes = [list(map(float, line.split()[1:])) for line in label.read_text().splitlines()]
    expected = sorted(n.bbox for n in find_nodules(mask))
    got = sorted(
        (round((cx - bw / 2) * w), round((cy - bh / 2) * h), round(bw * w), round(bh * h))
        for cx, cy, bw, bh in boxes
    )
    assert got == expected
    assert all(0 <= v <= 1 for b in boxes for v in b)


def test_data_yaml_is_valid(dummy_yolo):
    *_, out, _ = dummy_yolo
    cfg = yaml.safe_load((out / "data.yaml").read_text())
    assert cfg["names"] == {0: "nodule"}
    for key in ("train", "val", "test"):
        assert (Path(cfg["path"]) / cfg[key]).is_dir()


# ---------- YOLO training (smoke test, CPU, ~1 min) ----------

def test_train_yolo_smoke(dummy_yolo, tmp_path):
    pytest.importorskip("ultralytics")
    from models.detection.train_yolo import train

    *_, out, _ = dummy_yolo
    metrics = train(
        data=out / "data.yaml", model="yolov8n.yaml",  # from scratch: no weight download
        epochs=1, imgsz=64, batch=4, device="cpu", workers=0,
        project=tmp_path / "det", name="smoke", amp=False,
    )
    assert Path(metrics["weights"]).is_file()
    assert (tmp_path / "det" / "smoke" / "val_metrics.json").is_file()
    for key in ("precision", "recall", "mAP50", "mAP50-95"):
        assert 0.0 <= metrics[key] <= 1.0


# ---------- overlay ----------

from computer_vision.mask_overlay import overlay_mask, save_image  # noqa: E402


def _is_green(px) -> bool:
    b, g, r = map(int, px)
    return g > 150 and g - r > 100 and g - b > 100


def _is_yellow(px) -> bool:
    b, g, r = map(int, px)
    return g > 150 and r > 150 and min(g, r) - b > 100


def test_overlay_draws_prediction_and_reference():
    image = np.full((200, 300), 80, np.uint8)
    pred = two_nodule_mask()
    ref = np.zeros_like(pred)
    cv2.rectangle(ref, (150, 20), (190, 60), 1, -1)  # a nodule the model missed
    out = overlay_mask(image, pred, ref, label=False)
    assert out.shape == (200, 300, 3) and out.dtype == np.uint8
    assert tuple(out[60, 50]) != (80, 80, 80)  # inside predicted nodule: tinted
    assert tuple(out[150, 10]) == (80, 80, 80)  # background untouched
    # anti-aliased lines spread over ~2 px, so look for the colour near the edge
    assert any(_is_yellow(out[y, 170]) for y in range(18, 23))  # reference top edge
    assert any(_is_green(out[60, x]) for x in range(18, 23))  # prediction left edge


def test_overlay_rejects_mask_of_wrong_size():
    with pytest.raises(ValueError, match="restore_mask"):
        overlay_mask(np.zeros((200, 300), np.uint8), np.zeros((256, 256), np.uint8))


def test_save_image_handles_non_ascii_path(tmp_path):
    path = save_image(tmp_path / "TÜBİTAK" / "overlay.png", np.zeros((10, 10, 3), np.uint8))
    assert path.is_file() and path.stat().st_size > 0


# ---------- segmentation (random-weight U-Net, CPU) ----------

def test_segmenter_returns_mask_at_original_size(dummy_yolo, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("albumentations")
    from computer_vision.segmentation import load_segmenter
    from models.baseline.unet import UNet

    root, _, _, _ = dummy_yolo
    cfg = {"in_channels": 1, "out_channels": 1, "features": (8, 16, 32, 64)}
    ckpt = tmp_path / "unet.pth"
    torch.save(
        {"model_state_dict": UNet(**cfg).state_dict(), "model_config": cfg,
         "training_config": {"image_size": 64}},
        ckpt,
    )
    seg = load_segmenter(ckpt, device="cpu", split_file=root / "split.json")
    assert seg.name == "unet" and seg.image_size == 64

    image = np.random.default_rng(0).integers(0, 255, (123, 211), dtype=np.uint8)
    prob = seg.predict_proba(image)
    mask = seg.predict(image)
    assert prob.shape == mask.shape == (123, 211)
    assert 0.0 <= prob.min() and prob.max() <= 1.0
    assert set(np.unique(mask)) <= {0, 1}
