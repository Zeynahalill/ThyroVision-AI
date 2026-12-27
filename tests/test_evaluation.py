"""Tests for task 05 (benchmark, FP16, Grad-CAM, error analysis). Run: pytest -q tests/test_evaluation.py"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_engineering import build_split, get_datasets, save_split
from evaluation.benchmark import measure_speed, run_benchmark, to_markdown
from evaluation.error_analysis import error_map, error_type, per_image_results
from evaluation.metrics import segmentation_metrics
from evaluation.model_loader import load_model
from evaluation.xai import SegGradCAM, cam_inside_mask, explain_samples
from models.advanced.attention_unet import AttentionUNet
from models.advanced.unet_plus_plus import UNetPlusPlus
from models.baseline.unet import UNet
from optimization.fp16 import InferenceRunner

SMALL = (8, 16, 32, 64)


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("tn3k")
    subprocess.run([sys.executable, "-m", "data_engineering.make_dummy_dataset", "--out", str(root)],
                   check=True, capture_output=True, cwd=ROOT)
    split_file = save_split(build_split(root, log=lambda *_: None), root / "split.json")
    return root, split_file


def save_ckpt(model, name, path, use_residual=False):
    torch.save({
        "epoch": 1, "dice": 0.5, "model_state_dict": model.state_dict(),
        "model_config": {"model": name, "use_residual": use_residual, "in_channels": 1,
                         "out_channels": 1, "features": SMALL},
    }, path)
    return path


@pytest.fixture(scope="session")
def checkpoints(tmp_path_factory):
    d = tmp_path_factory.mktemp("ckpt")
    torch.manual_seed(0)
    return [
        save_ckpt(UNet(1, 1, SMALL), "unet", d / "unet.pth"),
        save_ckpt(AttentionUNet(1, 1, SMALL), "attention_unet", d / "att.pth"),
        save_ckpt(UNetPlusPlus(1, 1, SMALL, use_residual=True), "unet_plus_plus", d / "upp.pth", True),
    ]


def test_metrics_known_values():
    pred = torch.zeros(1, 1, 4, 4)
    gt = torch.zeros(1, 1, 4, 4)
    pred[..., :2, :] = 1
    gt[..., 1:3, :] = 1
    m = segmentation_metrics(pred, gt)
    assert m["dice"].item() == pytest.approx(0.5, abs=1e-4)
    assert m["iou"].item() == pytest.approx(4 / 12, abs=1e-4)
    assert m["fp_pixels"].item() == 4 and m["fn_pixels"].item() == 4


def test_load_all_architectures(checkpoints):
    for ckpt in checkpoints:
        model, info = load_model(ckpt)
        assert model(torch.randn(1, 1, 64, 64)).shape == (1, 1, 64, 64)
        assert info["xai_layers"]


def test_fp16_runner_matches_fp32():
    model = UNet(1, 1, SMALL).eval()
    x = torch.randn(2, 1, 64, 64)
    ref = InferenceRunner(model, torch.device("cpu"), "fp32")(x)
    low = InferenceRunner(model, torch.device("cpu"), "fp16")
    assert low.precision == "bf16"  # CPU falls back to bfloat16
    out = low(x)
    assert out.dtype == torch.float32 and out.shape == ref.shape
    assert torch.corrcoef(torch.stack([ref.flatten(), out.flatten()]))[0, 1] > 0.99


def test_speed_measurement():
    r = measure_speed(InferenceRunner(UNet(1, 1, SMALL), torch.device("cpu")), image_size=64, warmup=1, runs=3)
    assert r["latency_ms"] > 0 and r["fps"] > 0 and r["latency_p95_ms"] >= r["latency_p50_ms"]


def test_run_benchmark(data, checkpoints):
    root, split_file = data
    rows, env = run_benchmark([str(checkpoints[0])], ["fp32", "fp16"], device="cpu", runs=3, warmup=1,
                              image_size=64, root=str(root), split_file=str(split_file), log=lambda *_: None)
    assert [r["dtype"] for r in rows] == ["fp32", "bf16"]
    assert 0 <= rows[0]["dice"] <= 1 and rows[1]["mask_agreement"] > 0.9
    assert rows[1]["latency_ms"] is None and rows[1]["speedup"] is None
    assert "| U-Net |" in to_markdown(rows)


def test_gradcam_maps(checkpoints):
    model, info = load_model(checkpoints[0])
    cam = SegGradCAM(model, info["xai_layers"])
    maps, logits = cam(torch.randn(1, 1, 64, 64))
    cam.remove()
    assert set(maps) == set(info["xai_layers"])
    for m in maps.values():
        assert m.shape == (64, 64) and m.min() >= 0 and m.max() <= 1 + 1e-6
    with pytest.raises(ValueError):
        SegGradCAM(model, ["not_a_layer"])


def test_cam_inside_mask():
    cam = np.zeros((4, 4))
    cam[:2] = 1
    mask = np.zeros((4, 4))
    mask[:2] = 1
    assert cam_inside_mask(cam, mask) == pytest.approx(1.0)


def test_error_map_colors():
    img = np.full((4, 4), 100, np.uint8)
    pred = np.array([[1, 1, 0, 0]] * 4)
    gt = np.array([[1, 0, 1, 0]] * 4)
    out = error_map(img, pred, gt, alpha=1.0)
    assert tuple(out[0, 0]) == (0, 200, 0)
    assert tuple(out[0, 1]) == (40, 40, 230)
    assert tuple(out[0, 2]) == (230, 120, 0)
    assert tuple(out[0, 3]) == (100, 100, 100)


def test_error_type():
    base = {"pred_area": 10, "recall": 0.9, "fp_pixels": 1, "fn_pixels": 1}
    assert error_type({**base, "pred_area": 0}) == "missed"
    assert error_type({**base, "fp_pixels": 50}) == "over_segmentation"
    assert error_type({**base, "fn_pixels": 50}) == "under_segmentation"
    assert error_type(base) == "boundary"


def test_per_image_and_xai_images(data, checkpoints, tmp_path):
    root, split_file = data
    ds = get_datasets(root, split_file, image_size=64, augment=False)["val"]
    model, info = load_model(checkpoints[2])
    rows = per_image_results(model, ds, torch.device("cpu"))
    assert len(rows) == len(ds) and {"dice", "error_type"} <= set(rows[0])
    stats = explain_samples(model, ds, [0, 1], info["xai_layers"], torch.device("cpu"), tmp_path / "x.png")
    assert (tmp_path / "x.png").exists() and len(stats) == 2


def test_old_checkpoint_without_model_name(tmp_path):
    path = tmp_path / "old.pth"
    torch.save({"model_state_dict": UNet(1, 1, SMALL).state_dict(),
                "model_config": {"in_channels": 1, "out_channels": 1, "features": SMALL}}, path)
    _, info = load_model(path)
    assert info["model"] == "unet" and info["use_residual"] is False
