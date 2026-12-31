"""V2 Task 01 tests. Run: pytest -q tests/test_encoders.py

Offline by default. Set THYROVISION_PRETRAINED_TESTS=1 to also load ImageNet
weights (downloads), or THYROVISION_WEIGHTS_DIR=<folder> with the official
mobilenetv2 / mobilenetv3 .pth files to test loading without network access.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("timm")

from computer_vision.segmentation import load_segmenter
from evaluation.compare_encoders import compare, find_mismatches
from evaluation.model_loader import display_name, load_model
from evaluation.xai import SegGradCAM
from models.encoders import ENCODERS, EncoderUNet, PyramidEncoder, resolve_variant
from models.encoders.backbones import read_weight_file, state_fingerprint
from optimization.fp16 import InferenceRunner
from training.losses import BCEDiceLoss
from training.train import (apply_freeze_strategy, build_model, build_model_config, build_optimizer, main,
                            parse_args, validate_args)
from training.visualize_results import build_model_from_config

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = ROOT / "data/splits/tn3k_split.json"
NAMES = list(ENCODERS)
ALL_VARIANTS = [(name, v) for name, (_, variants) in ENCODERS.items() for v in variants]
# MobileNet-sized models keep the combinatorial tests quick
LIGHT = ["mobilenetv2", "mobilenetv3", "mobilenetv4"]


def make(name="mobilenetv2", **kwargs):
    torch.manual_seed(0)
    return EncoderUNet(name, pretrained=False, **kwargs)


def save(path, model):
    torch.save({"epoch": 1, "dice": 0.5, "model_state_dict": model.state_dict(),
                "model_config": model.model_config(), "training_config": {"image_size": 64}}, path)
    return path


@pytest.fixture(autouse=True)
def remove_checkpoints(request):
    """VGG19 checkpoints are large and pytest keeps temp folders, so delete them after each test."""
    folder = request.getfixturevalue("tmp_path") if "tmp_path" in request.fixturenames else None
    yield
    if folder:
        for path in folder.rglob("*.pth"):
            path.unlink()


# ---------- encoder outputs ----------

@pytest.mark.parametrize("name,variant", ALL_VARIANTS)
def test_feature_pyramid_shapes(name, variant):
    encoder = PyramidEncoder(name, variant).eval()
    with torch.inference_mode():
        features = encoder(torch.randn(1, 1, 128, 160))
    assert [tuple(f.shape[1:]) for f in features] == [
        (c, 128 // s, 160 // s) for c, s in zip(encoder.channels, (2, 4, 8, 16, 32))]


@pytest.mark.parametrize("name", NAMES)
def test_first_convolution_accepts_one_channel(name):
    conv = next(m for m in PyramidEncoder(name).modules() if isinstance(m, torch.nn.Conv2d))
    assert conv.in_channels == 1


def test_unknown_names_are_rejected():
    with pytest.raises(ValueError):
        resolve_variant("resnet50")
    with pytest.raises(ValueError):
        resolve_variant("mobilenetv2", "vgg19")


# ---------- U-Net integration ----------

@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("decoder", ["transpose", "bilinear"])
@pytest.mark.parametrize("skip", ["none", "se", "cbam"])
def test_output_shape_for_every_combination(name, decoder, skip):
    model = make(name, decoder_type=decoder, skip_type=skip).eval()
    with torch.inference_mode():
        out = model(torch.randn(1, 1, 64, 64))
    assert out.shape == (1, 1, 64, 64)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("size", [(256, 256), (255, 255), (96, 160)])
def test_skip_connections_handle_odd_sizes(name, size):
    model = make(name).eval()
    with torch.inference_mode():
        assert model(torch.randn(1, 1, *size)).shape == (1, 1, *size)


@pytest.mark.parametrize("name", NAMES)
def test_forward_and_backward_reach_every_parameter(name):
    model = make(name, skip_type="cbam").train()
    logits = model(torch.randn(2, 1, 64, 64))
    loss = BCEDiceLoss()(logits, torch.randint(0, 2, logits.shape).float())
    loss.backward()
    without = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not without


def test_input_normalisation():
    model = make(data_mean=0.236, data_std=0.205)
    pixels = torch.rand(1, 1, 8, 8)
    normalised = (pixels - 0.236) / 0.205
    expected = (pixels - model.encoder.mean) / model.encoder.std
    torch.testing.assert_close(model._encoder_input(normalised), expected)
    assert make(input_norm="dataset")._encoder_input(normalised) is normalised


# ---------- freezing and fine-tuning ----------

def train_step(model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    logits = model(torch.randn(2, 1, 64, 64))
    BCEDiceLoss()(logits, torch.ones_like(logits)).backward()
    optimizer.step()


@pytest.mark.parametrize("name", NAMES)
def test_frozen_encoder_keeps_weights_and_batchnorm(name):
    model = make(name)
    model.freeze_encoder()
    model.train()
    before = state_fingerprint(model.encoder.backbone)
    head = model.head.weight.detach().clone()
    train_step(model, torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1))
    assert state_fingerprint(model.encoder.backbone) == before
    assert not torch.equal(model.head.weight, head)

    model.unfreeze_encoder()
    assert all(p.requires_grad for p in model.encoder_parameters())
    train_step(model, torch.optim.AdamW(model.parameters(), lr=1e-2))
    assert state_fingerprint(model.encoder.backbone) != before


def test_warmup_strategy_and_parameter_groups():
    args = parse_args(["--model", "unet_encoder", "--encoder", "mobilenetv2", "--freeze-strategy", "warmup",
                       "--freeze-epochs", "2", "--epochs", "4", "--encoder-learning-rate", "1e-5"])
    validate_args(args)
    model = make()
    decoder_group, encoder_group = build_optimizer(model, args).param_groups
    assert (decoder_group["lr"], encoder_group["lr"]) == (1e-4, 1e-5)
    assert len(decoder_group["params"]) + len(encoder_group["params"]) == len(list(model.parameters()))
    assert [apply_freeze_strategy(model, args, e) for e in (1, 2, 3, 4)] == [True, True, False, False]


@pytest.mark.parametrize("argv", [
    ["--model", "unet_encoder", "--encoder", "mobilenetv2", "--no-pretrained", "--freeze-strategy", "frozen"],
    ["--model", "unet", "--freeze-strategy", "frozen"],
    ["--model", "unet", "--encoder-learning-rate", "1e-5"],
    ["--model", "unet_encoder", "--freeze-strategy", "warmup", "--freeze-epochs", "50"],
])
def test_contradicting_options_are_rejected(argv):
    with pytest.raises(ValueError):
        validate_args(parse_args(argv))


def test_build_model_guards():
    with pytest.raises(ValueError):
        build_model("unet", encoder="mobilenetv2")
    with pytest.raises(ValueError):
        build_model("unet_encoder")
    with pytest.raises(ValueError):
        build_model("unet_encoder", encoder="mobilenetv2", use_residual=True)


# ---------- checkpoints and existing tools ----------

@pytest.mark.parametrize("name", NAMES)
def test_checkpoint_round_trip_through_all_loaders(tmp_path, name):
    model = make(name, decoder_type="bilinear", skip_type="se", data_mean=0.236, data_std=0.205).eval()
    path = save(tmp_path / "m.pth", model)
    x = torch.randn(1, 1, 64, 64)
    rebuilt = build_model_from_config(model.model_config())
    rebuilt.load_state_dict(model.state_dict())
    with torch.inference_mode():
        expected = model(x)
        for other in (load_model(path)[0], load_segmenter(path, "cpu", SPLIT_FILE).model, rebuilt.eval()):
            torch.testing.assert_close(other(x), expected)
    saved = torch.load(path, weights_only=True)["model_config"]
    assert saved == model.model_config()
    assert saved["encoder_weights"]["variant"] == ENCODERS[name][0]
    args = parse_args(["--model", "unet_encoder", "--encoder", name])
    assert build_model_config(args, model) == model.model_config()


@pytest.mark.parametrize("name", NAMES)
def test_gradcam_on_frozen_and_loaded_model(tmp_path, name):
    model, info = load_model(save(tmp_path / "m.pth", make(name)))
    model.freeze_encoder()
    gradcam = SegGradCAM(model, info["xai_layers"])
    cams, _ = gradcam(torch.randn(1, 1, 64, 64))
    gradcam.remove()
    assert set(cams) == set(info["xai_layers"])


def test_display_names_are_unique():
    names = {display_name({"model": "unet_encoder", "encoder": n, "encoder_variant": v, "pretrained": p,
                           "decoder_type": d, "skip_type": s})
             for n, v in ALL_VARIANTS for p in (True, False)
             for d in ("transpose", "bilinear") for s in ("none", "se", "cbam")}
    assert len(names) == len(ALL_VARIANTS) * 12


def test_monitor_layer_names_exist():
    from backend.services.layer_monitor import LAYER_CONFIG

    modules = dict(make().named_modules())
    assert not [n for n in LAYER_CONFIG["unet_encoder"] if n not in modules]


# ---------- precision ----------

@pytest.mark.parametrize("name", NAMES)
def test_fp32_and_reduced_precision_inference(name):
    model = make(name).eval()
    x = torch.randn(1, 1, 64, 64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for precision in ("fp32", "fp16"):  # fp16 runs as bf16 on CPU
        out = InferenceRunner(model, device, precision)(x)
        assert out.dtype == torch.float32 and torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("name", NAMES)
def test_fp16_on_gpu_matches_fp32(name):
    model = make(name).eval()
    x = torch.randn(1, 1, 256, 256)
    device = torch.device("cuda")
    a, b = InferenceRunner(model, device, "fp32")(x), InferenceRunner(model, device, "fp16")(x)
    assert ((a > 0) == (b > 0)).float().mean() > 0.99


# ---------- pretrained weights ----------

def test_tampered_weight_file_is_refused(tmp_path):
    path = tmp_path / "model-deadbeef.pth"
    torch.save({"a": 1}, path, _use_new_zipfile_serialization=False)
    with pytest.raises(ValueError):
        read_weight_file(path)


def test_failed_download_never_falls_back_to_random_weights(monkeypatch):
    import timm

    real = timm.create_model

    def fake(name, *a, **kw):
        if kw.get("pretrained"):
            raise OSError("no network")
        return real(name, *a, **kw)

    monkeypatch.setattr(timm, "create_model", fake)
    with pytest.raises(OSError):
        EncoderUNet("mobilenetv2", pretrained=True)


def assert_pretrained(model):
    info = model.model_config()["encoder_weights"]
    assert info["pretrained"] and len(info["weights_sha256"]) == 64
    torch.manual_seed(0)
    assert state_fingerprint(PyramidEncoder(model.model_config()["encoder"]).backbone) != info["weights_sha256"]


@pytest.mark.parametrize("name,pattern", [("mobilenetv2", "mobilenetv2_100_ra-*.pth"),
                                          ("mobilenetv3", "mobilenetv3_large_100_ra-*.pth")])
def test_local_pretrained_weights(tmp_path, name, pattern):
    folder = os.environ.get("THYROVISION_WEIGHTS_DIR")
    files = sorted(Path(folder).glob(pattern)) if folder else []
    if not files:
        pytest.skip("THYROVISION_WEIGHTS_DIR with official weight files not set")
    model = EncoderUNet(name, pretrained=True, weights_path=files[0]).eval()
    assert_pretrained(model)

    # the single-channel filter is the sum of the RGB filters
    raw = read_weight_file(files[0])["conv_stem.weight"]
    loaded = next(iter(model.encoder.backbone.state_dict().values()))
    torch.testing.assert_close(loaded, raw.sum(1, keepdim=True))

    # pretrained info survives a checkpoint round trip, without needing the file again
    rebuilt, info = load_model(save(tmp_path / "m.pth", model))
    assert info["pretrained"]
    assert rebuilt.model_config()["encoder_weights"] == model.model_config()["encoder_weights"]
    assert state_fingerprint(rebuilt.encoder.backbone) == model.model_config()["encoder_weights"]["weights_sha256"]


@pytest.mark.skipif(not os.environ.get("THYROVISION_PRETRAINED_TESTS"), reason="downloads weights")
@pytest.mark.parametrize("name", NAMES)
def test_downloaded_pretrained_weights(name):
    assert_pretrained(EncoderUNet(name, pretrained=True))


# ---------- end to end ----------

@pytest.fixture(scope="module")
def dummy(tmp_path_factory):
    root = tmp_path_factory.mktemp("tn3k")
    subprocess.run([sys.executable, "-m", "data_engineering.make_dummy_dataset", "--out", str(root),
                    "--n-trainval", "20", "--n-test", "4"], check=True, capture_output=True, cwd=ROOT)
    from data_engineering import build_split, save_split

    return root, save_split(build_split(root, log=lambda *_: None), root / "split.json")


def run_training(dummy, out, run, *extra):
    root, split_file = dummy
    main(parse_args(["--device", "cpu", "--num-workers", "0", "--epochs", "2", "--batch-size", "4",
                     "--image-size", "64", "--deterministic", "--data-root", str(root),
                     "--split-file", str(split_file), "--checkpoint-root", str(out / "ckpt"),
                     "--experiment-root", str(out / "exp"), "--run-name", run, *extra]))
    return out / "ckpt" / run / "best_model.pth", out / "exp" / run


@pytest.fixture(autouse=True)
def restore_determinism():
    yield
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False


def test_training_smoke_and_comparison(tmp_path, dummy):
    base = ["--no-tensorboard"]
    run_training(dummy, tmp_path, "base", "--model", "unet", *base)
    best, experiment = run_training(
        dummy, tmp_path, "mnv4", "--model", "unet_encoder", "--encoder", "mobilenetv4", "--no-pretrained")

    with open(experiment / "history.csv") as f:
        history = list(csv.DictReader(f))
    assert list(history[0]) == ["epoch", "train_loss", "val_loss", "dice", "iou", "epoch_seconds"]
    assert len(history) == 2
    assert list((experiment / "tensorboard").glob("events.*"))
    config = json.loads((experiment / "run_config.json").read_text())
    assert config["split_sha256"] and config["model_config"]["encoder"] == "mobilenetv4"
    checkpoint = torch.load(best, weights_only=True)
    assert checkpoint["model_config"]["model"] == "unet_encoder"
    assert load_segmenter(best, "cpu", dummy[1]).model is not None  # safe loader used by the backend

    root, split_file = dummy
    rows, problems = compare(["base", "mnv4"], tmp_path / "ckpt", ("fp32",), "cpu", str(root), str(split_file),
                             tmp_path / "cmp", batch_size=4, warmup=1, iterations=2)
    assert not problems and [r["run"] for r in rows] == ["base", "mnv4"]
    # same images and weights, so the benchmark must reproduce the training validation score
    for row in rows:
        assert row["dice"] == pytest.approx(row["train_val_dice"], abs=1e-4)
    assert (tmp_path / "cmp" / "comparison.md").is_file()


def test_same_seed_gives_identical_runs(tmp_path, dummy):
    args = ["--model", "unet_encoder", "--encoder", "mobilenetv2", "--no-pretrained", "--no-tensorboard"]
    a, _ = run_training(dummy, tmp_path, "a", *args)
    b, _ = run_training(dummy, tmp_path, "b", *args)
    a, b = torch.load(a, weights_only=True), torch.load(b, weights_only=True)
    assert a["train_loss"] == b["train_loss"] and a["val_loss"] == b["val_loss"]
    for key, value in a["model_state_dict"].items():
        torch.testing.assert_close(value, b["model_state_dict"][key], rtol=0, atol=0)


def test_different_conditions_are_flagged():
    record = dict(image_size=256, epochs=50, batch_size=8, seed=42, learning_rate=1e-4, image_filter="none",
                  deterministic=True, split_sha256="x", train_gpu="T4", train_torch="2")
    assert not find_mismatches({"a": record, "b": dict(record)}, "x")
    assert find_mismatches({"a": record, "b": {**record, "epochs": 30}}, "x")
    assert find_mismatches({"a": record}, "other split")
