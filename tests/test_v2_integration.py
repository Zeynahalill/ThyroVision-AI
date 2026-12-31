"""Save and reload checkpoints for every architecture through each loader."""

from argparse import Namespace
from pathlib import Path

import pytest
import torch

from computer_vision.segmentation import load_segmenter
from evaluation.model_loader import display_name, load_model
from evaluation.xai import SegGradCAM
from training.train import build_model, build_model_config
from training.visualize_results import build_model_from_config

SPLIT_FILE = Path(__file__).resolve().parents[1] / "data/splits/tn3k_split.json"

V1 = [("unet", False), ("attention_unet", False), ("attention_unet", True),
      ("unet_plus_plus", False), ("unet_plus_plus", True)]
V2 = [(d, s) for d in ("transpose", "bilinear") for s in ("none", "se", "cbam")]
CASES = [(m, r, "transpose", "none") for m, r in V1] + [("unet_v2", False, d, s) for d, s in V2]


def make_model(name, residual, decoder, skip):
    return build_model(name, use_residual=residual, decoder_type=decoder, skip_type=skip).eval()


def make_config(name, residual, decoder, skip):
    return build_model_config(Namespace(model=name, use_residual=residual,
                                        decoder_type=decoder, skip_type=skip))


def save(path, model, config):
    torch.save({"model_state_dict": model.state_dict(), "model_config": config,
                "training_config": {"image_size": 64}}, path)
    return path


def assert_same_output(expected, actual):
    x = torch.randn(1, 1, 64, 64)
    with torch.inference_mode():
        torch.testing.assert_close(actual.eval()(x), expected(x))


@pytest.mark.parametrize("case", CASES)
def test_checkpoint_round_trip(tmp_path, case):
    model, config = make_model(*case), make_config(*case)
    path = save(tmp_path / "m.pth", model, config)

    assert_same_output(model, load_segmenter(path, "cpu", SPLIT_FILE).model)
    assert_same_output(model, load_model(path)[0])
    rebuilt = build_model_from_config(config)
    rebuilt.load_state_dict(model.state_dict())
    assert_same_output(model, rebuilt)


@pytest.mark.parametrize("case", CASES[:5])
def test_v1_config_has_no_v2_keys(case):
    assert not {"decoder_type", "skip_type"} & set(make_config(*case))


@pytest.mark.parametrize("case", CASES[:5])
def test_v1_checkpoint_with_v2_keys_still_loads(tmp_path, case):
    """Checkpoints trained on feature/v2-skip-decoder store the keys for all models."""
    model = make_model(*case)
    config = {**make_config(*case), "decoder_type": "transpose", "skip_type": "none"}
    path = save(tmp_path / "m.pth", model, config)

    assert_same_output(model, load_segmenter(path, "cpu", SPLIT_FILE).model)
    assert_same_output(model, load_model(path)[0])


@pytest.mark.parametrize("decoder,skip", V2)
def test_v2_weights_only_file_and_gradcam(tmp_path, decoder, skip):
    model = make_model("unet_v2", False, decoder, skip)
    torch.save(model.state_dict(), tmp_path / "w.pth")

    loaded, info = load_model(tmp_path / "w.pth")

    assert (info["decoder_type"], info["skip_type"]) == (decoder, skip)
    assert_same_output(model, loaded)
    gradcam = SegGradCAM(loaded, info["xai_layers"])
    cams, _ = gradcam(torch.randn(1, 1, 64, 64))
    gradcam.remove()
    assert set(cams) == set(info["xai_layers"])


def test_v2_variant_names_are_unique():
    names = {display_name({"model": "unet_v2", "decoder_type": d, "skip_type": s}) for d, s in V2}
    assert len(names) == len(V2)


@pytest.mark.parametrize("kwargs", [
    {"model_name": "unet", "skip_type": "cbam"},
    {"model_name": "attention_unet", "decoder_type": "bilinear"},
    {"model_name": "unet_v2", "use_residual": True},
])
def test_unsupported_options_are_rejected(kwargs):
    with pytest.raises(ValueError):
        build_model(**kwargs)
