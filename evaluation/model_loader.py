"""Build any ThyroVision segmentation model from a checkpoint file."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn

from models.advanced.attention_unet import AttentionUNet
from models.advanced.unet_plus_plus import UNetPlusPlus
from models.baseline.unet import UNet
from models.encoders import ENCODERS, build_encoder_unet_from_config
from models.v2 import UNetV2SkipDecoder

MODEL_REGISTRY: dict[str, Callable[[dict], nn.Module]] = {
    "unet": lambda c: UNet(c["in_channels"], c["out_channels"], tuple(c["features"])),
    "attention_unet": lambda c: AttentionUNet(
        c["in_channels"], c["out_channels"], tuple(c["features"]), c.get("use_residual", False)
    ),
    "unet_plus_plus": lambda c: UNetPlusPlus(
        c["in_channels"], c["out_channels"], tuple(c["features"]), c.get("use_residual", False)
    ),
    "unet_v2": lambda c: UNetV2SkipDecoder(
        c["in_channels"], c["out_channels"], tuple(c["features"]),
        c.get("decoder_type", "transpose"), c.get("skip_type", "none"),
    ),
    "unet_encoder": build_encoder_unet_from_config,
}

XAI_LAYERS: dict[str, list[str]] = {
    "unet": ["encoder.3", "bottleneck", "decoder.7"],
    "attention_unet": ["encoder.3", "bottleneck", "decoder_convs.3"],
    "unet_plus_plus": ["conv3_0", "conv4_0", "conv0_4"],
    "unet_v2": ["encoders.3", "bottleneck", "decoders.3"],
    "unet_encoder": ["bottleneck", "decoders.2", "decoders.4"],
}

DEFAULT_CONFIG = {"in_channels": 1, "out_channels": 1, "features": (32, 64, 128, 256), "use_residual": False}


def register_model(name: str, builder: Callable[[dict], nn.Module], xai_layers: list[str] | None = None) -> None:
    """Add a new architecture so benchmark/XAI can load its checkpoints."""
    MODEL_REGISTRY[name] = builder
    if xai_layers:
        XAI_LAYERS[name] = xai_layers


def infer_model_name(state: dict) -> str | None:
    """Guess the architecture from weight names (older checkpoints have no model name)."""
    keys = " ".join(state)
    if "encoder.backbone." in keys:
        return "unet_encoder"
    if "attention_gates." in keys:
        return "attention_unet"
    if "conv0_4." in keys:
        return "unet_plus_plus"
    if "encoders." in keys and "decoders." in keys:
        return "unet_v2"
    if "decoder." in keys and "bottleneck." in keys:
        return "unet"
    return None


def infer_v2_options(state: dict) -> dict:
    """Recover decoder and skip types from U-Net V2 weight names."""
    keys = " ".join(state)
    skip = "cbam" if ".skip_block.spatial_conv." in keys else "se" if ".skip_block.fc." in keys else "none"
    return {"decoder_type": "bilinear" if ".up.1." in keys else "transpose", "skip_type": skip}


def load_model(
    checkpoint: str | Path,
    device: torch.device | str = "cpu",
    model_name: str | None = None,
    use_residual: bool | None = None,
) -> tuple[nn.Module, dict]:
    """Return (model in eval mode, info). Reads model_config saved by training/train.py."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        config = {**DEFAULT_CONFIG, **ckpt.get("model_config", {})}
    else:
        state, config = ckpt, dict(DEFAULT_CONFIG)
        ckpt = {}

    if model_name:
        config["model"] = model_name
    if use_residual is not None:
        config["use_residual"] = use_residual
    elif "use_residual" not in ckpt.get("model_config", {}):
        config["use_residual"] = any(".shortcut" in k for k in state)
    name = config.get("model") or infer_model_name(state)
    config["model"] = name
    if name == "unet_v2":
        config = {**infer_v2_options(state), **config}
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}. Pass model_name, one of {sorted(MODEL_REGISTRY)}")

    model = MODEL_REGISTRY[name](config)
    model.load_state_dict(state)
    model.to(device).eval()

    info = {
        "model": name,
        "use_residual": bool(config.get("use_residual", False)),
        "checkpoint": str(checkpoint),
        "epoch": ckpt.get("epoch"),
        "val_dice": ckpt.get("dice"),
        "xai_layers": XAI_LAYERS.get(name, []),
    }
    if name == "unet_v2":
        info["decoder_type"] = config["decoder_type"]
        info["skip_type"] = config["skip_type"]
    if name == "unet_encoder":
        for key in ("encoder", "encoder_variant", "pretrained", "decoder_type", "skip_type"):
            info[key] = config.get(key)
    return model, info


def display_name(info: dict) -> str:
    if info["model"] == "unet_v2":
        # Distinct per variant: the name is also used in output file names.
        skip = info.get("skip_type", "none")
        suffix = "" if skip == "none" else f" {skip.upper()}"
        return f"U-Net V2 {info.get('decoder_type', 'transpose').title()}{suffix}"
    if info["model"] == "unet_encoder":
        labels = {"vgg19": "VGG19", "mobilenetv2": "MobileNetV2", "mobilenetv3": "MobileNetV3",
                  "mobilenetv4": "MobileNetV4"}
        parts = ["U-Net", labels[info["encoder"]]]
        if info.get("encoder_variant") != ENCODERS[info["encoder"]][0]:
            parts.append(info["encoder_variant"])
        parts.append(info.get("decoder_type", "transpose").title())
        if info.get("skip_type", "none") != "none":
            parts.append(info["skip_type"].upper())
        if not info.get("pretrained"):
            parts.append("Scratch")
        return " ".join(parts)
    names = {"unet": "U-Net", "attention_unet": "Attention U-Net", "unet_plus_plus": "U-Net++"}
    base = names.get(info["model"], info["model"])
    return f"Residual {base}" if info.get("use_residual") else base


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: nn.Module) -> float:
    total = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()))
    return total / 1024**2
