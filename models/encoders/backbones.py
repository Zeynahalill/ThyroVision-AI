"""Unified multi-scale encoder interface over timm backbones.

Every encoder returns five feature maps at strides 2, 4, 8, 16 and 32, so one
decoder fits all of them. Channel counts differ and are exposed as `.channels`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn as nn

STRIDES = (2, 4, 8, 16, 32)

# name -> (default timm variant, allowed variants)
ENCODERS: dict[str, tuple[str, tuple[str, ...]]] = {
    "vgg19": ("vgg19_bn", ("vgg19_bn", "vgg19")),
    "mobilenetv2": ("mobilenetv2_100", ("mobilenetv2_100",)),
    "mobilenetv3": ("mobilenetv3_large_100", ("mobilenetv3_large_100", "mobilenetv3_small_100")),
    "mobilenetv4": ("mobilenetv4_conv_small", ("mobilenetv4_conv_small", "mobilenetv4_conv_medium")),
}


def resolve_variant(name: str, variant: str | None = None) -> str:
    if name not in ENCODERS:
        raise ValueError(f"Unsupported encoder: {name!r}. Choose from {sorted(ENCODERS)}.")
    default, allowed = ENCODERS[name]
    variant = variant or default
    if variant not in allowed:
        raise ValueError(f"Unsupported variant {variant!r} for {name}. Choose from {list(allowed)}.")
    return variant


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_fingerprint(module: nn.Module) -> str:
    """Hash of all weights, to prove which initial weights a run started from."""
    digest = hashlib.sha256()
    for key, value in module.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def read_weight_file(path: str | Path) -> dict:
    """Load a local pretrained file without running arbitrary pickle code.

    Old official releases use the legacy torch format, which `weights_only=True`
    cannot read. They are accepted only when the file hash matches the hash in
    the official file name (e.g. mobilenetv2_100_ra-b33bc2c4.pth).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Pretrained weight file not found: {path}")
    expected = path.stem.rsplit("-", 1)[-1].lower()
    is_hash = len(expected) == 8 and all(c in "0123456789abcdef" for c in expected)
    if is_hash and not file_sha256(path).startswith(expected):
        raise ValueError(f"Weight file hash mismatch: {path.name}")

    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        expected = path.stem.rsplit("-", 1)[-1].lower()
        is_hash = len(expected) == 8 and all(c in "0123456789abcdef" for c in expected)
        if not (is_hash and file_sha256(path).startswith(expected)):
            raise ValueError(
                f"Cannot safely load {path.name}: not a weights-only file and its hash "
                "does not match an official file name."
            )
        return torch.load(path, map_location="cpu", weights_only=False)


class PyramidEncoder(nn.Module):
    """A timm backbone returning features at strides 2..32, with freeze control."""

    def __init__(
        self,
        name: str,
        variant: str | None = None,
        pretrained: bool = False,
        in_channels: int = 1,
        weights_path: str | Path | None = None,
    ):
        super().__init__()
        try:
            import timm
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Encoder models need timm: pip install \"timm>=1.0.15\"") from exc

        self.name = name
        self.variant = resolve_variant(name, variant)
        if weights_path and not pretrained:
            raise ValueError("A weights file was given but pretrained is False.")

        kwargs = {}
        if weights_path:
            kwargs["pretrained_cfg_overlay"] = {"state_dict": read_weight_file(weights_path)}

        def create(**extra):
            return timm.create_model(self.variant, features_only=True, in_chans=in_channels, **extra, **kwargs)

        # VGG lists an extra stride-1 level, so pick the levels by stride, not by position
        reductions = create(pretrained=False).feature_info.reduction() if name == "vgg19" else list(STRIDES)
        indices = tuple(reductions.index(s) for s in STRIDES)
        # pretrained=True raises if the download fails: never fall back to random weights silently
        self.backbone = create(pretrained=pretrained, out_indices=indices)

        if list(self.backbone.feature_info.reduction()) != list(STRIDES):
            raise RuntimeError(f"{self.variant} does not provide strides {STRIDES}")
        self.channels = tuple(self.backbone.feature_info.channels())
        self.frozen = False

        cfg = timm.models.get_pretrained_cfg(self.variant)
        # one grayscale channel: average the RGB statistics the weights were trained with
        self.mean = float(sum(cfg.mean) / len(cfg.mean))
        self.std = float(sum(cfg.std) / len(cfg.std))

        self.weight_info: dict = {"pretrained": bool(pretrained), "variant": self.variant, "timm_version": timm.__version__}
        if pretrained:
            self.weight_info.update(
                source="local_file" if weights_path else "timm_hub",
                tag=str(cfg.tag),
                hf_hub_id=str(cfg.hf_hub_id or ""),
                url=str(cfg.url or ""),
                weights_sha256=state_fingerprint(self.backbone),
            )
            if weights_path:
                self.weight_info.update(file_name=Path(weights_path).name, file_sha256=file_sha256(weights_path))

    def freeze(self) -> None:
        self.frozen = True
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def unfreeze(self) -> None:
        self.frozen = False
        self.backbone.requires_grad_(True)
        self.backbone.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()  # otherwise BatchNorm statistics of a frozen encoder still drift
        return self

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return self.backbone(x)
