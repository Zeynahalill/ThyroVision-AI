"""U-Net with a pretrained encoder, reusing the V2 decoder and skip blocks."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from models.v2.decoders import DecoderBlock, DoubleConv

from .backbones import PyramidEncoder

DECODER_FEATURES = (256, 128, 64, 32, 16)  # output channels at strides 16, 8, 4, 2, 1
INPUT_NORMS = ("encoder", "dataset")


class EncoderUNet(nn.Module):
    """Stride 32 is the bottleneck, strides 16..2 are encoder skips.

    No pretrained backbone here needs to provide a full-resolution map, so a small
    trainable stem supplies the stride-1 skip for all encoders alike.
    """

    def __init__(
        self,
        encoder: str = "mobilenetv2",
        encoder_variant: str | None = None,
        pretrained: bool = False,
        in_channels: int = 1,
        out_channels: int = 1,
        decoder_type: str = "transpose",
        skip_type: str = "none",
        decoder_features=DECODER_FEATURES,
        bottleneck_channels: int = 256,
        input_norm: str = "encoder",
        data_mean: float = 0.5,
        data_std: float = 0.25,
        weights_path: str | Path | None = None,
    ):
        super().__init__()
        if len(decoder_features) != 5:
            raise ValueError("decoder_features needs 5 values (strides 16, 8, 4, 2, 1).")
        if input_norm not in INPUT_NORMS:
            raise ValueError(f"input_norm must be one of {INPUT_NORMS}.")

        self.decoder_type = decoder_type
        self.skip_type = skip_type
        self.input_norm = input_norm
        self.data_mean = float(data_mean)
        self.data_std = float(data_std)

        self.encoder = PyramidEncoder(encoder, encoder_variant, pretrained, in_channels, weights_path)
        enc = self.encoder.channels
        self.stem = DoubleConv(in_channels, decoder_features[-1])
        self.bottleneck = nn.Sequential(
            nn.Conv2d(enc[-1], bottleneck_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(bottleneck_channels),
            nn.ReLU(inplace=True),
        )

        skip_channels = [enc[3], enc[2], enc[1], enc[0], decoder_features[-1]]
        in_ch = bottleneck_channels
        self.decoders = nn.ModuleList()
        for skip_ch, out_ch in zip(skip_channels, decoder_features):
            self.decoders.append(DecoderBlock(in_ch, skip_ch, out_ch, decoder_type, skip_type))
            in_ch = out_ch
        self.head = nn.Conv2d(decoder_features[-1], out_channels, kernel_size=1)

        self._config = {
            "model": "unet_encoder",
            "encoder": encoder,
            "encoder_variant": self.encoder.variant,
            "pretrained": bool(pretrained),
            "encoder_weights": self.encoder.weight_info,
            "in_channels": in_channels,
            "out_channels": out_channels,
            "decoder_type": decoder_type,
            "skip_type": skip_type,
            "decoder_features": tuple(int(f) for f in decoder_features),
            "bottleneck_channels": int(bottleneck_channels),
            "input_norm": input_norm,
            "data_mean": self.data_mean,
            "data_std": self.data_std,
        }

    def model_config(self) -> dict:
        """Everything a checkpoint needs to rebuild this model (plain types only)."""
        return dict(self._config)

    def freeze_encoder(self) -> None:
        self.encoder.freeze()

    def unfreeze_encoder(self) -> None:
        self.encoder.unfreeze()

    def encoder_parameters(self):
        return self.encoder.parameters()

    def decoder_parameters(self):
        return (p for name, p in self.named_parameters() if not name.startswith("encoder."))

    def _encoder_input(self, x: torch.Tensor) -> torch.Tensor:
        """Re-express dataset-normalised pixels in the statistics of the pretrained weights."""
        if self.input_norm == "dataset":
            return x
        pixels = x * self.data_std + self.data_mean
        return (pixels - self.encoder.mean) / self.encoder.std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        full = self.stem(x)
        s2, s4, s8, s16, s32 = self.encoder(self._encoder_input(x))
        y = self.bottleneck(s32)
        for decoder, skip in zip(self.decoders, (s16, s8, s4, s2, full)):
            y = decoder(y, skip)
        return self.head(y)


def build_encoder_unet_from_config(config: dict) -> EncoderUNet:
    """Rebuild from a checkpoint. Never downloads: the state dict holds all weights."""
    keys = (
        "encoder", "encoder_variant", "in_channels", "out_channels", "decoder_type",
        "skip_type", "decoder_features", "bottleneck_channels", "input_norm", "data_mean", "data_std",
    )
    missing = [k for k in keys if k not in config]
    if missing:
        raise ValueError(f"Encoder U-Net checkpoints need model_config keys: {missing}")
    model = EncoderUNet(pretrained=False, **{k: config[k] for k in keys})
    # keep the record of the original initialisation
    for key in ("pretrained", "encoder_weights"):
        if key in config:
            model._config[key] = config[key]
    return model
