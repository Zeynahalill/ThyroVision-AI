"""U-Net with interchangeable pretrained encoders for V2 Task 01."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


def _adapt_first_conv(module: nn.Module, in_channels: int = 1) -> None:
    """Adapt the first RGB stem to grayscale while retaining pretrained filters."""
    for name, child in module.named_children():
        if isinstance(child, nn.Conv2d) and child.in_channels == 3:
            replacement = nn.Conv2d(
                in_channels, child.out_channels, child.kernel_size,
                child.stride, child.padding, dilation=child.dilation,
                groups=child.groups, bias=child.bias is not None,
                padding_mode=child.padding_mode,
            )
            with torch.no_grad():
                replacement.weight.copy_(child.weight.mean(dim=1, keepdim=True))
                if child.bias is not None:
                    replacement.bias.copy_(child.bias)
            setattr(module, name, replacement)
            return
        _adapt_first_conv(child, in_channels)


class _StageEncoder(nn.Module):
    def __init__(self, stages, channels):
        super().__init__()
        if len(stages) != 5 or len(channels) != 5:
            raise ValueError("An encoder must expose five stages and five channel counts")
        self.stages = nn.ModuleList(stages)
        self.channels = tuple(channels)

    def forward(self, x):
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class _TimmEncoder(nn.Module):
    def __init__(self, pretrained: bool):
        super().__init__()
        import timm
        self.model = timm.create_model(
            "mobilenetv4_conv_small.e2400_r224_in1k",
            pretrained=pretrained, features_only=True, in_chans=1,
        )
        self.channels = tuple(self.model.feature_info.channels())[-5:]

    def forward(self, x):
        return self.model(x)[-5:]


def _torchvision_encoder(name: str, pretrained: bool):
    from torchvision.models import (
        MobileNet_V2_Weights, MobileNet_V3_Large_Weights, VGG19_Weights,
        mobilenet_v2, mobilenet_v3_large, vgg19,
    )
    if name == "vgg19":
        model = vgg19(weights=VGG19_Weights.DEFAULT if pretrained else None)
        _adapt_first_conv(model)
        f = model.features
        return _StageEncoder(
            [f[:4], f[5:9], f[10:18], f[19:27], f[28:36]],
            (64, 128, 256, 512, 512),
        )
    if name == "mobilenet_v2":
        model = mobilenet_v2(
            weights=MobileNet_V2_Weights.DEFAULT if pretrained else None
        )
        _adapt_first_conv(model)
        f = model.features
        return _StageEncoder(
            [f[:2], f[2:4], f[4:7], f[7:14], f[14:]],
            (16, 24, 32, 96, 1280),
        )
    if name == "mobilenet_v3":
        model = mobilenet_v3_large(
            weights=MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        )
        _adapt_first_conv(model)
        f = model.features
        return _StageEncoder(
            [f[:2], f[2:4], f[4:7], f[7:14], f[14:]],
            (16, 24, 40, 160, 960),
        )
    raise ValueError(f"Unsupported encoder: {name}")


def build_encoder(name: str, pretrained: bool = True):
    if name == "mobilenet_v4":
        return _TimmEncoder(pretrained)
    return _torchvision_encoder(name, pretrained)


class EncoderUNet(nn.Module):
    """U-Net decoder driven by VGG19/MobileNet V2/V3/V4 features."""
    def __init__(self, encoder_name: str, pretrained: bool = True, out_channels: int = 1):
        super().__init__()
        self.encoder_name = encoder_name
        self.encoder = build_encoder(encoder_name, pretrained)
        channels = self.encoder.channels
        self.decoder = nn.ModuleList()
        current = channels[-1]
        for skip_channels in reversed(channels[:-1]):
            self.decoder.append(nn.ConvTranspose2d(current, skip_channels, 2, 2))
            self.decoder.append(DoubleConv(skip_channels * 2, skip_channels))
            current = skip_channels
        self.final_conv = nn.Conv2d(current, out_channels, 1)

    def forward(self, x):
        input_size = x.shape[-2:]
        features = self.encoder(x)
        current = features[-1]
        for index, skip in enumerate(reversed(features[:-1])):
            current = self.decoder[index * 2](current)
            if current.shape[-2:] != skip.shape[-2:]:
                current = F.interpolate(
                    current, size=skip.shape[-2:], mode="bilinear", align_corners=False
                )
            current = self.decoder[index * 2 + 1](torch.cat([skip, current], dim=1))
        logits = self.final_conv(current)
        if logits.shape[-2:] != input_size:
            logits = F.interpolate(
                logits, size=input_size, mode="bilinear", align_corners=False
            )
        return logits


def build_encoder_unet(encoder_name: str, pretrained: bool = True) -> EncoderUNet:
    return EncoderUNet(encoder_name, pretrained=pretrained)
