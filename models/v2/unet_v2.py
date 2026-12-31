import torch
import torch.nn as nn
from .decoders import DoubleConv, DecoderBlock


class UNetV2SkipDecoder(nn.Module):
    """U-Net V2 with configurable Skip Connections (none/cbam/se) and Decoder (transpose/bilinear)."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        features=(32, 64, 128, 256),
        decoder_type: str = "transpose",
        skip_type: str = "none",
    ):
        super().__init__()
        self.decoder_type = decoder_type
        self.skip_type = skip_type

        self.encoders = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        ch = in_channels
        for f in features:
            self.encoders.append(DoubleConv(ch, f))
            ch = f

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        self.decoders = nn.ModuleList()
        rev_features = list(reversed(features))
        in_ch = features[-1] * 2
        for f in rev_features:
            self.decoders.append(
                DecoderBlock(
                    in_channels=in_ch,
                    skip_channels=f,
                    out_channels=f,
                    decoder_type=decoder_type,
                    skip_type=skip_type,
                )
            )
            in_ch = f

        self.head = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]

        for dec, skip in zip(self.decoders, skips):
            x = dec(x, skip)

        return self.head(x)
