import torch
import torch.nn as nn
from .skip_connections import align_spatial_dims, build_skip_block


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    """Configurable Decoder block supporting Bilinear Upsampling and Transposed Convolution."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        decoder_type: str = "transpose",
        skip_type: str = "none",
    ):
        super().__init__()
        decoder_type = decoder_type.lower()

        if decoder_type == "transpose":
            self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        elif decoder_type == "bilinear":
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        else:
            raise ValueError(f"Unsupported decoder_type: {decoder_type}. Choose from ['transpose', 'bilinear'].")

        self.skip_block = build_skip_block(skip_type, skip_channels)
        self.conv = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = align_spatial_dims(x, skip)
        skip = self.skip_block(skip)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)
