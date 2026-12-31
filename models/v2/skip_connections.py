import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for skip connections."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid_channels = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, mid_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        weights = self.fc(self.pool(x)).view(b, c, 1, 1)
        return x * weights


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module (Channel + Spatial Attention)."""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        mid_channels = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, mid_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, channels, bias=False),
        )
        padding = kernel_size // 2
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        # Channel Attention
        avg_out = self.mlp(F.adaptive_avg_pool2d(x, 1))
        max_out = self.mlp(F.adaptive_max_pool2d(x, 1))
        ch_att = torch.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        x = x * ch_att

        # Spatial Attention
        avg_sp = torch.mean(x, dim=1, keepdim=True)
        max_sp, _ = torch.max(x, dim=1, keepdim=True)
        sp_att = torch.sigmoid(self.spatial_conv(torch.cat([avg_sp, max_sp], dim=1)))
        return x * sp_att


def align_spatial_dims(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Ensures spatial (H, W) compatibility before concatenation."""
    if x.shape[2:] != target.shape[2:]:
        x = F.interpolate(x, size=target.shape[2:], mode="bilinear", align_corners=False)
    return x


def build_skip_block(skip_type: str, channels: int) -> nn.Module:
    skip_type = skip_type.lower()
    if skip_type == "none":
        return nn.Identity()
    if skip_type == "se":
        return SEBlock(channels)
    if skip_type == "cbam":
        return CBAMBlock(channels)
    raise ValueError(f"Unsupported skip_type: {skip_type}. Choose from ['none', 'se', 'cbam'].")
