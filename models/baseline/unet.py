
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive convolutional layers for feature extraction."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """Baseline U-Net architecture for thyroid nodule segmentation."""

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        features=(32, 64, 128, 256)
    ):
        super().__init__()

        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()

        # Reduce spatial dimensions by a factor of two
        self.pool = nn.MaxPool2d(
            kernel_size=2, stride=2
        )

        # Encoder: extract hierarchical image features
        for feature in features:
            self.encoder.append(
                DoubleConv(in_channels, feature)
            )
            in_channels = feature

        # Bottleneck: process deep semantic features
        self.bottleneck = DoubleConv(
            features[-1], features[-1] * 2
        )

        # Decoder: recover spatial resolution
        for feature in reversed(features):

            # Upsample the feature map
            self.decoder.append(
                nn.ConvTranspose2d(
                    feature * 2,
                    feature,
                    kernel_size=2,
                    stride=2
                )
            )

            # Refine concatenated encoder and decoder features
            self.decoder.append(
                DoubleConv(feature * 2, feature)
            )

        # Generate pixel-wise segmentation logits
        self.final_conv = nn.Conv2d(
            features[0],
            out_channels,
            kernel_size=1
        )

    def forward(self, x):
        skip_connections = []

        # Encoder forward pass
        for layer in self.encoder:
            x = layer(x)

            # Preserve spatial features for skip connections
            skip_connections.append(x)

            # Downsample the feature map
            x = self.pool(x)

        # Bottleneck forward pass
        x = self.bottleneck(x)

        # Reverse skip connections to match decoder order
        skip_connections.reverse()

        # Decoder forward pass
        for i in range(0, len(self.decoder), 2):
            x = self.decoder[i](x)

            skip = skip_connections[i // 2]

            # Handle potential spatial dimension mismatches
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(
                    x,
                    size=skip.shape[2:],
                    mode="bilinear",
                    align_corners=False
                )

            # Combine encoder and decoder features
            x = torch.cat([skip, x], dim=1)

            # Refine the combined feature map
            x = self.decoder[i + 1](x)

        # Return raw logits without sigmoid activation
        return self.final_conv(x)


if __name__ == "__main__":

    # Select GPU if CUDA is available
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Initialize the model
    model = UNet().to(device)

    # Generate a dummy batch of grayscale ultrasound images
    x = torch.randn(
        2, 1, 256, 256, device=device
    )

    # Switch to evaluation mode
    model.eval()

    # Perform a forward pass without gradient computation
    with torch.no_grad():
        output = model(x)

    # Calculate the number of trainable parameters
    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    # Display model information
    print("Device:", device)
    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Trainable parameters:", f"{parameters:,}")

    # Verify that input and output shapes match
    assert output.shape == x.shape

    print("U-Net model test: SUCCESS")
