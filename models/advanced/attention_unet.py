import torch
import torch.nn as nn
import torch.nn.functional as F

from models.advanced.attention_blocks import AttentionGate, ConvBlock


class AttentionUNet(nn.Module):
    """Attention U-Net for thyroid nodule segmentation."""

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        features=(32, 64, 128, 256),
        use_residual=False,
    ):
        super().__init__()

        self.encoder = nn.ModuleList()
        self.upconvs = nn.ModuleList()
        self.attention_gates = nn.ModuleList()
        self.decoder_convs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        ch = in_channels
        for feature in features:
            self.encoder.append(ConvBlock(ch, feature, use_residual=use_residual))
            ch = feature

        self.bottleneck = ConvBlock(features[-1], features[-1] * 2, use_residual=use_residual)

        for feature in reversed(features):
            self.upconvs.append(
                nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2)
            )
            self.attention_gates.append(
                AttentionGate(f_g=feature, f_l=feature, f_int=feature // 2)
            )
            self.decoder_convs.append(
                ConvBlock(feature * 2, feature, use_residual=use_residual)
            )

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skip_connections = []

        for layer in self.encoder:
            x = layer(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections.reverse()

        for idx in range(len(self.upconvs)):
            x = self.upconvs[idx](x)
            skip = skip_connections[idx]

            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)

            skip = self.attention_gates[idx](g=x, x=skip)
            x = torch.cat([skip, x], dim=1)
            x = self.decoder_convs[idx](x)

        return self.final_conv(x)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AttentionUNet().to(device)
    x = torch.randn(2, 1, 256, 256, device=device)
    model.eval()
    with torch.no_grad():
        out = model(x)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Device:", device)
    print("Input shape:", x.shape)
    print("Output shape:", out.shape)
    print("Trainable parameters:", f"{params:,}")
    assert out.shape == x.shape
    print("Attention U-Net test: SUCCESS")
