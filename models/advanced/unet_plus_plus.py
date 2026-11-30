import torch
import torch.nn as nn
import torch.nn.functional as F

from models.advanced.attention_blocks import ConvBlock


class UNetPlusPlus(nn.Module):
    """U-Net++ (Nested U-Net) for thyroid nodule segmentation."""

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        features=(32, 64, 128, 256),
        use_residual=False,
    ):
        super().__init__()

        f0, f1, f2, f3 = features
        f4 = f3 * 2

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder backbone (column 0)
        self.conv0_0 = ConvBlock(in_channels, f0, use_residual=use_residual)
        self.conv1_0 = ConvBlock(f0, f1, use_residual=use_residual)
        self.conv2_0 = ConvBlock(f1, f2, use_residual=use_residual)
        self.conv3_0 = ConvBlock(f2, f3, use_residual=use_residual)
        self.conv4_0 = ConvBlock(f3, f4, use_residual=use_residual)

        # Nested dense skip pathways
        self.conv0_1 = ConvBlock(f0 + f1, f0, use_residual=use_residual)
        self.conv1_1 = ConvBlock(f1 + f2, f1, use_residual=use_residual)
        self.conv2_1 = ConvBlock(f2 + f3, f2, use_residual=use_residual)
        self.conv3_1 = ConvBlock(f3 + f4, f3, use_residual=use_residual)

        self.conv0_2 = ConvBlock(f0 * 2 + f1, f0, use_residual=use_residual)
        self.conv1_2 = ConvBlock(f1 * 2 + f2, f1, use_residual=use_residual)
        self.conv2_2 = ConvBlock(f2 * 2 + f3, f2, use_residual=use_residual)

        self.conv0_3 = ConvBlock(f0 * 3 + f1, f0, use_residual=use_residual)
        self.conv1_3 = ConvBlock(f1 * 3 + f2, f1, use_residual=use_residual)

        self.conv0_4 = ConvBlock(f0 * 4 + f1, f0, use_residual=use_residual)

        self.final_conv = nn.Conv2d(f0, out_channels, kernel_size=1)

    @staticmethod
    def _up(x, target):
        return F.interpolate(x, size=target.shape[2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        x0_0 = self.conv0_0(x)

        x1_0 = self.conv1_0(self.pool(x0_0))
        x0_1 = self.conv0_1(torch.cat([x0_0, self._up(x1_0, x0_0)], dim=1))

        x2_0 = self.conv2_0(self.pool(x1_0))
        x1_1 = self.conv1_1(torch.cat([x1_0, self._up(x2_0, x1_0)], dim=1))
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self._up(x1_1, x0_0)], dim=1))

        x3_0 = self.conv3_0(self.pool(x2_0))
        x2_1 = self.conv2_1(torch.cat([x2_0, self._up(x3_0, x2_0)], dim=1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self._up(x2_1, x1_0)], dim=1))
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self._up(x1_2, x0_0)], dim=1))

        x4_0 = self.conv4_0(self.pool(x3_0))
        x3_1 = self.conv3_1(torch.cat([x3_0, self._up(x4_0, x3_0)], dim=1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self._up(x3_1, x2_0)], dim=1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self._up(x2_2, x1_0)], dim=1))
        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self._up(x1_3, x0_0)], dim=1))

        return self.final_conv(x0_4)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetPlusPlus().to(device)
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
    print("U-Net++ test: SUCCESS")
