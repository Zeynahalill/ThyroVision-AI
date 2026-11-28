
import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """Soft Dice loss for binary image segmentation."""

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):

        # Convert raw logits into probabilities
        probabilities = torch.sigmoid(logits.float())
        targets = targets.float()

        # Flatten each image independently
        probabilities = probabilities.flatten(start_dim=1)
        targets = targets.flatten(start_dim=1)

        # Calculate the overlapping region
        intersection = (probabilities * targets).sum(dim=1)

        # Calculate the Dice coefficient
        dice = (
            2.0 * intersection + self.smooth
        ) / (
            probabilities.sum(dim=1)
            + targets.sum(dim=1)
            + self.smooth
        )

        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """Combined BCE and Dice loss for binary segmentation."""

    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):

        # Calculate pixel-wise classification loss
        bce_loss = self.bce(logits.float(), targets.float())

        # Calculate region-based segmentation loss
        dice_loss = self.dice(logits, targets)

        # Combine both loss components
        total_loss = (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
        )

        return total_loss


if __name__ == "__main__":

    # Generate a dummy prediction and binary target
    logits = torch.randn(
        2, 1, 256, 256, requires_grad=True
    )

    targets = torch.randint(
        0, 2, (2, 1, 256, 256)
    ).float()

    criterion = BCEDiceLoss()

    loss = criterion(logits, targets)

    # Verify that gradients can be computed
    loss.backward()

    assert torch.isfinite(loss).item()
    assert logits.grad is not None

    print("Loss:", loss.item())
    print("Loss function test: SUCCESS")
