
import torch


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """Evaluate the model on the validation dataset."""

    # Disable training-specific behavior
    model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_samples = 0

    smooth = 1e-6

    for batch in dataloader:

        # Move images and masks to the selected device
        images = batch["image"].to(device)
        masks = batch["mask"].to(device).float()

        batch_size = images.size(0)

        # Generate segmentation logits
        logits = model(images)

        # Calculate validation loss
        loss = criterion(logits, masks)

        # Convert probabilities into binary predictions
        probabilities = torch.sigmoid(logits.float())
        predictions = (probabilities >= 0.5).float()

        # Flatten each image independently
        predictions = predictions.flatten(start_dim=1)
        targets = masks.flatten(start_dim=1)

        # Calculate intersection and union
        intersection = (predictions * targets).sum(dim=1)

        union = (
            predictions.sum(dim=1)
            + targets.sum(dim=1)
            - intersection
        )

        # Calculate Dice score
        dice = (
            2.0 * intersection + smooth
        ) / (
            predictions.sum(dim=1)
            + targets.sum(dim=1)
            + smooth
        )

        # Calculate Intersection over Union
        iou = (intersection + smooth) / (union + smooth)

        # Accumulate sample-level metrics
        total_loss += loss.item() * batch_size
        total_dice += dice.sum().item()
        total_iou += iou.sum().item()
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Validation dataset is empty.")

    return {
        "loss": total_loss / total_samples,
        "dice": total_dice / total_samples,
        "iou": total_iou / total_samples
    }
