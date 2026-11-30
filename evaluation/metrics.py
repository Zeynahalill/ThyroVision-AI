import torch


def dice_score(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-7,
) -> float:
    """Compute Dice score for binary segmentation."""
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()

    targets = (targets > 0.5).float()

    intersection = (preds * targets).sum()
    denominator = preds.sum() + targets.sum()

    dice = (2.0 * intersection + eps) / (denominator + eps)

    return float(dice)


def iou_score(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-7,
) -> float:
    """Compute IoU (Jaccard) score for binary segmentation."""
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()

    targets = (targets > 0.5).float()

    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum() - intersection

    iou = (intersection + eps) / (union + eps)

    return float(iou)