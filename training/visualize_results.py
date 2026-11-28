
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from models.baseline.unet import UNet
from data_engineering import get_dataloaders


RUN_NAME = "baseline_unet_v1"

CHECKPOINT_PATH = (
    Path("training/checkpoints")
    / RUN_NAME
    / "best_model.pth"
)

OUTPUT_DIR = Path("experiments") / RUN_NAME

NUM_SAMPLES = 6


def main():

    # Select the available computing device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load the best model checkpoint
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    # Reconstruct the original model architecture
    model = UNet(
        **checkpoint["model_config"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Device:", device)
    print("Best epoch:", checkpoint["epoch"])
    print("Validation Dice:", checkpoint["dice"])
    print("Validation IoU:", checkpoint["iou"])

    # Load the shared validation dataset
    loaders = get_dataloaders(
        batch_size=8,
        image_size=256
    )

    batch = next(iter(loaders["val"]))

    images = batch["image"].to(device)
    masks = batch["mask"]

    # Generate segmentation predictions
    with torch.inference_mode():
        logits = model(images)
        probabilities = torch.sigmoid(logits)
        predictions = (
            probabilities >= 0.5
        ).float().cpu()

    images = images.cpu()

    num_samples = min(NUM_SAMPLES, len(images))

    fig, axes = plt.subplots(
        num_samples,
        4,
        figsize=(14, num_samples * 3.2),
        squeeze=False
    )

    # Visualize original images and segmentation masks
    for i in range(num_samples):

        image = images[i].squeeze().numpy()

        # Normalize the image for display
        image = (
            image - image.min()
        ) / (
            image.max() - image.min() + 1e-8
        )

        target = masks[i].squeeze().numpy()
        prediction = predictions[i].squeeze().numpy()

        # Calculate the sample-level Dice score
        intersection = np.sum(target * prediction)

        dice = (
            2.0 * intersection + 1e-6
        ) / (
            target.sum() + prediction.sum() + 1e-6
        )

        axes[i, 0].imshow(image, cmap="gray")
        axes[i, 0].set_title("Original Ultrasound")

        axes[i, 1].imshow(
            target, cmap="gray", vmin=0, vmax=1
        )
        axes[i, 1].set_title("Ground Truth")

        axes[i, 2].imshow(
            prediction, cmap="gray", vmin=0, vmax=1
        )
        axes[i, 2].set_title(
            f"Prediction | Dice: {dice:.3f}"
        )

        # Overlay the predicted mask on the image
        axes[i, 3].imshow(image, cmap="gray")

        overlay = np.ma.masked_where(
            prediction == 0,
            prediction
        )

        axes[i, 3].imshow(
            overlay,
            cmap="spring",
            alpha=0.4,
            vmin=0,
            vmax=1
        )

        axes[i, 3].set_title("Segmentation Overlay")

        for ax in axes[i]:
            ax.axis("off")

    fig.suptitle(
        "ThyroVision AI | Baseline U-Net Results",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "segmentation_results.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Results saved to:", output_path)


if __name__ == "__main__":
    main()
