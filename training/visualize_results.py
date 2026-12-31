import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from models.baseline.unet import UNet
from models.advanced.attention_unet import AttentionUNet
from models.advanced.unet_plus_plus import UNetPlusPlus
from models.v2 import UNetV2SkipDecoder
from models.encoders import build_encoder_unet_from_config
from data_engineering import get_dataloaders


DEFAULT_TITLES = {
    "baseline_unet_v1": "Baseline U-Net",
    "attention_unet_v1": "Attention U-Net",
    "unet_plus_plus_v1": "U-Net++",
    "res_attention_unet_v1": "Residual Attention U-Net",
}


def build_model_from_config(model_config):
    """Reconstruct the saved segmentation architecture from checkpoint config."""
    cfg = dict(model_config)
    if cfg.get("model") == "unet_encoder":
        return build_encoder_unet_from_config(cfg)
    model_name = cfg.pop("model", "unet")
    decoder_type = cfg.pop("decoder_type", "transpose")
    skip_type = cfg.pop("skip_type", "none")

    if model_name == "unet":
        cfg.pop("use_residual", None)
        return UNet(**cfg)

    if model_name == "attention_unet":
        return AttentionUNet(**cfg)

    if model_name == "unet_plus_plus":
        return UNetPlusPlus(**cfg)

    if model_name == "unet_v2":
        cfg.pop("use_residual", None)
        return UNetV2SkipDecoder(
            in_channels=cfg.get("in_channels", 1),
            out_channels=cfg.get("out_channels", 1),
            features=cfg.get("features", (32, 64, 128, 256)),
            decoder_type=decoder_type,
            skip_type=skip_type,
        )

    raise ValueError(f"Unknown model in checkpoint: {model_name}")


def main(args):

    checkpoint_path = (
        Path("training/checkpoints")
        / args.run_name
        / "best_model.pth"
    )
    output_dir = Path("experiments") / args.run_name

    # Select the available computing device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load the best model checkpoint
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model_config = checkpoint["model_config"]

    if args.title:
        suptitle = f"ThyroVision AI | {args.title} Results"
    elif model_config.get("model") == "unet_v2":
        decoder_type = model_config.get("decoder_type", "transpose")
        skip_type = model_config.get("skip_type", "none")
        suptitle = f"ThyroVision AI | U-Net V2 ({decoder_type} + {skip_type})"
    elif model_config.get("model") == "unet_encoder":
        suptitle = (
            f"ThyroVision AI | U-Net {model_config['encoder_variant']} "
            f"({model_config['decoder_type']} + {model_config['skip_type']})"
        )
    else:
        title = DEFAULT_TITLES.get(args.run_name, args.run_name)
        suptitle = f"ThyroVision AI | {title} Results"

    # Reconstruct the original model architecture
    model = build_model_from_config(
        model_config
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Run:", args.run_name)
    print("Device:", device)
    print("Best epoch:", checkpoint["epoch"])
    print("Validation Dice:", f"{checkpoint['dice']:.4f}")
    print("Validation IoU:", f"{checkpoint['iou']:.4f}")

    # Load the shared validation dataset
    loaders = get_dataloaders(
        batch_size=max(8, args.num_samples),
        image_size=args.image_size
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

    num_samples = min(args.num_samples, len(images))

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
        suptitle,
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "segmentation_results.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Results saved to:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize segmentation predictions from best_model.pth."
    )
    parser.add_argument(
        "--run-name", type=str, default="baseline_unet_v1"
    )
    parser.add_argument(
        "--num-samples", type=int, default=6
    )
    parser.add_argument(
        "--image-size", type=int, default=256
    )
    parser.add_argument(
        "--title", type=str, default=None
    )
    args = parser.parse_args()
    main(args)