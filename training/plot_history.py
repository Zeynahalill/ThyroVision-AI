import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_TITLES = {
    "baseline_unet_v1": "Baseline U-Net",
    "attention_unet_v1": "Attention U-Net",
    "unet_plus_plus_v1": "U-Net++",
    "res_attention_unet_v1": "Residual Attention U-Net",
}


def main(args):
    output_dir = Path("experiments") / args.run_name
    history = pd.read_csv(output_dir / "history.csv")

    best_epoch = int(history.loc[history["dice"].idxmax(), "epoch"])
    title = args.title or DEFAULT_TITLES.get(args.run_name, args.run_name)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot training and validation losses
    axes[0].plot(history["epoch"], history["train_loss"], label="Training Loss")
    axes[0].plot(history["epoch"], history["val_loss"], label="Validation Loss")
    axes[0].set_title("Training and Validation Loss")

    # Plot segmentation performance
    axes[1].plot(history["epoch"], history["dice"], label="Dice Score")
    axes[1].plot(history["epoch"], history["iou"], label="IoU Score")
    axes[1].set_title("Segmentation Performance")

    for ax in axes:
        ax.axvline(
            best_epoch,
            color="gray",
            linestyle="--",
            label=f"Best Epoch: {best_epoch}",
        )
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.2)
        ax.legend()

    fig.suptitle(f"ThyroVision AI - {title}", fontweight="bold")

    plt.tight_layout()
    save_path = output_dir / "training_curves.png"
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Training curves saved successfully: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot training curves from history.csv."
    )
    parser.add_argument(
        "--run-name", type=str, default="baseline_unet_v1"
    )
    parser.add_argument(
        "--title", type=str, default=None
    )
    args = parser.parse_args()
    main(args)