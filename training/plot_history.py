from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

output_dir = Path("experiments/baseline_unet_v1")
history = pd.read_csv(output_dir / "history.csv")

best_epoch = int(history.loc[history["dice"].idxmax(), "epoch"])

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
    ax.axvline(best_epoch, color="gray", linestyle="--",
               label=f"Best Epoch: {best_epoch}")
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.2)
    ax.legend()

fig.suptitle("ThyroVision AI - Baseline U-Net", fontweight="bold")

plt.tight_layout()
plt.savefig(output_dir / "training_curves.png", dpi=300)
plt.close()

print("Training curves saved successfully.")