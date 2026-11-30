
"""Per-image error analysis for all trained TN3K segmentation models."""

import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data_engineering.dataset import get_datasets
from models.baseline.unet import UNet
from models.advanced.attention_unet import AttentionUNet
from models.advanced.unet_plus_plus import UNetPlusPlus


ROOT = Path("data/raw/tn3k")
SPLIT_FILE = Path("data/splits/tn3k_split.json")
CHECKPOINT_DIR = Path("training/checkpoints")
OUTPUT_DIR = Path("evaluation/results")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELS = {
    "Baseline U-Net": (
        UNet(in_channels=1, out_channels=1, features=(32, 64, 128, 256)),
        CHECKPOINT_DIR / "best_model.pth",
    ),
    "Attention U-Net": (
        AttentionUNet(
            in_channels=1,
            out_channels=1,
            features=(32, 64, 128, 256),
            use_residual=False,
        ),
        CHECKPOINT_DIR / "attention_unet_best.pth",
    ),
    "Residual Attention U-Net": (
        AttentionUNet(
            in_channels=1,
            out_channels=1,
            features=(32, 64, 128, 256),
            use_residual=True,
        ),
        CHECKPOINT_DIR / "res_attention_unet_best.pth",
    ),
    "U-Net++": (
        UNetPlusPlus(
            in_channels=1,
            out_channels=1,
            features=(32, 64, 128, 256),
            use_residual=False,
        ),
        CHECKPOINT_DIR / "unet_plus_plus_best.pth",
    ),
}


def load_checkpoint(model, checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model


def analyze_model(model_name, model, loader):
    results = []

    model.eval()

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(DEVICE)
            masks = batch["mask"].to(DEVICE)
            image_ids = batch["id"]

            logits = model(images)
            predictions = (torch.sigmoid(logits) >= 0.5).float()
            targets = (masks > 0.5).float()

            for i in range(images.size(0)):
                pred = predictions[i]
                target = targets[i]

                intersection = (pred * target).sum().item()
                pred_pixels = pred.sum().item()
                target_pixels = target.sum().item()
                union = pred_pixels + target_pixels - intersection

                dice = (
                    (2 * intersection) / (pred_pixels + target_pixels)
                    if pred_pixels + target_pixels > 0
                    else 1.0
                )

                iou = (
                    intersection / union
                    if union > 0
                    else 1.0
                )

                results.append({
                    "model": model_name,
                    "image_id": str(image_ids[i]),
                    "dice": dice,
                    "iou": iou,
                    "predicted_pixels": int(pred_pixels),
                    "ground_truth_pixels": int(target_pixels),
                })

    return results


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    datasets = get_datasets(
        root=ROOT,
        split_file=SPLIT_FILE,
        image_size=256,
        in_channels=1,
        resize_mode="resize",
        augment=False,
    )

    test_loader = DataLoader(
        datasets["test"],
        batch_size=8,
        shuffle=False,
        num_workers=0,
    )

    all_results = []

    print(f"Device: {DEVICE}")
    print(f"Test samples: {len(datasets['test'])}")

    for model_name, (model, checkpoint_path) in MODELS.items():
        print(f"\nAnalyzing: {model_name}")

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        model = load_checkpoint(model, checkpoint_path)

        results = analyze_model(model_name, model, test_loader)
        all_results.extend(results)

        mean_dice = sum(r["dice"] for r in results) / len(results)
        mean_iou = sum(r["iou"] for r in results) / len(results)

        print(f"Samples: {len(results)}")
        print(f"Mean Dice: {mean_dice:.6f}")
        print(f"Mean IoU: {mean_iou:.6f}")

        worst = sorted(results, key=lambda r: r["dice"])[:5]

        print("5 worst cases:")
        for item in worst:
            print(
                f"  {item['image_id']}: "
                f"Dice={item['dice']:.4f}, "
                f"IoU={item['iou']:.4f}"
            )

        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    output_file = OUTPUT_DIR / "error_analysis.csv"

    fieldnames = [
        "model",
        "image_id",
        "dice",
        "iou",
        "predicted_pixels",
        "ground_truth_pixels",
    ]

    with output_file.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    print("\nError analysis completed.")
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()
