import torch
from torch.utils.data import DataLoader

from data_engineering.dataset import get_datasets
from models.advanced.attention_unet import AttentionUNet
from evaluation.metrics import dice_score, iou_score


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    datasets = get_datasets(
        root="data/raw/tn3k",
        split_file="data/splits/tn3k_split.json",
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

    checkpoint_path = "training/checkpoints/attention_unet_best.pth"

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model_config = checkpoint["model_config"]

    model = AttentionUNet(
        in_channels=model_config["in_channels"],
        out_channels=model_config["out_channels"],
        features=tuple(model_config["features"]),
        use_residual=model_config["use_residual"],
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    total_dice = 0.0
    total_iou = 0.0
    num_samples = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader, start=1):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            logits = model(images)

            batch_size = images.size(0)

            for i in range(batch_size):
                dice = dice_score(
                    logits[i:i + 1],
                    masks[i:i + 1],
                )

                iou = iou_score(
                    logits[i:i + 1],
                    masks[i:i + 1],
                )

                total_dice += dice
                total_iou += iou
                num_samples += 1

            if batch_idx % 10 == 0:
                print(f"Processed: {num_samples}/{len(datasets['test'])}")

    mean_dice = total_dice / num_samples
    mean_iou = total_iou / num_samples

    print()
    print("=== Attention U-Net Test Results ===")
    print(f"Samples: {num_samples}")
    print(f"Dice:    {mean_dice:.6f}")
    print(f"IoU:     {mean_iou:.6f}")


if __name__ == "__main__":
    main()
