import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch

from models.baseline.unet import UNet
from models.advanced.attention_unet import AttentionUNet
from models.advanced.unet_plus_plus import UNetPlusPlus
from models.v2 import UNetV2SkipDecoder
from training.losses import BCEDiceLoss
from training.validation import validate
from data_engineering import get_dataloaders
from data_engineering.filters import FILTER_NAMES


def set_seed(seed=42):
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(
    model_name,
    use_residual=False,
    decoder_type="transpose",
    skip_type="none"
):
    """Instantiate the selected segmentation architecture."""

    if model_name == "unet_v2":
        if use_residual:
            raise ValueError("--use-residual is not supported by unet_v2.")
    elif decoder_type != "transpose" or skip_type != "none":
        raise ValueError(
            "--decoder-type and --skip-type only apply to --model unet_v2."
        )

    if model_name == "unet":
        return UNet(
            in_channels=1,
            out_channels=1,
            features=(32, 64, 128, 256)
        )

    if model_name == "attention_unet":
        return AttentionUNet(
            in_channels=1,
            out_channels=1,
            features=(32, 64, 128, 256),
            use_residual=use_residual
        )

    if model_name == "unet_plus_plus":
        return UNetPlusPlus(
            in_channels=1,
            out_channels=1,
            features=(32, 64, 128, 256),
            use_residual=use_residual
        )

    if model_name == "unet_v2":
        return UNetV2SkipDecoder(
            in_channels=1,
            out_channels=1,
            decoder_type=decoder_type,
            skip_type=skip_type
        )

    raise ValueError(f"Unknown model: {model_name}")


def build_model_config(args):
    """Architecture settings stored in the checkpoint to rebuild the model."""

    config = {
        "model": args.model,
        "use_residual": args.use_residual,
        "in_channels": 1,
        "out_channels": 1,
        "features": (32, 64, 128, 256)
    }

    if args.model == "unet_v2":
        config["decoder_type"] = args.decoder_type
        config["skip_type"] = args.skip_type

    return config


def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    scaler,
    device
):
    """Train the model for one complete epoch."""

    model.train()

    total_loss = 0.0
    total_samples = 0

    for step, batch in enumerate(dataloader, start=1):

        # Move the training batch to the GPU
        images = batch["image"].to(device)
        masks = batch["mask"].to(device).float()

        # Clear gradients from the previous iteration
        optimizer.zero_grad(set_to_none=True)

        # Perform mixed precision forward propagation
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):
            logits = model(images)
            loss = criterion(logits, masks)

        # Calculate gradients and update model weights
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        # Display training progress
        if step % 20 == 0 or step == len(dataloader):
            print(
                f"  Batch {step}/{len(dataloader)} "
                f"| Loss: {loss.item():.4f}",
                flush=True
            )

    if total_samples == 0:
        raise ValueError("Training dataset is empty.")

    return total_loss / total_samples


def main(args):

    # Initialize random seeds
    set_seed(args.seed)

    # Require a CUDA-compatible GPU
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check the PyTorch installation."
        )

    device = torch.device("cuda")

    # Display hardware information
    print("=" * 55)
    print(f"ThyroVision AI - Training ({args.model})")
    print("=" * 55)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Model:", args.model)
    print("Residual Blocks:", args.use_residual)
    if args.model == "unet_v2":
        print("Decoder Type:", args.decoder_type)
        print("Skip Type:", args.skip_type)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Image size:", args.image_size)

    # Load the shared TN3K dataset pipeline
    loaders = get_dataloaders(
        batch_size=args.batch_size,
        image_size=args.image_size,
        seed=args.seed,
        image_filter=args.image_filter
    )

    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # Initialize the selected segmentation model
    model = build_model(
        args.model,
        use_residual=args.use_residual,
        decoder_type=args.decoder_type,
        skip_type=args.skip_type
    ).to(device)

    # Initialize the combined segmentation loss
    criterion = BCEDiceLoss(
        bce_weight=0.5,
        dice_weight=0.5
    )

    # Initialize the optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4
    )

    # Initialize mixed precision gradient scaling
    scaler = torch.amp.GradScaler("cuda")

    # Create separate directories for each experiment
    checkpoint_dir = (
        Path("training/checkpoints") / args.run_name
    )

    experiment_dir = (
        Path("experiments") / args.run_name
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    experiment_dir.mkdir(parents=True, exist_ok=True)

    history_path = experiment_dir / "history.csv"

    best_dice = -1.0

    # Initialize the training history file
    with open(history_path, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "train_loss",
            "val_loss",
            "dice",
            "iou",
            "epoch_seconds"
        ])

    training_start = time.time()

    # Execute the training loop
    for epoch in range(1, args.epochs + 1):

        epoch_start = time.time()

        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 55)

        # Train the model
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device
        )

        # Evaluate the model without updating weights
        metrics = validate(
            model,
            val_loader,
            criterion,
            device
        )

        epoch_seconds = time.time() - epoch_start

        # Display epoch results
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Loss: {metrics['loss']:.4f}")
        print(f"Dice Score: {metrics['dice']:.4f}")
        print(f"IoU Score: {metrics['iou']:.4f}")
        print(f"Epoch Time: {epoch_seconds:.2f}s")

        # Save training history
        with open(history_path, "a", newline="") as file:
            writer = csv.writer(file)

            writer.writerow([
                epoch,
                train_loss,
                metrics["loss"],
                metrics["dice"],
                metrics["iou"],
                epoch_seconds
            ])

        # Prepare the model checkpoint
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "dice": metrics["dice"],
            "iou": metrics["iou"],
            "train_loss": train_loss,
            "val_loss": metrics["loss"],
            "model_config": build_model_config(args),
            "training_config": vars(args)
        }

        # Save the latest checkpoint
        torch.save(
            checkpoint,
            checkpoint_dir / "last_model.pth"
        )

        # Save the best model based on validation Dice
        if metrics["dice"] > best_dice:

            best_dice = metrics["dice"]

            torch.save(
                checkpoint,
                checkpoint_dir / "best_model.pth"
            )

            print("Best model saved.")

    total_time = (time.time() - training_start) / 60

    # Display the final training summary
    print("\n" + "=" * 55)
    print("Training completed successfully.")
    print(f"Best Dice Score: {best_dice:.4f}")
    print(f"Total Training Time: {total_time:.2f} minutes")
    print(f"Checkpoints: {checkpoint_dir}")
    print(f"Training History: {history_path}")
    print("=" * 55)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train ThyroVision segmentation models."
    )

    parser.add_argument(
        "--model",
        type=str,
        default="unet",
        choices=["unet", "attention_unet", "unet_plus_plus", "unet_v2"]
    )
    parser.add_argument("--use-residual", action="store_true")
    parser.add_argument(
        "--decoder-type",
        type=str,
        default="transpose",
        choices=["transpose", "bilinear"]
    )
    parser.add_argument(
        "--skip-type",
        type=str,
        default="none",
        choices=["none", "se", "cbam"]
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument(
        "--learning-rate", type=float, default=1e-4
    )
    parser.add_argument(
        "--run-name", type=str, default="baseline_unet"
    )

    parser.add_argument("--image-filter", choices=FILTER_NAMES, default="none")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    main(args)