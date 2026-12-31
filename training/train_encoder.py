"""Pilot/full training entry point for V2 Task 01 encoders."""
from __future__ import annotations

import argparse
import csv
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from data_engineering import get_dataloaders
from models.v2.encoder_unet import EncoderUNet
from training.losses import BCEDiceLoss
from training.validation import validate


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp, max_batches=None):
    model.train()
    total_loss = 0.0
    total_samples = 0
    for step, batch in enumerate(loader, start=1):
        if max_batches is not None and step > max_batches:
            break
        images = batch["image"].to(device)
        masks = batch["mask"].to(device).float()
        optimizer.zero_grad(set_to_none=True)
        context = torch.autocast("cuda", dtype=torch.float16) if amp else nullcontext()
        with context:
            loss = criterion(model(images), masks)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        size = images.size(0)
        total_loss += loss.item() * size
        total_samples += size
    return total_loss / max(total_samples, 1)


@torch.no_grad()
def validate_limited(model, loader, criterion, device, max_batches=None):
    model.eval()
    total_loss = total_dice = total_iou = total_samples = 0.0
    smooth = 1e-6
    for step, batch in enumerate(loader, start=1):
        if max_batches is not None and step > max_batches:
            break
        images = batch["image"].to(device)
        masks = batch["mask"].to(device).float()
        logits = model(images)
        loss = criterion(logits, masks)
        predictions = (torch.sigmoid(logits.float()) >= 0.5).float().flatten(start_dim=1)
        targets = masks.flatten(start_dim=1)
        intersection = (predictions * targets).sum(dim=1)
        prediction_sum = predictions.sum(dim=1)
        target_sum = targets.sum(dim=1)
        union = prediction_sum + target_sum - intersection
        dice = (2 * intersection + smooth) / (prediction_sum + target_sum + smooth)
        iou = (intersection + smooth) / (union + smooth)
        size = images.size(0)
        total_loss += loss.item() * size
        total_dice += dice.sum().item()
        total_iou += iou.sum().item()
        total_samples += size
    if total_samples == 0:
        raise ValueError("Validation dataset is empty.")
    return {"loss": total_loss / total_samples, "dice": total_dice / total_samples, "iou": total_iou / total_samples}


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    print(f"Device: {device}")
    print(f"Encoder: {args.encoder} | pretrained={args.pretrained}")

    loaders = get_dataloaders(batch_size=args.batch_size, image_size=args.image_size)
    model = EncoderUNet(args.encoder, pretrained=args.pretrained).to(device)
    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    checkpoint_dir = Path("training/checkpoints") / args.run_name
    experiment_dir = Path("experiments") / args.run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    history_path = experiment_dir / "history.csv"
    writer = SummaryWriter(log_dir=experiment_dir / "tensorboard")
    best_dice = -1.0

    with history_path.open("w", newline="") as file:
        csv.writer(file).writerow(
            ["epoch", "train_loss", "val_loss", "dice", "iou", "epoch_seconds"]
        )

    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_loss = train_one_epoch(
            model, loaders["train"], criterion, optimizer, scaler, device, amp,
            args.max_train_batches,
        )
        metrics = validate_limited(
            model, loaders["val"], criterion, device, args.max_val_batches
        )
        seconds = time.time() - started
        print(
            f"Epoch {epoch}/{args.epochs} | train={train_loss:.4f} "
            f"val={metrics['loss']:.4f} dice={metrics['dice']:.4f} "
            f"iou={metrics['iou']:.4f} time={seconds:.1f}s"
        )
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/validation", metrics["loss"], epoch)
        writer.add_scalar("Metrics/Dice", metrics["dice"], epoch)
        writer.add_scalar("Metrics/IoU", metrics["iou"], epoch)
        with history_path.open("a", newline="") as file:
            csv.writer(file).writerow(
                [epoch, train_loss, metrics["loss"], metrics["dice"], metrics["iou"], seconds]
            )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "dice": metrics["dice"],
            "iou": metrics["iou"],
            "val_loss": metrics["loss"],
            "model_config": {
                "model": "encoder_unet",
                "encoder_name": args.encoder,
                "out_channels": 1,
            },
            "training_config": vars(args),
        }
        torch.save(checkpoint, checkpoint_dir / "last_model.pth")
        if metrics["dice"] > best_dice:
            best_dice = metrics["dice"]
            torch.save(checkpoint, checkpoint_dir / "best_model.pth")

    writer.close()
    print(f"Best Dice: {best_dice:.4f}")
    print(f"Checkpoint: {checkpoint_dir / 'best_model.pth'}")
    print(f"TensorBoard: {experiment_dir / 'tensorboard'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["vgg19", "mobilenet_v2", "mobilenet_v3", "mobilenet_v4"], default="vgg19")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--run-name", default="v2_encoder_vgg19_pilot")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
