import argparse
import csv
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

from models.baseline.unet import UNet
from models.advanced.attention_unet import AttentionUNet
from models.advanced.unet_plus_plus import UNetPlusPlus
from models.v2 import UNetV2SkipDecoder
from models.encoders import ENCODERS, EncoderUNet
from training.losses import BCEDiceLoss
from training.validation import validate
from data_engineering import get_dataloaders
from data_engineering.split_dataset import load_split
from data_engineering.filters import FILTER_NAMES


DEFAULT_SPLIT_FILE = "data/splits/tn3k_split.json"
FREEZE_STRATEGIES = ("none", "frozen", "warmup")


def set_seed(seed=42, deterministic=False):
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        # warn_only: bilinear upsampling has no deterministic CUDA backward
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_augmentations(loader, seed):
    """Albumentations >= 2 has its own random generator that set_seed does not reach."""
    transform = getattr(loader.dataset, "transform", None)
    if hasattr(transform, "set_random_seed"):
        transform.set_random_seed(seed)


def build_model(
    model_name,
    use_residual=False,
    decoder_type="transpose",
    skip_type="none",
    encoder=None,
    encoder_variant=None,
    pretrained=True,
    encoder_weights_path=None,
    input_norm="encoder",
    data_mean=0.5,
    data_std=0.25
):
    """Instantiate the selected segmentation architecture."""

    if model_name != "unet_encoder" and (encoder or encoder_variant or encoder_weights_path):
        raise ValueError("Encoder options only apply to --model unet_encoder.")

    if model_name == "unet_encoder":
        if use_residual:
            raise ValueError("--use-residual is not supported by unet_encoder.")
        if not encoder:
            raise ValueError(f"--model unet_encoder needs --encoder {sorted(ENCODERS)}.")
        return EncoderUNet(
            encoder=encoder,
            encoder_variant=encoder_variant,
            pretrained=pretrained,
            weights_path=encoder_weights_path,
            decoder_type=decoder_type,
            skip_type=skip_type,
            input_norm=input_norm,
            data_mean=data_mean,
            data_std=data_std,
        )

    if model_name == "unet_v2":
        if use_residual:
            raise ValueError("--use-residual is not supported by unet_v2.")
    elif decoder_type != "transpose" or skip_type != "none":
        raise ValueError(
            "--decoder-type and --skip-type only apply to --model unet_v2 or unet_encoder."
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


def build_model_config(args, model=None):
    """Architecture settings stored in the checkpoint to rebuild the model."""

    if args.model == "unet_encoder":
        if model is None:
            raise ValueError("unet_encoder config is read from the model instance.")
        return model.model_config()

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
    """Train the model for one complete epoch (mixed precision on CUDA)."""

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
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda"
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


def validate_args(args):
    """Fail before any data is loaded when the options contradict each other."""

    if args.model == "unet_encoder":
        if not args.pretrained and args.freeze_strategy != "none":
            raise ValueError("Freezing a randomly initialised encoder is not meaningful.")
        if not args.pretrained and args.encoder_weights_path:
            raise ValueError("--encoder-weights-path needs --pretrained.")
        if args.freeze_strategy == "warmup" and not 0 < args.freeze_epochs < args.epochs:
            raise ValueError("--freeze-epochs must be between 1 and epochs - 1.")
    elif args.freeze_strategy != "none" or args.encoder_learning_rate is not None:
        raise ValueError("Freeze and encoder learning rate options need --model unet_encoder.")


def build_optimizer(model, args):
    """AdamW; the encoder gets its own group so it can be fine-tuned more slowly."""

    if args.model != "unet_encoder":
        return torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)

    encoder_lr = args.encoder_learning_rate or args.learning_rate
    # Frozen parameters have no gradient, so AdamW leaves them untouched (no weight decay).
    return torch.optim.AdamW(
        [
            {"params": list(model.decoder_parameters()), "lr": args.learning_rate, "name": "decoder"},
            {"params": list(model.encoder_parameters()), "lr": encoder_lr, "name": "encoder"},
        ],
        weight_decay=1e-4
    )


def apply_freeze_strategy(model, args, epoch):
    """Set the encoder state for this epoch and return True when it is frozen."""

    if args.model != "unet_encoder":
        return False

    frozen = args.freeze_strategy == "frozen" or (
        args.freeze_strategy == "warmup" and epoch <= args.freeze_epochs
    )
    if frozen:
        model.freeze_encoder()
    else:
        model.unfreeze_encoder()
    return frozen


def environment_info(device):
    info = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": str(torch.__version__),  # TorchVersion would break weights_only loading
        "device": device.type,
    }
    try:
        import timm
        info["timm"] = timm.__version__
    except ImportError:
        pass
    try:
        import albumentations
        info["albumentations"] = albumentations.__version__
    except ImportError:
        pass
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = str(torch.version.cuda)
        info["cudnn"] = torch.backends.cudnn.version()
    return info


def main(args):

    validate_args(args)

    # Initialize random seeds
    set_seed(args.seed, args.deterministic)

    # Require a CUDA-compatible GPU unless CPU was requested explicitly
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check the PyTorch installation."
        )

    device = torch.device(args.device)
    use_cuda = device.type == "cuda"

    # Display hardware information
    print("=" * 55)
    print(f"ThyroVision AI - Training ({args.model})")
    print("=" * 55)
    print("GPU:", torch.cuda.get_device_name(0) if use_cuda else "none (CPU, FP32)")
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Model:", args.model)
    print("Residual Blocks:", args.use_residual)
    if args.model in ("unet_v2", "unet_encoder"):
        print("Decoder Type:", args.decoder_type)
        print("Skip Type:", args.skip_type)
    if args.model == "unet_encoder":
        print("Encoder:", args.encoder, args.encoder_variant or "")
        print("Pretrained:", args.pretrained)
        print("Freeze Strategy:", args.freeze_strategy)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Image size:", args.image_size)

    # Load the shared TN3K dataset pipeline
    loaders = get_dataloaders(
        root=args.data_root,
        split_file=args.split_file,
        batch_size=args.batch_size,
        image_size=args.image_size,
        seed=args.seed,
        image_filter=args.image_filter,
        num_workers=args.num_workers
    )

    train_loader = loaders["train"]
    val_loader = loaders["val"]
    seed_augmentations(train_loader, args.seed)

    # Initialize the selected segmentation model
    model_options = {}
    if args.model == "unet_encoder":
        stats = load_split(args.split_file)["stats"]
        model_options = {
            "encoder": args.encoder,
            "encoder_variant": args.encoder_variant,
            "pretrained": args.pretrained,
            "encoder_weights_path": args.encoder_weights_path,
            "input_norm": args.input_norm,
            "data_mean": stats["mean"],
            "data_std": stats["std"],
        }
    elif args.encoder or args.encoder_variant or args.encoder_weights_path:
        raise ValueError("Encoder options only apply to --model unet_encoder.")

    model = build_model(
        args.model,
        use_residual=args.use_residual,
        decoder_type=args.decoder_type,
        skip_type=args.skip_type,
        **model_options
    ).to(device)

    # Initialize the combined segmentation loss
    criterion = BCEDiceLoss(
        bce_weight=0.5,
        dice_weight=0.5
    )

    # Initialize the optimizer
    optimizer = build_optimizer(model, args)

    # Initialize mixed precision gradient scaling
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    # Create separate directories for each experiment
    checkpoint_dir = (
        Path(args.checkpoint_root) / args.run_name
    )

    experiment_dir = (
        Path(args.experiment_root) / args.run_name
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    experiment_dir.mkdir(parents=True, exist_ok=True)

    history_path = experiment_dir / "history.csv"

    best_dice = -1.0
    best_epoch = 0

    # Record everything needed to repeat this run
    split_sha256 = hashlib.sha256(Path(args.split_file).read_bytes()).hexdigest()
    environment = environment_info(device)
    run_config = {
        "training_config": vars(args),
        "model_config": build_model_config(args, model),
        "environment": environment,
        "split_sha256": split_sha256,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    (experiment_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )

    board = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        board = SummaryWriter(str(experiment_dir / "tensorboard"))
        board.add_text("run_config", "    " + json.dumps(run_config, indent=2).replace("\n", "\n    "))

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

        frozen = apply_freeze_strategy(model, args, epoch)
        if args.model == "unet_encoder":
            print("Encoder:", "frozen" if frozen else "trainable")
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)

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

        if board:
            board.add_scalar("loss/train", train_loss, epoch)
            board.add_scalar("loss/val", metrics["loss"], epoch)
            board.add_scalar("val/dice", metrics["dice"], epoch)
            board.add_scalar("val/iou", metrics["iou"], epoch)
            board.add_scalar("time/epoch_seconds", epoch_seconds, epoch)
            for index, group in enumerate(optimizer.param_groups):
                board.add_scalar(f"lr/{group.get('name', index)}", group["lr"], epoch)
            board.add_scalar("encoder/frozen", int(frozen), epoch)
            if use_cuda:
                board.add_scalar(
                    "memory/train_peak_mb",
                    torch.cuda.max_memory_allocated(device) / 1024**2,
                    epoch
                )
            board.flush()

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
            "model_config": build_model_config(args, model),
            "training_config": vars(args),
            "environment": environment,
            "split_sha256": split_sha256
        }

        # Save the latest checkpoint
        torch.save(
            checkpoint,
            checkpoint_dir / "last_model.pth"
        )

        # Save the best model based on validation Dice
        if metrics["dice"] > best_dice:

            best_dice = metrics["dice"]
            best_epoch = epoch

            torch.save(
                checkpoint,
                checkpoint_dir / "best_model.pth"
            )

            print("Best model saved.")

    total_time = (time.time() - training_start) / 60

    if board:
        board.close()
    print(f"Best Epoch: {best_epoch}")

    # Display the final training summary
    print("\n" + "=" * 55)
    print("Training completed successfully.")
    print(f"Best Dice Score: {best_dice:.4f}")
    print(f"Total Training Time: {total_time:.2f} minutes")
    print(f"Checkpoints: {checkpoint_dir}")
    print(f"Training History: {history_path}")
    print("=" * 55)


def parse_args(argv=None):

    parser = argparse.ArgumentParser(
        description="Train ThyroVision segmentation models."
    )

    parser.add_argument(
        "--model",
        type=str,
        default="unet",
        choices=["unet", "attention_unet", "unet_plus_plus", "unet_v2", "unet_encoder"]
    )
    parser.add_argument("--encoder", choices=sorted(ENCODERS))
    parser.add_argument("--encoder-variant", help="timm variant, e.g. mobilenetv4_conv_medium")
    parser.add_argument(
        "--pretrained", action=argparse.BooleanOptionalAction, default=True,
        help="ImageNet weights for unet_encoder (--no-pretrained for random)"
    )
    parser.add_argument("--encoder-weights-path", help="local pretrained file for offline use")
    parser.add_argument("--input-norm", choices=["encoder", "dataset"], default="encoder")
    parser.add_argument("--freeze-strategy", choices=FREEZE_STRATEGIES, default="none")
    parser.add_argument("--freeze-epochs", type=int, default=5)
    parser.add_argument("--encoder-learning-rate", type=float)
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
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--data-root", default="data/raw/tn3k")
    parser.add_argument("--split-file", default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--checkpoint-root", default="training/checkpoints")
    parser.add_argument("--experiment-root", default="experiments")
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True)

    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())