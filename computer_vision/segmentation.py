"""Run a trained segmentation checkpoint on one original-size ultrasound image.

Returns the predicted mask at the ORIGINAL image size, ready for contours and
measurements. Reads checkpoints saved by training/train.py:
    Task 02: model_config = {in_channels, out_channels, features}            -> U-Net
    Task 03: model_config = {model, use_residual, in_channels, ...}         -> any of the 3
    V2:      model_config = {model: unet_v2, decoder_type, skip_type, ...}  -> U-Net V2
    V2:      model_config = {model: unet_encoder, encoder, ...}             -> pretrained-encoder U-Net

Usage:
    python -m computer_vision.segmentation --checkpoint training/checkpoints/best_model.pth \
        --image data/raw/tn3k/trainval-image/0002.jpg --ref data/raw/tn3k/trainval-mask/0002.jpg \
        --out experiments/overlays/0002.png
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from data_engineering.augmentation import build_transforms, restore_mask
from data_engineering.filters import apply_filter
from data_engineering.preprocessing import read_image, read_mask
from data_engineering.split_dataset import load_split

DEFAULT_SPLIT_FILE = "data/splits/tn3k_split.json"


@dataclass
class Segmenter:
    """A loaded model plus the exact pre-processing it was trained with."""

    model: torch.nn.Module
    device: torch.device
    image_size: int
    resize_mode: str
    mean: float
    std: float
    name: str
    image_filter: str = "none"

    def predict_proba(self, image: np.ndarray) -> np.ndarray:
        """uint8 grayscale (H, W) -> nodule probability (H, W) float32 at original size."""
        tf = build_transforms(
            train=False, image_size=self.image_size, mean=self.mean, std=self.std,
            resize_mode=self.resize_mode,
        )
        x = torch.from_numpy(tf(image=apply_filter(image, self.image_filter))["image"]).float()[None, None].to(self.device)
        with torch.inference_mode():
            prob = torch.sigmoid(self.model(x))[0, 0].float().cpu().numpy()
        # restore_mask works on uint8; keep 0..255 precision for the probabilities
        prob_u8 = restore_mask((prob * 255).round().astype(np.uint8), image.shape[:2], self.resize_mode)
        return prob_u8.astype(np.float32) / 255.0

    def predict(self, image: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """uint8 grayscale (H, W) -> binary mask {0,1} (H, W) at original size."""
        return (self.predict_proba(image) > threshold).astype(np.uint8)


def build_model(config: dict) -> tuple[torch.nn.Module, str]:
    """Rebuild the architecture stored in a checkpoint's model_config."""
    cfg = dict(config)
    if cfg.get("model") == "unet_encoder":
        from models.encoders import build_encoder_unet_from_config

        return (
            build_encoder_unet_from_config(cfg),
            f"unet_{cfg['encoder_variant']}_{cfg['decoder_type']}_{cfg['skip_type']}",
        )
    name = cfg.pop("model", "unet")  # Task 02 checkpoints have no name: plain U-Net
    use_residual = cfg.pop("use_residual", False)
    # Only U-Net V2 uses these. Some checkpoints store them for other models too.
    decoder_type = cfg.pop("decoder_type", "transpose")
    skip_type = cfg.pop("skip_type", "none")
    if name == "unet":
        from models.baseline.unet import UNet

        return UNet(**cfg), name
    if name == "attention_unet":
        from models.advanced.attention_unet import AttentionUNet

        return AttentionUNet(**cfg, use_residual=use_residual), name + ("_res" if use_residual else "")
    if name == "unet_plus_plus":
        from models.advanced.unet_plus_plus import UNetPlusPlus

        return UNetPlusPlus(**cfg, use_residual=use_residual), name + ("_res" if use_residual else "")
    if name == "unet_v2":
        from models.v2 import UNetV2SkipDecoder

        model = UNetV2SkipDecoder(**cfg, decoder_type=decoder_type, skip_type=skip_type)
        return model, f"{name}_{decoder_type}_{skip_type}"
    raise ValueError(f"Unknown model in checkpoint: {name!r}")


def load_segmenter(
    checkpoint: str | Path,
    device: str | torch.device | None = None,
    split_file: str | Path = DEFAULT_SPLIT_FILE,
    resize_mode: str | None = None,
) -> Segmenter:
    """Load a checkpoint. mean/std come from the shared split (the training statistics)."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model, name = build_model(ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    train_cfg = ckpt.get("training_config", {})
    stats = load_split(split_file)["stats"]
    return Segmenter(
        model=model,
        device=device,
        image_size=int(train_cfg.get("image_size", 256)),
        resize_mode=resize_mode or train_cfg.get("resize_mode", "resize"),
        mean=float(stats["mean"]),
        std=float(stats["std"]),
        name=name,
        image_filter=train_cfg.get("image_filter", "none"),
    )


def main() -> None:
    from .mask_overlay import overlay_mask, save_image

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--ref", help="optional reference mask (drawn in yellow)")
    p.add_argument("--out", default="experiments/overlays/overlay.png")
    p.add_argument("--split-file", default=DEFAULT_SPLIT_FILE)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    seg = load_segmenter(args.checkpoint, args.device, args.split_file)
    image = read_image(args.image)
    pred = seg.predict(image, args.threshold)
    ref = read_mask(args.ref) if args.ref else None
    out = save_image(args.out, overlay_mask(image, pred, ref))
    print(f"{seg.name}: saved overlay to {out}")


if __name__ == "__main__":
    main()
