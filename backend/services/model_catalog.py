

from pathlib import Path

import torch

from computer_vision.segmentation import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]


MODEL_CATALOG = {
    "baseline_unet_v1": {
        "name": "Baseline U-Net",
        "architecture": "U-Net",
        "algorithm": "CNN-based Semantic Segmentation",
        "description": (
            "A convolutional encoder-decoder architecture "
            "with direct skip connections."
        ),
        "components": [
            "Encoder",
            "Bottleneck",
            "Decoder",
            "Direct Skip Connections",
            "Final Convolution",
        ],
        "checkpoint": "training/checkpoints/baseline_unet_v1/best_model.pth",
    },
    "attention_unet_v1": {
        "name": "Attention U-Net",
        "architecture": "Attention U-Net",
        "algorithm": "Attention-based CNN Segmentation",
        "description": (
            "U-Net architecture enhanced with Attention Gates "
            "to filter skip-connection features."
        ),
        "components": [
            "Encoder",
            "Bottleneck",
            "Attention Gates",
            "Decoder",
            "Final Convolution",
        ],
        "checkpoint": "training/checkpoints/attention_unet_v1/best_model.pth",
    },
    "res_attention_unet_v1": {
        "name": "Residual Attention U-Net",
        "architecture": "Residual Attention U-Net",
        "algorithm": "Residual Attention CNN Segmentation",
        "description": (
            "Attention U-Net with residual shortcuts inside "
            "its convolutional blocks."
        ),
        "components": [
            "Encoder",
            "Residual ConvBlocks",
            "Bottleneck",
            "Attention Gates",
            "Decoder",
            "Final Convolution",
        ],
        "checkpoint": "training/checkpoints/res_attention_unet_v1/best_model.pth",
    },
    "unet_plus_plus_v1": {
        "name": "U-Net++",
        "architecture": "Nested U-Net",
        "algorithm": "Nested CNN Semantic Segmentation",
        "description": (
            "A nested encoder-decoder architecture using "
            "dense skip pathways."
        ),
        "components": [
            "Encoder",
            "Bottleneck",
            "Nested Decoder Nodes",
            "Dense Skip Pathways",
            "Final Convolution",
        ],
        "checkpoint": "training/checkpoints/unet_plus_plus_v1/best_model.pth",
    },
}


class ModelCatalogError(Exception):
    pass


def get_architecture_details(config: dict) -> dict:
    model_type = config.get("model", "unet")
    use_residual = config.get("use_residual", False)

    if model_type == "unet":
        return {
            "block_type": "DoubleConv",
            "skip_connection": "Direct Skip Connections",
            "upsampling": "ConvTranspose2d",
            "attention": False,
            "residual": False,
            "final_layer": "1x1 Conv2d",
        }

    if model_type == "attention_unet":
        return {
            "block_type": "ConvBlock",
            "skip_connection": "Attention-Gated Skip Connections",
            "upsampling": "ConvTranspose2d",
            "attention": True,
            "residual": use_residual,
            "final_layer": "1x1 Conv2d",
        }

    if model_type == "unet_plus_plus":
        return {
            "block_type": "ConvBlock",
            "skip_connection": "Dense Nested Skip Pathways",
            "upsampling": "Bilinear Interpolation",
            "attention": False,
            "residual": use_residual,
            "final_layer": "1x1 Conv2d",
        }

    raise ValueError(
        f"Architecture details not defined for model: {model_type}"
    )


def get_model_catalog():
    models = []

    for model_id, metadata in MODEL_CATALOG.items():
        checkpoint_path = PROJECT_ROOT / metadata["checkpoint"]

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )

            config = dict(checkpoint["model_config"])

            # Build the actual model from checkpoint configuration.
            model, _ = build_model(config)

            total_parameters = sum(
                parameter.numel()
                for parameter in model.parameters()
            )

            train_config = checkpoint.get("training_config", {})

            model_config = {
                "model": config.get("model", "unet"),
                "use_residual": config.get("use_residual", False),
                "in_channels": config.get("in_channels", 1),
                "out_channels": config.get("out_channels", 1),
                "features": list(
                    config.get("features", (32, 64, 128, 256))
                ),
            }

            architecture_details = get_architecture_details(config)

            models.append({
                "id": model_id,
                "name": metadata["name"],
                "architecture": metadata["architecture"],
                "algorithm": metadata["algorithm"],
                "description": metadata["description"],
                "components": metadata["components"],
                "architecture_details": architecture_details,
                "model_config": model_config,
                "training_config": {
                    "epochs": train_config.get("epochs"),
                    "batch_size": train_config.get("batch_size"),
                    "image_size": train_config.get("image_size"),
                    "learning_rate": train_config.get("learning_rate"),
                },
                "parameters": total_parameters,
                "metrics": {
                    "best_epoch": checkpoint.get("epoch"),
                    "dice": checkpoint.get("dice"),
                    "iou": checkpoint.get("iou"),
                    "val_loss": checkpoint.get("val_loss"),
                },
                "checkpoint_available": True,
            })

        except FileNotFoundError:
            raise

        except Exception as exc:
            raise ModelCatalogError(
                f"Could not read model checkpoint: {model_id}"
            ) from exc

    return models

