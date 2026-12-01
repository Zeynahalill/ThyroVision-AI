import os
from pathlib import Path

from computer_vision.pipeline import Analyzer, decode_image


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINTS = {
    "baseline_unet_v1": (
        PROJECT_ROOT / "training/checkpoints/baseline_unet_v1/best_model.pth"
    ),
    "attention_unet_v1": (
        PROJECT_ROOT / "training/checkpoints/attention_unet_v1/best_model.pth"
    ),
    "res_attention_unet_v1": (
        PROJECT_ROOT / "training/checkpoints/res_attention_unet_v1/best_model.pth"
    ),
    "unet_plus_plus_v1": (
        PROJECT_ROOT / "training/checkpoints/unet_plus_plus_v1/best_model.pth"
    ),
}

# Keep support for a custom Baseline checkpoint path.
CHECKPOINTS["baseline_unet_v1"] = Path(
    os.getenv(
        "THYROVISION_CHECKPOINT",
        str(CHECKPOINTS["baseline_unet_v1"]),
    )
)


class ModelUnavailableError(Exception):
    """Raised when trained model weights are unavailable."""


class InferenceService:
    def __init__(self):
        # Store one loaded Analyzer for each model.
        self.analyzers = {}

    def load_model(self, model_name: str):
        if model_name not in CHECKPOINTS:
            raise ValueError(f"Unsupported segmentation model: {model_name}")

        checkpoint_path = CHECKPOINTS[model_name]

        if not checkpoint_path.is_file():
            raise ModelUnavailableError(
                f"Checkpoint not found for {model_name}: {checkpoint_path}"
            )

        try:
            analyzer = Analyzer.load(
                segmentation_checkpoint=str(checkpoint_path)
            )
            self.analyzers[model_name] = analyzer

        except Exception as exc:
            raise ModelUnavailableError(
                f"Could not load {model_name}: {exc}"
            ) from exc

    def analyze_image(self, image_bytes: bytes, model_name: str):
        if not image_bytes:
            raise ValueError("Image is empty.")

        if model_name not in CHECKPOINTS:
            raise ValueError(f"Unsupported segmentation model: {model_name}")

        if model_name not in self.analyzers:
            self.load_model(model_name)

        image = decode_image(image_bytes)
        return self.analyzers[model_name].analyze(image)


inference_service = InferenceService()
