
import os
from pathlib import Path

from computer_vision.pipeline import Analyzer, decode_image


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = Path(
    os.getenv(
        "THYROVISION_CHECKPOINT",
        str(
            PROJECT_ROOT
            / "training"
            / "checkpoints"
            / "baseline_unet_v1"
            / "best_model.pth"
        ),
    )
)


class ModelUnavailableError(Exception):
    """Raised when trained model weights are unavailable."""


class InferenceService:
    def __init__(self):
        self.analyzer = None

    @property
    def is_model_ready(self):
        return self.analyzer is not None

    def load_model(self):
        if not CHECKPOINT_PATH.is_file():
            raise ModelUnavailableError(
                f"Trained model checkpoint not found: {CHECKPOINT_PATH}"
            )

        try:
            self.analyzer = Analyzer.load(
                segmentation_checkpoint=str(CHECKPOINT_PATH)
            )
        except Exception as exc:
            raise ModelUnavailableError(
                f"Could not load the trained model: {exc}"
            ) from exc

    def analyze_image(self, image_bytes: bytes):
        if not image_bytes:
            raise ValueError("Image is empty.")

        if self.analyzer is None:
            self.load_model()

        image = decode_image(image_bytes)
        return self.analyzer.analyze(image)


inference_service = InferenceService()