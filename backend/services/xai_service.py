
from __future__ import annotations

import base64
import threading

import cv2
import numpy as np
import torch

from backend.services.inference import CHECKPOINTS
from computer_vision.pipeline import decode_image, encode_png
from data_engineering.augmentation import build_transforms, restore_mask
from data_engineering.split_dataset import load_split
from evaluation.metrics import binarize
from evaluation.model_loader import load_model
from evaluation.xai import SegGradCAM, heatmap


SPLIT_FILE = "data/splits/tn3k_split.json"

MODEL_CONFIGS = {
    "baseline_unet_v1": ("unet", False),
    "attention_unet_v1": ("attention_unet", False),
    "res_attention_unet_v1": ("attention_unet", True),
    "unet_plus_plus_v1": ("unet_plus_plus", False),
}


class XAIServiceError(Exception):
    """Raised when Grad-CAM analysis fails."""


class XAIService:
    def __init__(self):
        self.models = {}
        self.lock = threading.RLock()

    def _load_model(self, model_name: str):
        if model_name not in MODEL_CONFIGS:
            raise ValueError(f"Unsupported model: {model_name}")

        if model_name in self.models:
            return self.models[model_name]

        checkpoint = CHECKPOINTS[model_name]

        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint}"
            )

        architecture, residual = MODEL_CONFIGS[model_name]

        model, info = load_model(
            checkpoint=checkpoint,
            device="cpu",
            model_name=architecture,
            use_residual=residual,
        )

        checkpoint_data = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=False,
        )

        training_config = checkpoint_data.get("training_config", {})
        stats = load_split(SPLIT_FILE)["stats"]

        config = {
            "image_size": int(training_config.get("image_size", 256)),
            "resize_mode": training_config.get("resize_mode", "resize"),
            "mean": float(stats["mean"]),
            "std": float(stats["std"]),
        }

        self.models[model_name] = (model, info, config)
        return self.models[model_name]

    @staticmethod
    def _restore_cam(cam: np.ndarray, original_size, resize_mode: str):
        h, w = original_size
        size = cam.shape[0]

        if resize_mode == "letterbox":
            scale = size / max(h, w)
            nh, nw = round(h * scale), round(w * scale)
            top, left = (size - nh) // 2, (size - nw) // 2
            cam = cam[top:top + nh, left:left + nw]

        return cv2.resize(
            cam.astype(np.float32),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )

    @staticmethod
    def _encode(image: np.ndarray) -> str:
        return base64.b64encode(encode_png(image)).decode("utf-8")

    def run(self, image_bytes: bytes, model_name: str) -> dict:
        if not image_bytes:
            raise ValueError("Uploaded image is empty.")

        if model_name not in MODEL_CONFIGS:
            raise ValueError(f"Unsupported model: {model_name}")

        image = decode_image(image_bytes)

        if image is None or image.size == 0:
            raise ValueError("Invalid or unsupported image.")

        with self.lock:
            model, info, config = self._load_model(model_name)

            transforms = build_transforms(
                train=False,
                image_size=config["image_size"],
                mean=config["mean"],
                std=config["std"],
                resize_mode=config["resize_mode"],
            )

            transformed = transforms(image=image)["image"]

            x = torch.from_numpy(
                np.ascontiguousarray(transformed)
            ).float()[None, None]

            gradcam = SegGradCAM(model, info["xai_layers"])

            try:
                cams, logits = gradcam(x)

                prediction = binarize(logits)[0, 0].cpu().numpy()
                probability = torch.sigmoid(logits.float())[0, 0].cpu().numpy()

                mask_u8 = restore_mask(
                    (prediction * 255).astype(np.uint8),
                    image.shape[:2],
                    config["resize_mode"],
                )

                probability_u8 = restore_mask(
                    np.clip(probability * 255, 0, 255).astype(np.uint8),
                    image.shape[:2],
                    config["resize_mode"],
                )

                layer_results = []

                for layer_name, cam in cams.items():
                    restored_cam = self._restore_cam(
                        cam,
                        image.shape[:2],
                        config["resize_mode"],
                    )

                    cam_u8 = np.clip(
                        restored_cam * 255, 0, 255
                    ).astype(np.uint8)

                    overlay = heatmap(image, restored_cam)

                    layer_results.append({
                        "name": layer_name,
                        "cam_base64": self._encode(cam_u8),
                        "heatmap_base64": self._encode(overlay),
                        "min": float(restored_cam.min()),
                        "max": float(restored_cam.max()),
                        "mean": float(restored_cam.mean()),
                    })

                return {
                    "model_name": model_name,
                    "architecture": info["model"],
                    "use_residual": info["use_residual"],
                    "device": "cpu",
                    "original_image_size": {
                        "height": int(image.shape[0]),
                        "width": int(image.shape[1]),
                    },
                    "input_shape": list(x.shape),
                    "prediction_mask_base64": self._encode(mask_u8),
                    "probability_map_base64": self._encode(probability_u8),
                    "original_image_base64": self._encode(image),
                    "layers": layer_results,
                    "layer_count": len(layer_results),
                    "disclaimer": (
                        "Research visualization only. "
                        "Grad-CAM highlights model-sensitive regions "
                        "and does not establish clinical significance."
                    ),
                }

            finally:
                gradcam.remove()


xai_service = XAIService()
