
from __future__ import annotations
from typing import Callable
import base64
import threading
from pathlib import Path

import cv2
import numpy as np
import torch

from backend.services.inference import CHECKPOINTS, PROJECT_ROOT
from computer_vision.pipeline import decode_image, encode_png
from computer_vision.segmentation import load_segmenter
from data_engineering.augmentation import build_transforms, restore_mask


SPLIT_FILE = PROJECT_ROOT / "data/splits/tn3k_split.json"

# Main layers selected for research visualization.
LAYER_CONFIG = {
    "unet": [
        "encoder.0",
        "encoder.1",
        "encoder.2",
        "encoder.3",
        "bottleneck",
        "decoder.1",
        "decoder.3",
        "decoder.5",
        "decoder.7",
        "final_conv",
    ],
    "attention_unet": [
        "encoder.0",
        "encoder.1",
        "encoder.2",
        "encoder.3",
        "bottleneck",
        "attention_gates.0.psi",
        "attention_gates.1.psi",
        "attention_gates.2.psi",
        "attention_gates.3.psi",
        "decoder_convs.0",
        "decoder_convs.1",
        "decoder_convs.2",
        "decoder_convs.3",
        "final_conv",
    ],
    "unet_plus_plus": [
        "conv0_0",
        "conv1_0",
        "conv2_0",
        "conv3_0",
        "conv4_0",
        "conv3_1",
        "conv2_2",
        "conv1_3",
        "conv0_4",
        "final_conv",
    ],
    # Used once a trained encoder model is added to the checkpoint catalog.
    "unet_encoder": [
        "stem",
        "bottleneck",
        "decoders.0",
        "decoders.1",
        "decoders.2",
        "decoders.3",
        "decoders.4",
        "head",
    ],
}

MODEL_ARCHITECTURES = {
    "baseline_unet_v1": "unet",
    "attention_unet_v1": "attention_unet",
    "res_attention_unet_v1": "attention_unet",
    "unet_plus_plus_v1": "unet_plus_plus",
}


class LayerMonitorError(Exception):
    """Raised when layer monitoring cannot be completed."""


class LayerMonitorService:
    def __init__(self):
        self.segmenters = {}
        self.lock = threading.RLock()

    def _load_model(self, model_name: str):
        if model_name not in CHECKPOINTS:
            raise ValueError(f"Unsupported model: {model_name}")

        checkpoint = CHECKPOINTS[model_name]

        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint}"
            )

        if model_name not in self.segmenters:
            segmenter = load_segmenter(
                checkpoint=checkpoint,
                device="cpu",
                split_file=SPLIT_FILE,
            )
            self.segmenters[model_name] = segmenter

        return self.segmenters[model_name]

    @staticmethod
    def _encode_feature_map(tensor: torch.Tensor) -> dict:
        """
        Convert a layer activation into a compact PNG montage.

        Displays at most 16 channels to avoid sending large tensors
        to the frontend.
        """
        activation = tensor.detach().float().cpu()

        if activation.ndim != 4 or activation.shape[0] < 1:
            raise LayerMonitorError(
                "Expected a 4D activation tensor [N, C, H, W]."
            )

        activation = activation[0]
        channels = activation.shape[0]
        shown = min(channels, 16)

        maps = activation[:shown].numpy()

        tile_size = 128
        columns = 4 if shown > 1 else 1
        rows = (shown + columns - 1) // columns

        montage = np.zeros(
            (rows * tile_size, columns * tile_size),
            dtype=np.uint8,
        )

        for index, feature in enumerate(maps):
            feature = np.nan_to_num(
                feature,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            minimum = float(feature.min())
            maximum = float(feature.max())

            if maximum > minimum:
                normalized = (
                    (feature - minimum) / (maximum - minimum) * 255
                ).astype(np.uint8)
            else:
                normalized = np.zeros(feature.shape, dtype=np.uint8)

            resized = cv2.resize(
                normalized,
                (tile_size, tile_size),
                interpolation=cv2.INTER_LINEAR,
            )

            row = index // columns
            column = index % columns

            y = row * tile_size
            x = column * tile_size

            montage[y:y + tile_size, x:x + tile_size] = resized

        png = encode_png(montage)

        return {
            "image_base64": base64.b64encode(png).decode("utf-8"),
            "channels": int(channels),
            "displayed_channels": int(shown),
            "min": float(activation.min().item()),
            "max": float(activation.max().item()),
            "mean": float(activation.mean().item()),
        }

   
    def run(
        self,
        image_bytes: bytes,
        model_name: str,
        on_layer: Callable[[dict], None] | None = None,
    ) -> dict:
        if not image_bytes:
            raise ValueError("Uploaded image is empty.")

        if model_name not in MODEL_ARCHITECTURES:
            raise ValueError(f"Unsupported model: {model_name}")

        image = decode_image(image_bytes)
        if image is None or image.size == 0:
            raise ValueError("Invalid or unsupported image.")

        # Prevent concurrent requests from sharing hook captures.
        with self.lock:
            segmenter = self._load_model(model_name)

            architecture = MODEL_ARCHITECTURES[model_name]
            selected_layers = LAYER_CONFIG[architecture]

            modules = dict(segmenter.model.named_modules())

            execution_events = []
            handles = []

            def make_hook(layer_name):
                def hook(module, inputs, output):
                    if not isinstance(output, torch.Tensor):
                        return

                    feature_data = self._encode_feature_map(output)

                    layer_event = {
                        "name": layer_name,
                        "type": module.__class__.__name__,
                        "execution_order": len(execution_events) + 1,
                        "output_shape": list(output.shape),
                        **feature_data,
                    }

                    execution_events.append(layer_event)

                    # Send the real layer event immediately.
                    if on_layer is not None:
                        on_layer(layer_event)

                return hook

            try:
                for layer_name in selected_layers:
                    module = modules.get(layer_name)

                    if module is None:
                        continue

                    handles.append(
                        module.register_forward_hook(
                            make_hook(layer_name)
                        )
                    )

                transforms = build_transforms(
                    train=False,
                    image_size=segmenter.image_size,
                    mean=segmenter.mean,
                    std=segmenter.std,
                    resize_mode=segmenter.resize_mode,
                )

                transformed = transforms(image=image)["image"]

                x = torch.from_numpy(
                    np.ascontiguousarray(transformed)
                ).float()[None, None].to(segmenter.device)

                with torch.inference_mode():
                    logits = segmenter.model(x)
                    probability = torch.sigmoid(logits)[0, 0]
                    prediction = (probability > 0.5).cpu().numpy()

                probability = probability.cpu().numpy()

                mask_u8 = restore_mask(
                    (prediction * 255).astype(np.uint8),
                    image.shape[:2],
                    segmenter.resize_mode,
                )

                probability_u8 = restore_mask(
                    np.clip(probability * 255, 0, 255).astype(np.uint8),
                    image.shape[:2],
                    segmenter.resize_mode,
                )

                ordered_layers = execution_events

                return {
                    "model_name": model_name,
                    "architecture": architecture,
                    "device": str(segmenter.device),
                    "input_shape": list(x.shape),
                    "original_image_size": {
                        "height": int(image.shape[0]),
                        "width": int(image.shape[1]),
                    },
                    "layers": ordered_layers,
                    "layer_count": len(ordered_layers),
                    "output_shape": list(logits.shape),
                    "prediction_mask_base64": base64.b64encode(
                        encode_png(mask_u8)
                    ).decode("utf-8"),
                    "probability_map_base64": base64.b64encode(
                        encode_png(probability_u8)
                    ).decode("utf-8"),
                    "disclaimer": (
                        "Research visualization only. "
                        "Not for medical diagnosis."
                    ),
                }

            finally:
                for handle in handles:
                    handle.remove()

layer_monitor_service = LayerMonitorService()