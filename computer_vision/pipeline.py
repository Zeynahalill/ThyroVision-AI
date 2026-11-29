"""One call from an ultrasound image to nodules, measurements and an overlay.

This is the entry point for Task 06 (FastAPI). Load the models once at start-up,
then call analyze() per request:

    from computer_vision.pipeline import Analyzer, decode_image, encode_png

    analyzer = Analyzer.load(
        segmentation_checkpoint="training/checkpoints/best_model.pth",   # optional
        detector_weights="experiments/detection/yolov8n_v1/weights/best.pt",  # optional
    )
    result = analyzer.analyze(decode_image(uploaded_bytes), mm_per_px=None)
    json_body = result.to_dict()                 # nodules, detections, timings
    png_bytes = encode_png(result.overlay)       # image with the drawing

At least one model is needed. With a segmentation model the nodules come from
the mask (all measurements). With only the detector they come from the boxes
(width/height only, source="box"). Research use only, not for diagnosis.

CLI:
    python -m computer_vision.pipeline --image data/raw/tn3k/test-image/0001.jpg \
        --detector experiments/detection/yolov8n_v1/weights/best.pt --out experiments/overlays/demo.png
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .calibration import PixelSpacing
from .contours import DEFAULT_MIN_AREA, find_nodules
from .mask_overlay import overlay_mask, save_image
from .measurement import measure_nodule

DISCLAIMER = "Research prototype. Not a medical device; do not use for diagnosis."


# ---------- image I/O helpers for the API ----------

def decode_image(data: bytes) -> np.ndarray:
    """Uploaded file bytes (JPG/PNG/BMP...) -> uint8 grayscale (H, W)."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("could not decode image (unsupported or corrupt file)")
    return image


def encode_png(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("could not encode PNG")
    return buf.tobytes()


# ---------- detector ----------

@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in original pixels
    confidence: float

    def to_dict(self) -> dict:
        return {"box": [round(v, 1) for v in self.box], "confidence": round(self.confidence, 4)}


class YoloDetector:
    """Thin wrapper so the rest of the pipeline does not depend on Ultralytics types."""

    def __init__(self, weights: str | Path, device: str | None = None, imgsz: int = 512):
        from ultralytics import YOLO  # heavy import, only when a detector is used

        self.model = YOLO(str(weights))
        self.device = device
        self.imgsz = imgsz
        self.name = f"yolo:{Path(weights).parent.parent.name or Path(weights).stem}"

    def __call__(self, image: np.ndarray, conf: float = 0.5) -> list[Detection]:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)  # Ultralytics expects 3 channels
        res = self.model.predict(bgr, imgsz=self.imgsz, conf=conf, device=self.device, verbose=False)[0]
        xyxy = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        dets = [Detection(tuple(map(float, b)), float(s)) for b, s in zip(xyxy, scores)]
        return sorted(dets, key=lambda d: d.confidence, reverse=True)


# ---------- result ----------

@dataclass
class AnalysisResult:
    image_size: tuple[int, int]  # (H, W)
    unit: str  # "px" or "mm"
    nodules: list[dict]
    detections: list[Detection]
    overlay: np.ndarray  # BGR uint8, same size as the input
    mask: np.ndarray | None  # {0,1} (H, W) when a segmentation model ran
    models: dict[str, str]
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """JSON-serialisable summary (no arrays)."""
        return {
            "image_size": {"height": self.image_size[0], "width": self.image_size[1]},
            "unit": self.unit,
            "nodule_count": len(self.nodules),
            "nodules": self.nodules,
            "detections": [d.to_dict() for d in self.detections],
            "models": self.models,
            "timings_ms": self.timings_ms,
            "disclaimer": DISCLAIMER,
        }


def _box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _round(d: dict, ndigits: int = 3) -> dict:
    def r(v):
        if isinstance(v, float):
            return round(v, ndigits)
        if isinstance(v, (list, tuple)):
            return [r(x) for x in v]
        return v

    return {k: r(v) for k, v in d.items()}


# ---------- analyzer ----------

class Analyzer:
    def __init__(self, segmenter=None, detector=None, min_area: float = DEFAULT_MIN_AREA):
        if segmenter is None and detector is None:
            raise ValueError("Analyzer needs a segmentation model, a detector, or both")
        self.segmenter = segmenter
        self.detector = detector
        self.min_area = min_area

    @classmethod
    def load(
        cls,
        segmentation_checkpoint: str | Path | None = None,
        detector_weights: str | Path | None = None,
        device: str | None = None,
        split_file: str | Path = "data/splits/tn3k_split.json",
    ) -> "Analyzer":
        segmenter = detector = None
        if segmentation_checkpoint:
            from .segmentation import load_segmenter  # needs torch

            segmenter = load_segmenter(segmentation_checkpoint, device, split_file)
        if detector_weights:
            detector = YoloDetector(detector_weights, device)
        return cls(segmenter, detector)

    def analyze(
        self,
        image: np.ndarray,
        mm_per_px: float | PixelSpacing | None = None,
        ref_mask: np.ndarray | None = None,
        seg_threshold: float = 0.5,
        det_conf: float = 0.5,
        pred_mask: np.ndarray | None = None,
    ) -> AnalysisResult:
        """image: uint8 grayscale (H, W) at original size.

        pred_mask lets you pass a mask computed elsewhere instead of running the
        segmentation model (e.g. from an ONNX runtime in Task 05).
        """
        image = np.asarray(image)
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.dtype != np.uint8 or image.ndim != 2:
            raise ValueError("image must be uint8 grayscale (H, W) or BGR (H, W, 3)")
        spacing = PixelSpacing(mm_per_px) if isinstance(mm_per_px, (int, float)) else mm_per_px
        timings: dict[str, float] = {}
        models: dict[str, str] = {}

        mask = pred_mask
        if mask is None and self.segmenter is not None:
            t = time.perf_counter()
            mask = self.segmenter.predict(image, seg_threshold)
            timings["segmentation"] = (time.perf_counter() - t) * 1000
            models["segmentation"] = self.segmenter.name
        elif mask is not None:
            models["segmentation"] = "external"

        detections: list[Detection] = []
        if self.detector is not None:
            t = time.perf_counter()
            detections = self.detector(image, conf=det_conf)
            timings["detection"] = (time.perf_counter() - t) * 1000
            models["detection"] = self.detector.name

        t = time.perf_counter()
        if mask is not None:
            nodules = self._nodules_from_mask(mask, spacing, detections)
        else:
            nodules = self._nodules_from_boxes(detections, spacing)
        overlay = overlay_mask(
            image,
            pred_mask=mask,
            ref_mask=ref_mask,
            boxes=[d.box for d in detections],
            min_area=self.min_area,
        )
        timings["measurement_and_overlay"] = (time.perf_counter() - t) * 1000

        return AnalysisResult(
            image_size=image.shape[:2],
            unit="mm" if spacing else "px",
            nodules=nodules,
            detections=detections,
            overlay=overlay,
            mask=mask,
            models=models,
            timings_ms={k: round(v, 1) for k, v in timings.items()},
        )

    def _nodules_from_mask(self, mask, spacing, detections) -> list[dict]:
        out = []
        for i, n in enumerate(find_nodules(mask, self.min_area), start=1):
            m = measure_nodule(n, spacing, id=i).to_dict()
            x, y, w, h = n.bbox
            # attach the YOLO box that agrees with this nodule, if any
            best = max(detections, key=lambda d: _box_iou((x, y, x + w, y + h), d.box), default=None)
            iou = _box_iou((x, y, x + w, y + h), best.box) if best else 0.0
            m["detection_confidence"] = round(best.confidence, 4) if best and iou >= 0.3 else None
            m["source"] = "mask"
            out.append(_round(m))
        return out

    @staticmethod
    def _nodules_from_boxes(detections, spacing) -> list[dict]:
        sx, sy = (spacing.x_mm, spacing.y_mm) if spacing else (1.0, 1.0)
        out = []
        ordered = sorted(detections, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]), reverse=True)
        for i, d in enumerate(ordered, start=1):
            x1, y1, x2, y2 = d.box
            w, h = (x2 - x1) * sx, (y2 - y1) * sy
            out.append(_round({
                "id": i,
                "unit": "mm" if spacing else "px",
                "width": w,
                "height": h,
                "aspect_ratio": h / w if w else 0.0,
                "taller_than_wide": h > w,
                "centroid": [round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1)],
                "bbox_px": [round(x1), round(y1), round(x2 - x1), round(y2 - y1)],
                "detection_confidence": round(d.confidence, 4),
                "source": "box",
            }))
        return out


def main() -> None:
    from data_engineering.preprocessing import read_image, read_mask

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True)
    p.add_argument("--checkpoint", help="segmentation checkpoint (.pth)")
    p.add_argument("--detector", help="YOLO weights (.pt)")
    p.add_argument("--ref", help="reference mask to draw in yellow")
    p.add_argument("--mm-per-px", type=float, default=None)
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default="experiments/overlays/analysis.png")
    p.add_argument("--json", help="also write the result JSON here")
    args = p.parse_args()

    analyzer = Analyzer.load(args.checkpoint, args.detector, args.device)
    ref = read_mask(args.ref) if args.ref else None
    result = analyzer.analyze(read_image(args.image), args.mm_per_px, ref_mask=ref, det_conf=args.conf)
    save_image(args.out, result.overlay)
    body = json.dumps(result.to_dict(), indent=2)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(body)
    print(body)
    print(f"overlay saved to {args.out}")


if __name__ == "__main__":
    main()
