"""Train a YOLO nodule detector on the TN3K export from yolo_dataset.py.

Model selection uses the val split only; the official test split stays untouched
until the final evaluation (Task 05), same rule as the segmentation models.

Usage:
    python -m models.detection.yolo_dataset                      # once, builds the dataset
    python -m models.detection.train_yolo --model yolov8n.pt     # COCO-pretrained (downloads weights)
    python -m models.detection.train_yolo --model yolov8n.yaml   # from scratch, no download
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

DEFAULT_DATA = "data/processed/yolo_tn3k/data.yaml"
DEFAULT_PROJECT = "experiments/detection"

# Ultrasound has a fixed top side (skin), so no vertical flip, matching Task 01.
# HSV hue/saturation do nothing on grayscale images.
AUGMENT = {"flipud": 0.0, "fliplr": 0.5, "degrees": 10.0, "translate": 0.05, "scale": 0.2, "hsv_h": 0.0, "hsv_s": 0.0}


def _portable(path: Path) -> str:
    """Path relative to the working dir (repo root), so metrics JSON can be committed."""
    try:
        return Path(os.path.relpath(path)).as_posix()
    except ValueError:  # Windows: different drive, no relative path exists
        return path.as_posix()


def train(
    data: str | Path = DEFAULT_DATA,
    model: str = "yolov8n.pt",
    epochs: int = 100,
    imgsz: int = 512,
    batch: int = 16,
    device: str | None = None,
    project: str | Path = DEFAULT_PROJECT,
    name: str = "yolov8n_v1",
    patience: int = 20,
    seed: int = 42,
    workers: int = 4,
    **overrides,
) -> dict:
    """Train, then re-validate best.pt on val. Returns the val metrics (also saved as JSON)."""
    from ultralytics import YOLO  # heavy import, keep it local

    project = Path(project).resolve()
    yolo = YOLO(model)
    yolo.train(
        data=str(data),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(project),
        name=name,
        exist_ok=True,
        patience=patience,
        seed=seed,
        deterministic=True,
        workers=workers,
        plots=True,
        **{**AUGMENT, **overrides},
    )

    run_dir = project / name
    best = run_dir / "weights" / "best.pt"
    res = YOLO(str(best)).val(
        data=str(data), split="val", imgsz=imgsz, batch=batch, device=device,
        project=str(project), name=f"{name}_val", exist_ok=True, plots=False,
    )
    metrics = {
        "model": model,
        "split": "val",
        "imgsz": imgsz,
        "epochs": epochs,
        "precision": float(res.box.mp),
        "recall": float(res.box.mr),
        "mAP50": float(res.box.map50),
        "mAP50-95": float(res.box.map),
        "weights": _portable(best),
    }
    (run_dir / "val_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--model", default="yolov8n.pt", help="yolov8n.pt / yolov8s.pt (pretrained) or *.yaml (scratch)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None, help="0 for GPU, cpu for CPU; default: auto")
    p.add_argument("--project", default=DEFAULT_PROJECT)
    p.add_argument("--name", default="yolov8n_v1")
    p.add_argument("--patience", type=int, default=20, help="early stopping on val fitness")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    train(**vars(args))


if __name__ == "__main__":
    main()
