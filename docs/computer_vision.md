# Computer Vision (Task 04)

Turns a segmentation mask or YOLO boxes into individual nodules, measurements
and an overlay image. Research use only, not for diagnosis.

```
image ──► segmentation model (Task 02/03) ──► mask ─┐
     └──► YOLO detector ──────────────────► boxes ──┼──► nodules ──► measurements + overlay + JSON
                                                    │
                          optional mm/px calibration┘
```

| File | What it does |
|---|---|
| `computer_vision/contours.py` | `find_nodules(mask)`: one contour/box/area per nodule, largest first, drops blobs < 20 px |
| `computer_vision/mask_overlay.py` | `overlay_mask(image, pred, ref, boxes)`: green = prediction (numbered), yellow = reference, blue = YOLO; `save_image()` works on non-ASCII paths |
| `computer_vision/segmentation.py` | `load_segmenter(ckpt).predict(image)`: Task 02/03 checkpoint → mask at the **original** image size |
| `computer_vision/measurement.py` | `measure_mask(mask, spacing)` and `compare_masks(pred, ref)` |
| `computer_vision/calibration.py` | `PixelSpacing`: known mm/px, two ruler points, or DICOM |
| `computer_vision/pipeline.py` | `Analyzer.analyze(image)`: everything above in one call (**entry point for Task 06**) |
| `models/detection/yolo_dataset.py` | TN3K masks → YOLO labels using the shared split |
| `models/detection/train_yolo.py` | Train YOLO, re-validate `best.pt` on **val** only |

## Quick start

```powershell
# 1. YOLO labels from the shared split (needs data/raw/tn3k)
python -m models.detection.yolo_dataset

# 2. Train the detector (downloads yolov8n.pt the first time)
python -m models.detection.train_yolo --model yolov8n.pt --device 0

# 3. Analyse one image: JSON to stdout, overlay PNG to --out
python -m computer_vision.pipeline --image data/raw/tn3k/trainval-image/0089.jpg `
    --detector experiments/detection/yolov8n_v1/weights/best.pt `
    --ref data/raw/tn3k/trainval-mask/0089.jpg --out experiments/overlays/0089.png

# Tests (no data or weights needed)
pytest -q tests/test_computer_vision.py
```

Weights (`*.pt`, `*.pth`) are not on GitHub. Ask the owner or retrain.

## For Task 06 (FastAPI)

Load models **once** at start-up, not per request (the first CUDA call takes a
few seconds; after that ~20 ms per image with YOLOv8n on an RTX 4050).

```python
from computer_vision.pipeline import Analyzer, decode_image, encode_png

analyzer = Analyzer.load(
    segmentation_checkpoint="training/checkpoints/best_model.pth",       # optional
    detector_weights="experiments/detection/yolov8n_v1/weights/best.pt",  # optional
)

# in the endpoint
result = analyzer.analyze(decode_image(await file.read()), mm_per_px=None)
body = result.to_dict()            # JSON-ready
png = encode_png(result.overlay)   # e.g. base64 it into the response
```

At least one model is required. With a segmentation model, nodules come from
the mask (`"source": "mask"`, all fields). With only YOLO they come from boxes
(`"source": "box"`, width/height/aspect only).

Response shape (`result.to_dict()`; the values below are illustrative, not a real
segmentation run):

```json
{
  "image_size": {"height": 383, "width": 423},
  "unit": "px",
  "nodule_count": 2,
  "nodules": [
    {
      "id": 1, "unit": "px", "source": "mask",
      "area": 11820.0, "width": 124, "height": 122,
      "long_axis": 124.3, "short_axis": 121.0, "angle_deg": 2.1,
      "equivalent_diameter": 122.7, "perimeter": 410.2,
      "aspect_ratio": 0.984, "taller_than_wide": false,
      "circularity": 0.94, "solidity": 0.98,
      "centroid": [213.5, 169.2], "bbox_px": [156, 108, 124, 122],
      "detection_confidence": 0.71
    }
  ],
  "detections": [{"box": [154.9, 113.8, 272.2, 225.4], "confidence": 0.7102}],
  "models": {"segmentation": "attention_unet", "detection": "yolo:yolov8n_v1"},
  "timings_ms": {"segmentation": 8.1, "detection": 11.3, "measurement_and_overlay": 4.0},
  "disclaimer": "Research prototype. Not a medical device; do not use for diagnosis."
}
```

`unit` is `"mm"` when `mm_per_px` (or a `PixelSpacing`) is given. TN3K has no
calibration, so TN3K results are in pixels.

## Measurements

| Field | Meaning |
|---|---|
| `area` | filled pixel count (× mm² per pixel when calibrated) |
| `width`, `height` | axis-aligned size; `height` is depth (antero-posterior) |
| `long_axis`, `short_axis`, `angle_deg` | minimum-area rotated rectangle; 0° = horizontal |
| `aspect_ratio`, `taller_than_wide` | height / width; > 1 is the TI-RADS "taller-than-wide" feature |
| `circularity` | 4π·area / perimeter², 1 = circle, lower = irregular margin |
| `solidity` | area / convex hull area, 1 = convex, lower = lobulated |

Notes:
* Perimeter is measured on a 1 px polygon approximation; the raw pixel
  staircase overstates it (a circle would read 0.89 circularity instead of 0.99).
* Shape ratios use the contour polygon on both sides of the division, otherwise
  every solidity is clipped to 1.0.
* Nodules that touch in the mask become one nodule (one outer contour).

## Results so far (val, 440 images, test untouched)

YOLOv8n, COCO-pretrained, imgsz 512, 81 epochs (early stop, best 61), 25 min:

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.879 | 0.824 | 0.880 | 0.532 |

YOLO boxes as a size estimate vs the reference masks (conf ≥ 0.5, IoU ≥ 0.5):
79.7 % of 474 nodules found, only 17 / 31 small ones (< 40 px diameter);
width and height median error ≈ +1 %, mean absolute error ≈ 9.5 %.

Reference masks on val: median 126 × 93 px, 13 % taller-than-wide.

## Known limitations

* Small nodules are the weak point for both YOLO and the U-Nets.
* Many TN3K images contain the sonographer's calipers (+ marks, dotted lines)
  around the nodule; a model could learn them as a shortcut. Worth checking.
* YOLO sometimes outputs a second, low-confidence box inside the first; raise
  `det_conf` if that matters.
* TN3K has no patient IDs and no pixel size; see `docs/dataset.md`.
