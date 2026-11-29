"""Draw segmentation masks (and optional boxes) on top of an ultrasound image.

Colours (BGR), consistent with data_engineering/visualize.py:
    prediction -> green fill + green contour, numbered by size (1 = largest)
    reference  -> yellow contour (doctor's mask, when available)
    detection  -> blue boxes (YOLO), optional
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .contours import DEFAULT_MIN_AREA, Nodule, find_nodules

PRED_COLOR = (0, 200, 0)
REF_COLOR = (0, 255, 255)
BOX_COLOR = (255, 120, 0)


def to_bgr(image: np.ndarray) -> np.ndarray:
    """uint8 grayscale or BGR image -> BGR copy."""
    image = np.asarray(image)
    if image.dtype != np.uint8:
        raise TypeError("expected a uint8 image (use data_engineering.denormalize first)")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image.copy()


def _thickness(shape) -> int:
    # 2 px on a ~500 px TN3K image, scaled for larger/smaller inputs
    return max(1, round(max(shape[:2]) / 250))


def overlay_mask(
    image: np.ndarray,
    pred_mask: np.ndarray | None = None,
    ref_mask: np.ndarray | None = None,
    boxes: list[tuple[float, float, float, float]] | None = None,
    alpha: float = 0.35,
    min_area: float = DEFAULT_MIN_AREA,
    label: bool = True,
) -> np.ndarray:
    """Return a BGR overlay. Masks must already match the image size (see restore_mask).

    boxes: (x1, y1, x2, y2) in image pixels, e.g. from YOLO.
    """
    out = to_bgr(image)
    t = _thickness(out.shape)

    nodules: list[Nodule] = []
    if pred_mask is not None:
        _check_size(out, pred_mask, "pred_mask")
        nodules = find_nodules(pred_mask, min_area=min_area)
        fill = out.copy()
        cv2.drawContours(fill, [n.contour for n in nodules], -1, PRED_COLOR, cv2.FILLED)
        out = cv2.addWeighted(fill, alpha, out, 1 - alpha, 0)
        cv2.drawContours(out, [n.contour for n in nodules], -1, PRED_COLOR, t, cv2.LINE_AA)

    if ref_mask is not None:
        _check_size(out, ref_mask, "ref_mask")
        ref = [n.contour for n in find_nodules(ref_mask, min_area=min_area)]
        cv2.drawContours(out, ref, -1, REF_COLOR, t, cv2.LINE_AA)

    for x1, y1, x2, y2 in boxes or []:
        cv2.rectangle(out, (round(x1), round(y1)), (round(x2), round(y2)), BOX_COLOR, t)

    if label:
        scale = t * 0.45
        for i, n in enumerate(nodules, start=1):
            x, y, _, _ = n.bbox
            org = (x, max(y - 3 * t, 12 * t))
            cv2.putText(out, str(i), org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), t + 2, cv2.LINE_AA)
            cv2.putText(out, str(i), org, cv2.FONT_HERSHEY_SIMPLEX, scale, PRED_COLOR, t, cv2.LINE_AA)
    return out


def _check_size(image: np.ndarray, mask: np.ndarray, name: str) -> None:
    mh, mw = np.asarray(mask).shape[-2:]
    if (mh, mw) != image.shape[:2]:
        raise ValueError(
            f"{name} is {mh}x{mw} but image is {image.shape[0]}x{image.shape[1]}; "
            "resize it back first with data_engineering.restore_mask"
        )


def save_image(path: str | Path, image: np.ndarray) -> Path:
    """cv2.imwrite fails silently on non-ASCII paths (e.g. 'TÜBİTAK'); imencode does not."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise IOError(f"could not encode image for {path}")
    buf.tofile(str(path))
    return path
