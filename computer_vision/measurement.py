"""Size and shape measurements for every nodule in a mask.

Without calibration the values are in pixels; with a PixelSpacing they are in
millimetres. Numbering matches mask_overlay (1 = largest nodule).

Image axes on a thyroid ultrasound: x = transverse/longitudinal width,
y = depth (antero-posterior). So `height` is the AP size and
`taller_than_wide` (height / width > 1) is the TI-RADS shape feature.
These are research measurements, not clinical ones.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .calibration import PixelSpacing
from .contours import DEFAULT_MIN_AREA, Nodule, binarize, find_nodules


@dataclass(frozen=True)
class NoduleMeasurement:
    id: int  # 1 = largest, same as the overlay label
    unit: str  # "px" or "mm"
    area: float  # px^2 or mm^2
    width: float  # bounding-box width (image x)
    height: float  # bounding-box height (image y, depth / AP)
    long_axis: float  # longest side of the minimum-area rotated rectangle
    short_axis: float
    angle_deg: float  # orientation of the long axis, 0 = horizontal
    equivalent_diameter: float  # diameter of a circle with the same area
    perimeter: float
    aspect_ratio: float  # height / width
    taller_than_wide: bool
    circularity: float  # 4*pi*area / perimeter^2 (1 = circle, lower = irregular margin)
    solidity: float  # area / convex hull area (1 = convex, lower = lobulated)
    centroid: tuple[float, float]  # (x, y) in pixels
    bbox_px: tuple[int, int, int, int]  # x, y, w, h in pixels

    def to_dict(self) -> dict:
        return asdict(self)


def measure_nodule(nodule: Nodule, spacing: PixelSpacing | None = None, id: int = 1) -> NoduleMeasurement:
    sx, sy = (spacing.x_mm, spacing.y_mm) if spacing else (1.0, 1.0)
    pts = nodule.contour.reshape(-1, 2).astype(np.float32)
    scaled = pts * np.array([sx, sy], np.float32)  # physical coords (handles non-square pixels)

    area = nodule.area * sx * sy  # filled pixel count, so holes don't shrink it
    _, _, w_px, h_px = nodule.bbox
    width, height = w_px * sx, h_px * sy

    if len(scaled) >= 3:
        (_, _), (rw, rh), angle = cv2.minAreaRect(scaled)
        # the raw pixel contour is a staircase that overstates the perimeter by ~6%
        # (circle -> circularity 0.89); a 1 px polygon approximation removes it
        smooth = cv2.approxPolyDP(pts.reshape(-1, 1, 2), 1.0, closed=True)
        perimeter = cv2.arcLength(smooth * np.array([sx, sy], np.float32), closed=True)
        # shape ratios use the contour polygon (through pixel centres) on both sides;
        # mixing in the filled pixel count would push them above 1 on every mask
        poly_area = cv2.contourArea(scaled)
        hull_area = cv2.contourArea(cv2.convexHull(scaled))
    else:  # 1-2 pixel blob
        rw, rh, angle, perimeter, poly_area, hull_area = width, height, 0.0, 0.0, 0.0, 0.0
    # minAreaRect returns +1 px less than the pixel extent (it fits pixel centres)
    rw, rh = rw + sx, rh + sy
    long_axis, short_axis = max(rw, rh), min(rw, rh)
    if rw < rh:  # make the angle describe the long side
        angle += 90.0
    angle = ((angle + 90.0) % 180.0) - 90.0  # -90..90, 0 = horizontal

    m = cv2.moments(pts.reshape(-1, 1, 2))
    if m["m00"]:
        centroid = (m["m10"] / m["m00"], m["m01"] / m["m00"])
    else:
        centroid = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))

    aspect = height / width if width else 0.0
    return NoduleMeasurement(
        id=id,
        unit="mm" if spacing else "px",
        area=float(area),
        width=float(width),
        height=float(height),
        long_axis=float(long_axis),
        short_axis=float(short_axis),
        angle_deg=float(angle),
        equivalent_diameter=float(2 * math.sqrt(area / math.pi)),
        perimeter=float(perimeter),
        aspect_ratio=float(aspect),
        taller_than_wide=aspect > 1.0,
        circularity=float(min(1.0, 4 * math.pi * poly_area / perimeter**2)) if perimeter else 0.0,
        solidity=float(min(1.0, poly_area / hull_area)) if hull_area else 0.0,
        centroid=(float(centroid[0]), float(centroid[1])),
        bbox_px=tuple(int(v) for v in nodule.bbox),
    )


def measure_mask(
    mask: np.ndarray, spacing: PixelSpacing | None = None, min_area: float = DEFAULT_MIN_AREA
) -> list[NoduleMeasurement]:
    """Measure every nodule in a full-size mask (largest first)."""
    return [measure_nodule(n, spacing, id=i) for i, n in enumerate(find_nodules(mask, min_area), start=1)]


# ---------- predicted vs reference ----------

COMPARED = ("area", "width", "height", "long_axis", "short_axis")


def _filled(nodule: Nodule, shape) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.drawContours(m, [nodule.contour], -1, 1, cv2.FILLED)
    return m


def compare_masks(
    pred_mask: np.ndarray,
    ref_mask: np.ndarray,
    spacing: PixelSpacing | None = None,
    min_area: float = DEFAULT_MIN_AREA,
    min_iou: float = 0.1,
) -> dict:
    """Match each reference nodule to the predicted nodule it overlaps most.

    Returns {"matches": [...], "missed": n_ref_unmatched, "extra": n_pred_unmatched}.
    Each match holds ref/pred values and the signed relative error
    (pred - ref) / ref for every field in COMPARED.
    """
    pred_mask, ref_mask = binarize(pred_mask), binarize(ref_mask)
    if pred_mask.shape != ref_mask.shape:
        raise ValueError(f"mask shapes differ: {pred_mask.shape} vs {ref_mask.shape}")
    refs, preds = find_nodules(ref_mask, min_area), find_nodules(pred_mask, min_area)
    pred_filled = [_filled(p, pred_mask.shape) for p in preds]
    used: set[int] = set()
    matches = []
    for ri, r in enumerate(refs, start=1):
        rf = _filled(r, ref_mask.shape)
        best, best_iou = None, min_iou
        for pi, pf in enumerate(pred_filled):
            if pi in used:
                continue
            inter = np.logical_and(rf, pf).sum()
            if not inter:
                continue
            iou = inter / np.logical_or(rf, pf).sum()
            if iou >= best_iou:
                best, best_iou = pi, iou
        if best is None:
            continue
        used.add(best)
        rm = measure_nodule(r, spacing, id=ri)
        pm = measure_nodule(preds[best], spacing, id=best + 1)
        matches.append({
            "ref_id": ri,
            "pred_id": best + 1,
            "iou": float(best_iou),
            "ref": {k: getattr(rm, k) for k in COMPARED},
            "pred": {k: getattr(pm, k) for k in COMPARED},
            "rel_error": {k: (getattr(pm, k) - getattr(rm, k)) / getattr(rm, k) for k in COMPARED},
        })
    return {"matches": matches, "missed": len(refs) - len(matches), "extra": len(preds) - len(used)}
