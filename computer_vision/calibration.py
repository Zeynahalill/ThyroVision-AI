"""Pixel -> millimetre calibration for ultrasound images.

TN3K ships plain JPGs without pixel size, so measurements on TN3K stay in
pixels. Real clinical data (the TÜBİTAK project) will usually be DICOM, which
stores the physical size of a pixel. Three ways to get a PixelSpacing:

    PixelSpacing(0.08)                              # known mm per pixel (isotropic)
    PixelSpacing.from_known_length((x1, y1), (x2, y2), 10.0)   # two points on the depth ruler
    PixelSpacing.from_dicom("image.dcm")            # needs `pip install pydicom`
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PixelSpacing:
    """Physical size of one pixel in millimetres (x = columns, y = rows)."""

    x_mm: float
    y_mm: float | None = None  # None -> same as x (square pixels)

    def __post_init__(self):
        if self.y_mm is None:
            object.__setattr__(self, "y_mm", self.x_mm)
        if not (self.x_mm > 0 and self.y_mm > 0):
            raise ValueError(f"pixel spacing must be positive, got {self.x_mm}, {self.y_mm}")

    @property
    def isotropic(self) -> bool:
        return math.isclose(self.x_mm, self.y_mm, rel_tol=1e-3)

    @classmethod
    def from_known_length(
        cls, p1: tuple[float, float], p2: tuple[float, float], length_mm: float
    ) -> "PixelSpacing":
        """Two points (x, y) a known distance apart, e.g. two depth-ruler ticks.

        One segment only gives one scale, so square pixels are assumed.
        """
        dist_px = math.dist(p1, p2)
        if dist_px == 0:
            raise ValueError("the two calibration points are identical")
        if length_mm <= 0:
            raise ValueError("length_mm must be positive")
        return cls(length_mm / dist_px)

    @classmethod
    def from_dicom(cls, path: str | Path) -> "PixelSpacing":
        try:
            import pydicom
        except ImportError as e:  # optional dependency, only needed for clinical data
            raise ImportError("reading DICOM needs pydicom: pip install pydicom") from e
        return cls.from_dicom_dataset(pydicom.dcmread(str(path), stop_before_pixels=True))

    @classmethod
    def from_dicom_dataset(cls, ds) -> "PixelSpacing":
        """Read spacing from a pydicom Dataset (or any object with the same attributes).

        Ultrasound stores it per region in SequenceOfUltrasoundRegions, in cm
        (PhysicalUnitsX/YDirection == 3). Other modalities use PixelSpacing in mm
        as [row spacing, column spacing].
        """
        for region in getattr(ds, "SequenceOfUltrasoundRegions", None) or []:
            units_x = getattr(region, "PhysicalUnitsXDirection", None)
            units_y = getattr(region, "PhysicalUnitsYDirection", None)
            dx = getattr(region, "PhysicalDeltaX", None)
            dy = getattr(region, "PhysicalDeltaY", None)
            if units_x == 3 and units_y == 3 and dx and dy:  # 3 = centimetres
                return cls(abs(float(dx)) * 10.0, abs(float(dy)) * 10.0)
        spacing = getattr(ds, "PixelSpacing", None)
        if spacing is not None and len(spacing) == 2:
            row_mm, col_mm = (float(v) for v in spacing)
            return cls(col_mm, row_mm)
        raise ValueError("no usable pixel spacing in this DICOM (no cm ultrasound region, no PixelSpacing)")
