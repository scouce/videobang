"""Active-picture (matte) detection.

Legacy films are often stored inside a 16:9 frame with black bars: pillarbox for 4:3
material, letterbox for scope material. Measuring those bars as if they were picture
pixels poisons black clipping, sharpness, contrast and colour, and a fixed clip gate then
rejects every shot in the file.

A matte is not simply "dark": a night sky is dark too. A matte is **flat black at the
file's own black floor**. Grain, stars, gradients and texture break the uniformity test,
so a sky or a shadow is never cropped.

The functions here are pure and deterministic. The caller decides when to measure and how
to apply the crop.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

# Tolerances are expressed in luminance units of a [0, 1] plane (1/255 each).
DEFAULT_TOLERANCE = 3.0 / 255.0
DEFAULT_MIN_FRACTION = 0.01
DEFAULT_MAX_SIDE_FRACTION = 0.45
DEFAULT_MIN_ACTIVE_FRACTION = 0.30


@dataclass(frozen=True)
class MatteCrop:
    """Black border to remove, in pixels of the plane it was detected on."""

    top: int = 0
    bottom: int = 0
    left: int = 0
    right: int = 0

    @property
    def is_empty(self) -> bool:
        return not (self.top or self.bottom or self.left or self.right)

    @property
    def key(self) -> tuple[int, int, int, int]:
        return (self.top, self.bottom, self.left, self.right)

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Return the active picture of ``frame``; never returns an empty array."""
        height, width = frame.shape[:2]
        top = min(self.top, height - 1)
        bottom = min(self.bottom, height - top - 1)
        left = min(self.left, width - 1)
        right = min(self.right, width - left - 1)
        return frame[top : height - bottom, left : width - right]

    def as_dict(self, width: int, height: int) -> dict:
        """Audit record: pixels, fractions and active area for a given frame size."""
        width = max(1, int(width))
        height = max(1, int(height))
        active_width = width - self.left - self.right
        active_height = height - self.top - self.bottom
        return {
            "has_matte": not self.is_empty,
            "top_px": int(self.top),
            "bottom_px": int(self.bottom),
            "left_px": int(self.left),
            "right_px": int(self.right),
            "fractions": {
                "top": float(self.top) / height,
                "bottom": float(self.bottom) / height,
                "left": float(self.left) / width,
                "right": float(self.right) / width,
            },
            "active_width_px": int(max(0, active_width)),
            "active_height_px": int(max(0, active_height)),
            "active_area_fraction": float(
                max(0.0, active_width * active_height) / (width * height)
            ),
            "method": "uniform_black_border",
        }

    def fractions(self, width: int, height: int) -> dict[str, float]:
        """Resolution-independent crop, so it applies to the full-resolution frame too."""
        width = max(1, int(width))
        height = max(1, int(height))
        return {
            "top": float(self.top) / height,
            "bottom": float(self.bottom) / height,
            "left": float(self.left) / width,
            "right": float(self.right) / width,
        }


def _as_unit_plane(gray: np.ndarray) -> np.ndarray:
    """Accept float [0,1] or uint8 [0,255] and return a float [0,1] plane."""
    plane = np.asarray(gray)
    if plane.ndim != 2:
        raise ValueError("matte detection expects a single luminance plane")
    if plane.dtype == np.uint8:
        return plane.astype(np.float32) / 255.0
    return plane.astype(np.float32, copy=False)


def estimate_black_floor(frames: Iterable[np.ndarray], percentile: float = 0.1) -> float:
    """Lowest black level observed across a handful of frames.

    Taking the minimum of the per-frame low percentile means a frame without bars (whose
    dark picture pixels sit above the container black) cannot raise the floor used to test
    the frames that do have bars.
    """
    floors = [
        float(np.percentile(_as_unit_plane(frame), percentile)) for frame in frames
    ]
    return float(min(floors)) if floors else 0.0


def detect_matte(
    gray: np.ndarray,
    *,
    black_floor: float = 0.0,
    tolerance: float = DEFAULT_TOLERANCE,
    min_fraction: float = DEFAULT_MIN_FRACTION,
    max_side_fraction: float = DEFAULT_MAX_SIDE_FRACTION,
    min_active_fraction: float = DEFAULT_MIN_ACTIVE_FRACTION,
) -> MatteCrop:
    """Detect a uniform black matte on two opposite sides of ``gray``.

    A side is a matte when *every* pixel of its border line is within ``tolerance`` of the
    file's black floor. Requiring both opposite sides avoids cropping a title band, a logo
    strip or a one-sided letterbox. The active area must keep at least
    ``min_active_fraction`` of the frame, so a dark picture is never eaten.
    """
    plane = _as_unit_plane(gray)
    height, width = plane.shape
    if height < 8 or width < 8:
        return MatteCrop()

    threshold = float(black_floor) + float(tolerance)
    row_max = plane.max(axis=1)
    col_max = plane.max(axis=0)

    top = 0
    while top < height and row_max[top] <= threshold:
        top += 1
    bottom = 0
    while bottom < height - top and row_max[height - 1 - bottom] <= threshold:
        bottom += 1
    left = 0
    while left < width and col_max[left] <= threshold:
        left += 1
    right = 0
    while right < width - left and col_max[width - 1 - right] <= threshold:
        right += 1

    # A fully black frame is not a matte around a picture: there is no picture.
    if top >= height or left >= width:
        return MatteCrop()

    min_rows = max(2, int(round(min_fraction * height)))
    min_cols = max(2, int(round(min_fraction * width)))

    if not (top >= min_rows and bottom >= min_rows):
        top = bottom = 0
    if not (left >= min_cols and right >= min_cols):
        left = right = 0

    if top + bottom > max_side_fraction * height:
        top = bottom = 0
    if left + right > max_side_fraction * width:
        left = right = 0

    crop = MatteCrop(top=top, bottom=bottom, left=left, right=right)
    if crop.is_empty:
        return MatteCrop()

    active_height = height - top - bottom
    active_width = width - left - right
    if (
        active_height < min_active_fraction * height
        or active_width < min_active_fraction * width
    ):
        return MatteCrop()
    return crop


def crop_by_fractions(frame: np.ndarray, fractions: dict | None) -> np.ndarray:
    """Crop ``frame`` using resolution-independent matte fractions.

    Fractions come from the analysis frame, but the geometry is the same as the decoded
    frame, so the same crop applies to a full-resolution PNG or a thumbnail. An empty or
    malformed mapping returns the frame unchanged.
    """
    if not fractions:
        return frame
    height, width = frame.shape[:2]
    try:
        top = int(round(float(fractions["top"]) * height))
        bottom = int(round(float(fractions["bottom"]) * height))
        left = int(round(float(fractions["left"]) * width))
        right = int(round(float(fractions["right"]) * width))
    except (KeyError, TypeError, ValueError):
        return frame
    top = max(0, min(top, height - 1))
    bottom = max(0, min(bottom, height - top - 1))
    left = max(0, min(left, width - 1))
    right = max(0, min(right, width - left - 1))
    if top == bottom == left == right == 0:
        return frame
    return frame[top : height - bottom, left : width - right]


def dominant_crop(crops: Iterable[MatteCrop]) -> MatteCrop:
    """Return the most frequent crop (deterministic tie-break, largest area first).

    Used to turn the per-frame detections of a shot into one stable crop for delivery.
    """
    items = list(crops)
    if not items:
        return MatteCrop()
    counts: dict[tuple[int, int, int, int], int] = {}
    for crop in items:
        counts[crop.key] = counts.get(crop.key, 0) + 1
    best_key = max(
        counts,
        key=lambda key: (counts[key], -(key[0] + key[1] + key[2] + key[3]), key),
    )
    return MatteCrop(*best_key)
