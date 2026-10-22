"""Mask utilities. Masks are 2-D bool arrays; points are always (x, y)."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

Point = tuple[float, float]
Polygon = list[tuple[float, float]]
Scale = float | tuple[float, float]   # uniform, or (sx, sy) per axis


def _xy_scale(scale: Scale) -> np.ndarray:
    return np.array(scale if isinstance(scale, tuple) else (scale, scale), np.float64)


def as_u8(mask: np.ndarray) -> np.ndarray:
    return mask.astype(np.uint8) * 255


def area(mask: np.ndarray) -> int:
    return int(np.count_nonzero(mask))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 0.0


def bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """(x, y, w, h) of the mask, or None if empty."""
    # boundingRect is ~10x faster than np.nonzero on a mostly empty frame.
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    if w == 0:
        return None
    return int(x), int(y), int(w), int(h)


def centroid(mask: np.ndarray) -> Point | None:
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    if m["m00"] == 0:
        return None
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


def orientation_deg(mask: np.ndarray, scale: Scale = 1.0) -> float | None:
    """Major-axis angle from second moments, degrees in (-90, 90], image coords (y down).

    `scale` maps mask coords to output coords; with sx != sy the moments are
    scaled before taking the angle, since a non-uniform stretch rotates the axis.
    """
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    if m["m00"] == 0:
        return None
    sx, sy = _xy_scale(scale)
    mu20, mu02, mu11 = m["mu20"] * sx * sx, m["mu02"] * sy * sy, m["mu11"] * sx * sy
    return float(np.degrees(0.5 * np.arctan2(2 * mu11, mu20 - mu02)))


def equivalent_radius(mask: np.ndarray) -> float:
    return float(np.sqrt(area(mask) / np.pi))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill holes, working only on the mask's bounding box (+1 px border so
    the outside stays connected): the flake is small, the frame is not."""
    b = bbox(mask)
    if b is None:
        return mask.astype(bool)
    x, y, w, h = b
    H, W = mask.shape
    x0, y0, x1, y1 = max(0, x - 1), max(0, y - 1), min(W, x + w + 1), min(H, y + h + 1)
    out = mask.astype(bool)
    out[y0:y1, x0:x1] = binary_fill_holes(out[y0:y1, x0:x1])
    return out


def _labels(mask: np.ndarray) -> tuple[int, np.ndarray]:
    return cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)


def component_at(mask: np.ndarray, point: Point) -> np.ndarray:
    """Connected component containing `point`; empty if the point is off the mask."""
    x, y = int(round(point[0])), int(round(point[1]))
    h, w = mask.shape
    if not (0 <= x < w and 0 <= y < h) or not mask[y, x]:
        return np.zeros_like(mask, dtype=bool)
    _, labels = _labels(mask)
    return labels == labels[y, x]


def component_best_overlap(mask: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Connected component of `mask` with the largest overlap with `reference`."""
    n, labels = _labels(mask)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    counts = np.bincount(labels[reference & mask], minlength=n)
    counts[0] = 0
    if counts.max() == 0:
        return np.zeros_like(mask, dtype=bool)
    return labels == int(np.argmax(counts))


def _ellipse(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def erode(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    return cv2.erode(mask.astype(np.uint8), _ellipse(radius)).astype(bool)


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    return cv2.dilate(mask.astype(np.uint8), _ellipse(radius)).astype(bool)


def to_polygons(mask: np.ndarray, scale: Scale = 1.0) -> list[Polygon]:
    """Outer contours as polygons, coordinates multiplied by `scale` (or (sx, sy)).

    Scaling is about pixel centres ((x + 0.5) * s - 0.5) so a processing-scale
    outline lands on the same physical spot at full resolution.
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        pts = c.reshape(-1, 2).astype(np.float64)
        if scale != 1.0:
            pts = (pts + 0.5) * _xy_scale(scale) - 0.5
        polys.append([(float(x), float(y)) for x, y in pts])
    return polys


def from_polygons(polygons: list[Polygon], shape: tuple[int, int], scale: Scale = 1.0) -> np.ndarray:
    """Rasterise polygons (optionally scaled, same convention as to_polygons)."""
    out = np.zeros(shape, np.uint8)
    pts = []
    for poly in polygons:
        p = np.asarray(poly, np.float64)
        if scale != 1.0:
            p = (p + 0.5) * _xy_scale(scale) - 0.5
        pts.append(np.round(p).astype(np.int32))
    if pts:
        cv2.fillPoly(out, pts, 1)
        cv2.polylines(out, pts, True, 1)  # include boundary pixels, as findContours does
    return out.astype(bool)


def scale_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize to (h, w). Linear interpolation + 0.5 threshold gives smoother
    upscaled edges than nearest neighbour."""
    h, w = shape
    if mask.shape == (h, w):
        return mask.copy()
    r = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return r >= 0.5
