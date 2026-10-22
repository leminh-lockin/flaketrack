"""Processing-scale conversion and the derived images the tracker works on.

Contrast image = frame / local background: thin flakes change reflectance
multiplicatively, so dividing by a heavily blurred copy removes vignetting and
slow illumination changes and leaves the flake's relative contrast.
"""

from __future__ import annotations

import cv2
import numpy as np


def ensure_bgr_u8(img: np.ndarray) -> np.ndarray:
    """Normalise a decoded frame to 3-channel uint8 BGR.

    Backends may hand back grayscale, BGRA or 16-bit frames; everything
    downstream (contrast, flood fill, GrabCut, the video writer) assumes
    8-bit BGR, so the conversion happens once, explicitly, here.
    """
    if img.dtype == np.uint8:
        out = img
    elif img.dtype == np.uint16:
        out = (img.astype(np.float32) * (255.0 / 65535.0) + 0.5).astype(np.uint8)
    elif np.issubdtype(img.dtype, np.floating):
        # Floats are only accepted as [0, 1] intensities; anything else is ambiguous.
        if img.size and (np.nanmin(img) < 0 or np.nanmax(img) > 1):
            raise ValueError("float frames must be in [0, 1]")
        out = (np.nan_to_num(img) * 255.0 + 0.5).astype(np.uint8)
    else:
        raise TypeError(f"unsupported frame dtype {img.dtype}")
    if out.ndim == 2:
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    if out.ndim == 3 and out.shape[2] == 1:
        return cv2.cvtColor(out[..., 0], cv2.COLOR_GRAY2BGR)
    if out.ndim == 3 and out.shape[2] == 4:
        return cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)
    if out.ndim == 3 and out.shape[2] == 3:
        return out
    raise ValueError(f"unsupported frame shape {img.shape}")


def processing_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """(w, h) of the processing frame: longest side <= max_side, never upscaled."""
    s = min(1.0, max_side / max(width, height))
    return max(1, round(width * s)), max(1, round(height * s))


def axis_scales(full_size: tuple[int, int], proc_size: tuple[int, int]) -> tuple[float, float]:
    """(sx, sy) mapping full-res -> processing coords.

    Kept per axis because rounding each side separately makes them differ
    (5440x3648 -> 960x644: sx = 0.176471, sy = 0.176535; a single scale puts
    the bottom edge ~1.3 full-res px off).
    """
    return proc_size[0] / full_size[0], proc_size[1] / full_size[1]


def resize(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize to (w, h); area interpolation when shrinking."""
    h, w = img.shape[:2]
    if (w, h) == tuple(size):
        return img
    interp = cv2.INTER_AREA if size[0] < w else cv2.INTER_LINEAR
    return cv2.resize(img, tuple(size), interpolation=interp)


def contrast_image(frame: np.ndarray, blur_sigma: float, downsample: int = 8) -> np.ndarray:
    """frame / Gaussian-blurred frame, float32, 1.0 = background.

    The blur runs on a 1/downsample copy: a large-sigma blur at full size is
    the most expensive step here, and the background is smooth anyway.
    """
    h, w = frame.shape[:2]
    f = frame.astype(np.float32)
    small = cv2.resize(f, (max(1, w // downsample), max(1, h // downsample)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), max(blur_sigma / downsample, 0.5), borderType=cv2.BORDER_REFLECT)
    background = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return f / np.maximum(background, 1.0)


def contrast_to_u8(contrast: np.ndarray, levels_per_percent: float = 4.0) -> np.ndarray:
    """Map contrast to uint8: 1.0 -> 128, each 1% -> `levels_per_percent` grey levels."""
    return np.clip(128 + (contrast - 1.0) * (100 * levels_per_percent), 0, 255).astype(np.uint8)


def edge_image(frame: np.ndarray, pre_blur_sigma: float = 1.0, norm_percentile: float = 99.0) -> np.ndarray:
    """Colour gradient magnitude in [0, 1], float32.

    Sobel per channel, magnitudes combined over channels so a hue-only edge
    still registers. Normalised by a high percentile rather than the max so a
    single bright speck does not squash everything else.
    """
    f = frame.astype(np.float32)
    if pre_blur_sigma > 0:
        f = cv2.GaussianBlur(f, (0, 0), pre_blur_sigma)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    mag2 = gx * gx + gy * gy
    mag = np.sqrt(mag2.sum(axis=2) if mag2.ndim == 3 else mag2)
    ref = float(np.percentile(mag, norm_percentile))
    return np.clip(mag / max(ref, 1e-6), 0, 1).astype(np.float32)
