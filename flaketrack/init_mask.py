"""Initial mask of the selected flake on frame 0 (processing scale).

All functions take the processing-scale frame and return (mask, info).
An empty mask means initialisation failed; info["failure"] says why.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import masks
from .preprocess import contrast_image, contrast_to_u8, ensure_bgr_u8

# GrabCut fits 5-component GMMs to each side; with fewer samples than this the
# fit is degenerate (OpenCV raises, or the result is meaningless).
MIN_GRABCUT_SAMPLES = 50


class InitError(ValueError):
    """The selection cannot produce a usable initial mask."""


def contrast_u8_median(frame: np.ndarray, cfg: dict) -> np.ndarray:
    """Median-filtered contrast_u8: the image both init methods segment.

    Working on contrast rather than raw BGR makes faint flakes several grey
    levels apart from the substrate and removes vignetting.
    """
    c = contrast_image(ensure_bgr_u8(frame), cfg["contrast"]["blur_sigma"], cfg["contrast"]["downsample"])
    u8 = contrast_to_u8(c, cfg["contrast"]["levels_per_percent"])
    return cv2.medianBlur(u8, cfg["init"]["median_ksize"])


def _flood(img: np.ndarray, seed_xy: tuple[int, int], seed_colour: np.ndarray, tol: int) -> np.ndarray:
    # FIXED_RANGE compares every pixel to the seed pixel; writing the patch
    # mean into the seed pixel makes the comparison against the mean colour.
    work = img.copy()
    x, y = seed_xy
    work[y, x] = seed_colour
    h, w = img.shape[:2]
    ff = np.zeros((h + 2, w + 2), np.uint8)
    flags = 4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    cv2.floodFill(work, ff, (x, y), 0, (tol,) * 3, (tol,) * 3, flags)
    return ff[1:-1, 1:-1] > 0


def _select_tolerance(img, seed_xy, seed_colour, cfg) -> tuple[np.ndarray, int | None, list]:
    """Grow through the tolerance ladder; keep the last fill before a leak.

    Returns an empty mask (tolerance None) if even the first tolerance leaks:
    that fill is background, and tracking it would be confidently wrong.
    """
    ic = cfg["init"]
    n_px = img.shape[0] * img.shape[1]
    min_area = ic["min_area_frac"] * n_px
    best, best_tol, steps = None, None, []
    for tol in ic["tolerances"]:
        m = _flood(img, seed_xy, seed_colour, tol)
        a = masks.area(m)
        prev = masks.area(best) if best is not None else 0
        # The growth test is skipped while the fill is still tiny: going from a
        # few noise-limited pixels to the flake interior is a big jump too, but
        # not a leak.
        leak = a > ic["max_area_frac"] * n_px or (prev >= min_area and a > ic["max_growth"] * prev)
        steps.append({"tol": tol, "area": a, "leak": bool(leak)})
        if leak:
            break
        best, best_tol = m, tol
    if best is None:
        return np.zeros(img.shape[:2], bool), None, steps
    return best, best_tol, steps


def _grabcut_refine(img: np.ndarray, mask: np.ndarray, cfg: dict) -> tuple[np.ndarray | None, str]:
    """GrabCut in a crop: eroded core = sure fg, beyond dilated ring = sure bg.

    Returns (refined mask, "") or (None, reason) when GrabCut cannot run
    meaningfully; the caller then keeps the flood fill.
    """
    ic = cfg["init"]
    r_eq = masks.equivalent_radius(mask)
    r_in = max(ic["min_ring_px"], round(ic["core_erode_frac"] * r_eq))
    r_out = max(ic["min_ring_px"], round(ic["ring_dilate_frac"] * r_eq))
    core = masks.erode(mask, r_in)
    if not core.any():
        core = masks.erode(mask, 1)
    ring = masks.dilate(mask, r_out)

    x, y, w, h = masks.bbox(ring)
    pad = ic["crop_margin_px"]
    H, W = mask.shape
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    sl = (slice(y0, y1), slice(x0, x1))

    gc = np.full((y1 - y0, x1 - x0), cv2.GC_BGD, np.uint8)
    gc[ring[sl]] = cv2.GC_PR_BGD
    gc[mask[sl]] = cv2.GC_PR_FGD
    gc[core[sl]] = cv2.GC_FGD
    n_fg = int(np.count_nonzero((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)))
    n_bg = gc.size - n_fg
    if n_fg < MIN_GRABCUT_SAMPLES or n_bg < MIN_GRABCUT_SAMPLES:
        return None, f"too few samples (fg {n_fg}, bg {n_bg})"

    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(np.ascontiguousarray(img[sl]), gc, None, bgd, fgd, ic["grabcut_iters"], cv2.GC_INIT_WITH_MASK)
    except cv2.error as e:  # degenerate colour statistics (e.g. a flat crop)
        return None, f"grabcut error: {e.err}"

    out = np.zeros_like(mask)
    out[sl] = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    return masks.fill_holes(masks.component_best_overlap(out, core)), ""


def from_point(frame: np.ndarray, point: tuple[float, float], cfg: dict,
               tolerance: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Flood fill from a click, then GrabCut refinement. `point` is (x, y), processing px.

    tolerance=None walks the tolerance ladder and stops before a leak; an
    explicit value (the GUI's [ / ] keys) floods at exactly that tolerance,
    still refusing a fill larger than init.max_area_frac.
    """
    t0 = time.perf_counter()
    ic = cfg["init"]
    img = contrast_u8_median(frame, cfg)
    h, w = img.shape[:2]
    if not (-0.5 <= point[0] < w - 0.5 and -0.5 <= point[1] < h - 0.5):
        raise InitError(f"point {point} is outside the {w}x{h} processing frame")
    x, y = int(round(point[0])), int(round(point[1]))
    r = ic["seed_patch"] // 2
    patch = img[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
    seed_colour = np.round(patch.reshape(-1, 3).mean(0)).astype(np.uint8)

    if tolerance is None:
        flood, tol, steps = _select_tolerance(img, (x, y), seed_colour, cfg)
        failure = "flood fill leaks at the smallest tolerance (click on background?)"
    else:
        flood, tol = _flood(img, (x, y), seed_colour, int(tolerance)), int(tolerance)
        steps = [{"tol": tol, "area": masks.area(flood)}]
        failure = f"flood fill at tolerance {tol} covers more than {ic['max_area_frac']:.0%} of the frame"
        if masks.area(flood) > ic["max_area_frac"] * h * w:
            flood, tol = np.zeros_like(flood), None
    info: dict[str, Any] = {"method": "point", "point_proc": [x, y], "seed_colour": seed_colour.tolist(),
                            "tolerance": tol, "tolerance_auto": tolerance is None, "flood_steps": steps}
    if tol is None:
        info.update(failure=failure, area_proc=0, time_s=round(time.perf_counter() - t0, 3))
        return flood, info

    flood = masks.fill_holes(flood)
    refined, why = _grabcut_refine(img, flood, cfg)
    gc_iou = masks.iou(refined, flood) if refined is not None else 0.0
    use_gc = refined is not None and gc_iou >= ic["min_grabcut_iou"]
    mask = refined if use_gc else flood
    info.update({
        "flood_area": masks.area(flood),
        "grabcut_iou_vs_flood": round(gc_iou, 4),
        "grabcut_skipped": why or None,
        "used_grabcut": bool(use_gc),
        "area_proc": masks.area(mask),
        "time_s": round(time.perf_counter() - t0, 3),
    })
    return mask, info


def clip_box(box: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    """Intersect (x, y, w, h) with the image; raise if nothing usable is left."""
    x, y, w, h = box
    if w <= 0 or h <= 0:
        raise InitError(f"box {box} has non-positive size")
    x0, y0 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
    x1, y1 = min(width, int(np.ceil(x + w))), min(height, int(np.ceil(y + h)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise InitError(f"box {box} does not overlap the {width}x{height} frame (or is < 2 px)")
    return x0, y0, x1 - x0, y1 - y0


def from_box(frame: np.ndarray, box: tuple[float, float, float, float], cfg: dict) -> tuple[np.ndarray, dict[str, Any]]:
    """GrabCut with a rectangle. `box` is (x, y, w, h), processing px."""
    t0 = time.perf_counter()
    img = contrast_u8_median(frame, cfg)
    H, W = img.shape[:2]
    x, y, bw, bh = clip_box(box, W, H)
    # Crop with a margin: GrabCut models the background from pixels outside
    # the rect, and running on the whole frame is needlessly slow.
    m = round(cfg["init"]["box_margin_frac"] * max(bw, bh)) + 2
    x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(W, x + bw + m), min(H, y + bh + m)
    n_bg = (x1 - x0) * (y1 - y0) - bw * bh
    if n_bg < MIN_GRABCUT_SAMPLES:
        raise InitError(f"box {box} leaves only {n_bg} background pixels; draw it tighter around the flake")

    crop = np.ascontiguousarray(img[y0:y1, x0:x1])
    gc = np.zeros(crop.shape[:2], np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(crop, gc, (x - x0, y - y0, bw, bh), bgd, fgd, cfg["init"]["grabcut_iters"],
                    cv2.GC_INIT_WITH_RECT)
    except cv2.error as e:
        raise InitError(f"GrabCut failed on box {box}: {e.err}") from e

    fg = np.zeros((H, W), bool)
    fg[y0:y1, x0:x1] = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    centre = np.zeros_like(fg)
    centre[y + bh // 4:y + bh - bh // 4 + 1, x + bw // 4:x + bw - bw // 4 + 1] = True
    mask = masks.fill_holes(masks.component_best_overlap(fg, centre))
    info: dict[str, Any] = {"method": "box", "box_proc": [x, y, bw, bh], "area_proc": masks.area(mask),
                            "time_s": round(time.perf_counter() - t0, 3)}
    if not mask.any():
        info["failure"] = "GrabCut found no foreground in the box centre"
    return mask, info


def from_file(path: str | Path, proc_shape: tuple[int, int], full_shape: tuple[int, int]) -> tuple[np.ndarray, dict[str, Any]]:
    """Mask image at full resolution of frame 0; any non-zero pixel = flake.

    Read unchanged so 16-bit and 0/1 masks keep their values. Colour masks
    are accepted only if all colour channels are equal (a grey mask saved as
    RGB); an alpha channel is ignored.
    """
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        colour = m[..., :3]
        if not (np.array_equal(colour[..., 0], colour[..., 1]) and np.array_equal(colour[..., 0], colour[..., 2])):
            raise InitError(f"mask {path} has differing colour channels; save it as single-channel")
        m = colour[..., 0]
    if m.shape != tuple(full_shape):
        raise InitError(f"mask {path} is {m.shape[1]}x{m.shape[0]}, video frame is "
                        f"{full_shape[1]}x{full_shape[0]}")
    mask = masks.scale_mask(m > 0, proc_shape)
    info: dict[str, Any] = {"method": "file", "path": str(path), "area_proc": masks.area(mask)}
    if not mask.any():
        info["failure"] = "mask file is empty"
    return mask, info
