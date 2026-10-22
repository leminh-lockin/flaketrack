"""Mask refiners: re-fit the motion-predicted mask to the current frame.

Interface: init(frame_small, mask) once, then update(frame_small, predicted)
-> (mask, info) per frame. frame_small is the processing-scale BGR frame.
info["status"] is one of:
  "refined"  a new mask was fitted to the image
  "skipped"  intentionally not run this frame (refine.every); mask = prediction
  "off"      motion-only refiner; mask = prediction
  "failed"   should have run but could not; mask = prediction, not evidence
sam2 will live in refine_sam2.py (lazy torch import), not here.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from . import masks
from .preprocess import contrast_image

# GrabCut fits 5-component GMMs per side; fewer samples give a degenerate fit.
MIN_SAMPLES = 50


class Refiner:
    name = "base"

    def init(self, frame_small: np.ndarray, mask: np.ndarray) -> None:
        pass

    def update(self, frame_small: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        raise NotImplementedError


class NoneRefiner(Refiner):
    """Motion only: the prediction is the answer."""
    name = "none"

    def update(self, frame_small, predicted):
        return predicted, {"status": "off"}


def stretch_u8(img: np.ndarray, lo_pct: float, hi_pct: float) -> np.ndarray:
    """Per-channel percentile stretch to uint8.

    The flake may be only a few % from the substrate; stretching the crop's
    own range gives GrabCut's colour model the full 0-255 to work with.
    """
    flat = img.reshape(-1, img.shape[2])
    lo = np.percentile(flat, lo_pct, axis=0)
    hi = np.percentile(flat, hi_pct, axis=0)
    out = (img - lo) * (255.0 / np.maximum(hi - lo, 1e-6))
    return np.clip(out, 0, 255).astype(np.uint8)


class ClassicalRefiner(Refiner):
    """GrabCut seeded by the motion prediction.

    The colour model is relearnt every frame from the trimap, so it adapts
    when the flake changes colour at stamp contact; the trimap keeps it near
    the predicted outline.
    """
    name = "classical"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.rc = cfg["refine"]
        self.n = 0

    def init(self, frame_small, mask):
        self.n = 0

    def update(self, frame_small, predicted):
        self.n += 1
        if not predicted.any():
            return predicted, {"status": "failed", "why": "empty prediction"}
        if self.n % max(1, self.rc["every"]):
            return predicted, {"status": "skipped"}
        t0 = time.perf_counter()
        rc = self.rc
        sure_fg = masks.erode(predicted, rc["fg_erode_px"])
        ring = masks.dilate(predicted, rc["bg_dilate_px"])

        x, y, w, h = masks.bbox(ring)
        pad = rc["crop_margin_px"]
        H, W = predicted.shape
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        sl = (slice(y0, y1), slice(x0, x1))

        gc = np.full((y1 - y0, x1 - x0), cv2.GC_BGD, np.uint8)
        gc[ring[sl]] = cv2.GC_PR_BGD
        gc[predicted[sl]] = cv2.GC_PR_FGD
        gc[sure_fg[sl]] = cv2.GC_FGD
        n_fg = int(np.count_nonzero((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)))
        if n_fg < MIN_SAMPLES or gc.size - n_fg < MIN_SAMPLES:
            return predicted, {"status": "failed", "why": f"too few samples (fg {n_fg})"}

        # Contrast on a slightly larger window than the crop would be better
        # for the background estimate, but the full frame is cheap enough
        # (blur runs at 1/8 size) and has no crop-edge effects.
        cc = self.cfg["contrast"]
        con = contrast_image(frame_small, cc["blur_sigma"], cc["downsample"])
        img = stretch_u8(con[sl], *rc["stretch_percentiles"])

        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(img, gc, None, bgd, fgd, rc["grabcut_iters"], cv2.GC_INIT_WITH_MASK)
        except cv2.error as e:
            return predicted, {"status": "failed", "why": f"grabcut error: {str(e.err)[:40]}"}

        fg = np.zeros_like(predicted)
        fg[sl] = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
        fg = masks.fill_holes(masks.component_best_overlap(fg, predicted))
        if rc["open_px"] > 0:
            # Opening removes one-pixel spurs GrabCut leaves along noisy edges.
            fg = masks.dilate(masks.erode(fg, rc["open_px"]), rc["open_px"])
            fg = masks.component_best_overlap(fg, predicted)
        if not fg.any():
            return predicted, {"status": "failed", "why": "grabcut found no flake"}
        return fg, {"status": "refined", "time_s": round(time.perf_counter() - t0, 4)}


def make_refiner(name: str, cfg: dict) -> Refiner:
    if name == "none":
        return NoneRefiner()
    if name == "classical":
        return ClassicalRefiner(cfg)
    raise ValueError(f"unknown refiner {name!r} (choose none or classical)")
