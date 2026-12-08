"""What the tracked flake LOOKS like, used to keep the track on it.

Two jobs, both independent of the camera-motion estimate:

1. AppearanceLock.locate - find the flake near its predicted position by
   normalised cross-correlation of a remembered image patch. On fast scans
   (recording 4: 10 fps, tens of pixels per frame) the feature-based motion
   estimate can be off by more than a tiny flake's own size; the network then
   outlines whatever sits at the wrong spot. The patch is high-pass filtered so
   slow brightness/tint changes (vignetting, interference rings sweeping across a
   stamp video) do not drive the match.

2. signature / same_flake - the flake's colour change against its local
   background (I/background - 1 per channel). An outline whose inside does not
   show that change is empty substrate or a different flake, whatever the
   network's confidence.
"""
from __future__ import annotations

import cv2
import numpy as np

from .refine import fit_background


def highpass(img: np.ndarray, sigma: float) -> np.ndarray:
    f = img.astype(np.float32)
    return f - cv2.GaussianBlur(f, (0, 0), sigma)


class AppearanceLock:
    def __init__(self, min_score: float = 0.5):
        self.min_score = min_score
        self.first: tuple[np.ndarray, np.ndarray] | None = None  # (patch, centroid offset in patch)
        self.last: tuple[np.ndarray, np.ndarray] | None = None
        self.sigma = 4.0

    def store(self, frame: np.ndarray, mask: np.ndarray, first: bool = False) -> None:
        ys, xs = np.nonzero(mask)
        if not len(xs):
            return
        ext = max(np.ptp(xs), np.ptp(ys)) + 1
        pad = int(max(8, 0.5 * ext))
        H, W = mask.shape
        x0, y0 = xs.min() - pad, ys.min() - pad
        x1, y1 = xs.max() + pad + 1, ys.max() + pad + 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H or ext > 150:
            return  # touching the frame edge, or big enough that the network alone is reliable
        if first:
            self.sigma = float(max(3.0, 0.6 * ext))
        patch = highpass(frame[y0:y1, x0:x1], self.sigma)
        off = np.array([xs.mean() - x0, ys.mean() - y0])
        if first or self.first is None:
            self.first = (patch, off)
        self.last = (patch, off)

    def locate(self, frame: np.ndarray, centre: np.ndarray, radius: float, first_only: bool = False,
               min_score: float | None = None) -> tuple[np.ndarray | None, float]:
        """Best position of the flake's centroid within `radius` px of `centre`
        (None if no reliable match). Sub-pixel. `first_only` matches against the
        patch from the user's click only: a wide search must not follow a
        recent patch that may already show a look-alike neighbour."""
        best, best_s = None, -1.0
        H, W = frame.shape[:2]
        for ref in ((self.first,) if first_only else (self.first, self.last)):
            if ref is None:
                continue
            patch, off = ref
            ph, pw = patch.shape[:2]
            r = int(np.ceil(radius))
            x0 = int(round(centre[0] - off[0])) - r
            y0 = int(round(centre[1] - off[1])) - r
            x1, y1 = x0 + pw + 2 * r, y0 + ph + 2 * r
            if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
                continue
            region = highpass(frame[y0:y1, x0:x1], self.sigma)
            res = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
            _, s, _, (mx, my) = cv2.minMaxLoc(res)
            if s <= best_s:
                continue
            dx = dy = 0.0
            if 0 < mx < res.shape[1] - 1:
                a, b, c = res[my, mx - 1], res[my, mx], res[my, mx + 1]
                den = a - 2 * b + c
                dx = 0.5 * (a - c) / den if den < 0 else 0.0
            if 0 < my < res.shape[0] - 1:
                a, b, c = res[my - 1, mx], res[my, mx], res[my + 1, mx]
                den = a - 2 * b + c
                dy = 0.5 * (a - c) / den if den < 0 else 0.0
            best_s = float(s)
            best = np.array([x0 + mx + dx + off[0], y0 + my + dy + off[1]])
        if best is None or best_s < (self.min_score if min_score is None else min_score):
            return None, max(best_s, 0.0)
        return best, best_s


def signature(frame: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Median colour change (I/background - 1, per channel) inside `mask`."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return None
    ext = max(np.ptp(xs), np.ptp(ys)) + 1
    pad = int(max(12, 1.5 * ext))
    H, W = mask.shape
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(W, xs.max() + pad + 1), min(H, ys.max() + pad + 1)
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    m = mask[y0:y1, x0:x1]
    bg = fit_background(roi, m, ring_px=max(6, 0.8 * ext))
    if bg is None:
        return None
    core = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 if m.sum() > 20 else m
    if core.sum() < 2:
        core = m
    return np.median(roi[core] / bg[core] - 1.0, 0)


def same_flake(sig: np.ndarray | None, ref: np.ndarray | None) -> float:
    """1 = same colour change as the remembered flake, 0 = none / different.
    Combines direction (cosine) and strength (log ratio of magnitudes)."""
    if sig is None or ref is None:
        return 1.0  # cannot tell: do not veto
    nr, ns = float(np.linalg.norm(ref)), float(np.linalg.norm(sig))
    if nr < 0.01:
        return 1.0  # the remembered flake itself is below ~1 % contrast: no basis to judge
    if ns < 1e-6:
        return 0.0
    cos = float(sig @ ref) / (nr * ns)
    mag = float(np.exp(-abs(np.log(ns / nr))))
    return max(0.0, cos) * mag
