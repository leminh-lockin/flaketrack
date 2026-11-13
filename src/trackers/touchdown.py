"""Zoomed-out touchdown detector (Stacking App view of the whole stamp dome).

At low magnification the interference rings around the contact are too fine
to resolve, so the ring-based stamp tracker (stamp.py) sees nothing. What is
visible is the contact itself: the touched-down part of the dome turns much
brighter (yellow) than the rest, grows as the stamp is pressed and shrinks
back to nothing at lift-off.

Per frame, at processing scale, a pixel counts as contact when it is
  - brighter than its own reference value by `delta_ref` (it changed), and
  - brighter than `delta_global` above the reference's bright end (the
    99.5th percentile of the region): it is not just a shade change of the
    dome but brighter than anything that was there before touchdown.
The largest blob above `min_area_frac` of the region is the contact.

The reference is the view before touchdown. It follows slow changes (focus,
lamp drift) through an EMA, except in pixels that are already brighter, so a
growing contact is never absorbed into it. When the image shifts (the XY
stage moving) the comparison is meaningless: the frame is reported as
uncertain ("stage_moving") and the reference restarts once the view is still.

Region: if the frame shows the Stacking App's green box, only its inside is
used (the app's panels, cursor and box lines are not the sample). Otherwise
the whole frame is used, minus a small border.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import register
from .base import BaseTracker, TrackResult


@dataclass
class TouchdownParams:
    proc_width: int = 640
    blur_sigma: float = 2.0
    delta_ref: float = 12.0          # L units (0..255): brighter than its own reference
    delta_global: float = 10.0       # L units above the reference's 99.5th percentile
    min_area_frac: float = 0.002     # of the region; smaller = cursor, noise
    ref_alpha: float = 0.05          # reference EMA per processed frame (when not brighter)
    move_px: float = 1.5             # proc px of image shift between frames = stage moving
    settle_frames: int = 3           # still frames before a new reference is taken
    roi_inset_px: int = 6            # full-res px kept clear of the green box lines
    velocity_lag_s: float = 0.3
    velocity_tau_s: float = 0.2


def find_green_box(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """The Stacking App's green ROI rectangle (x, y, w, h), or None."""
    b, g, r = cv2.split(frame)
    m = ((g > 150) & (r < 120) & (b < 120)).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = frame.shape[:2]
    best = None
    for c in cs:
        x, y, w, h = cv2.boundingRect(c)
        # a hollow rectangle: big, and its outline pixels are few for its size
        if w * h < 0.05 * W * H or w < 50 or h < 50:
            continue
        if cv2.contourArea(c) > 0.2 * w * h and m[y:y + h, x:x + w].mean() > 0.2:
            continue                                   # a filled green thing, not a box
        if best is None or w * h > best[2] * best[3]:
            best = (x, y, w, h)
    return best


def _shift(a: np.ndarray, b: np.ndarray) -> float:
    (dx, dy), _ = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32))
    return float(np.hypot(dx, dy))


class TouchdownTracker(BaseTracker):
    def __init__(self, fps: float = 30.0, frame_step: int = 1, params: TouchdownParams | None = None,
                 roi: tuple[int, int, int, int] | None = None):
        self.fps = fps
        self.frame_step = frame_step
        self.p = params or TouchdownParams()
        self.roi_given = roi
        self.status = "no_contact_observed"
        self.diagnostics: dict = {}
        self.init_result: TrackResult | None = None
        self._reset()

    @property
    def name(self) -> str:
        return "touchdown"

    def _reset(self) -> None:
        self._idx = 0.0
        self.roi = None
        self._scale = 1.0
        self._ref = None            # float32 L, processing scale
        self._ref_hi = None
        self._prev_gray = None
        self._still = 0
        self._hist: list[tuple[float, float]] = []   # (frame idx, equivalent radius full px)
        self._vel = None
        self._last_idx = None

    # ------------------------------------------------------------ interface
    def init(self, frame: np.ndarray, point: tuple[int, int] | None = None) -> None:
        self._reset()
        box = None
        if self.roi_given is not None:
            self.roi = self.roi_given
        else:
            box = find_green_box(frame)
            H, W = frame.shape[:2]
            if box is not None:
                x, y, w, h = box
                k = self.p.roi_inset_px
                self.roi = (x + k, y + k, max(1, w - 2 * k), max(1, h - 2 * k))
            else:
                k = max(4, round(0.01 * W))
                self.roi = (k, k, W - 2 * k, H - 2 * k)
        self.diagnostics = {"roi": list(map(int, self.roi)), "roi_source":
                            "given" if self.roi_given else ("green_box" if box is not None else "frame")}
        self.init_result = self._process(frame)

    def update(self, frame: np.ndarray) -> TrackResult | None:
        return self.step(frame, self._idx + self.frame_step)

    def step(self, frame: np.ndarray, frame_idx: float) -> TrackResult | None:
        if not np.isfinite(frame_idx) or frame_idx <= self._idx:
            raise ValueError("frame_idx must increase strictly; call init to restart")
        self._idx = frame_idx
        return self._process(frame)

    # ------------------------------------------------------------ core
    def _prepare(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y, w, h = self.roi
        crop = frame[y:y + h, x:x + w]
        self._scale = max(1.0, w / self.p.proc_width)
        small = cv2.resize(crop, (max(8, round(w / self._scale)), max(8, round(h / self._scale))),
                           interpolation=cv2.INTER_AREA) if self._scale > 1 else crop
        small = cv2.GaussianBlur(small, (0, 0), self.p.blur_sigma)
        L = cv2.cvtColor(small, cv2.COLOR_BGR2Lab)[..., 0].astype(np.float32)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return L, gray

    def _set_reference(self, L: np.ndarray) -> None:
        self._ref = L.copy()
        self._ref_hi = float(np.percentile(L, 99.5))

    def _none(self, status: str, reason: str) -> None:
        self.status = status
        self.diagnostics.update(status=status, reason=reason)
        self._hist, self._vel = [], None
        return None

    def _process(self, frame: np.ndarray) -> TrackResult | None:
        p = self.p
        L, gray = self._prepare(frame)
        moving = self._prev_gray is not None and self._prev_gray.shape == gray.shape \
            and _shift(self._prev_gray, gray) > p.move_px
        self._prev_gray = gray
        if moving:
            self._still = 0
            self._ref = None
            return self._none("uncertain", "stage_moving")
        self._still += 1
        if self._ref is None:
            if self._still < p.settle_frames and self._last_idx is not None:
                return self._none("uncertain", "settling")
            self._set_reference(L)
        self._last_idx = self._idx

        brighter = L - self._ref
        cand = (brighter > p.delta_ref) & (L > self._ref_hi + p.delta_global)
        # Follow slow drift everywhere that is not brightening.
        calm = brighter < 0.5 * p.delta_ref
        self._ref[calm] += p.ref_alpha * (L[calm] - self._ref[calm])

        m = cand.astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        min_area = p.min_area_frac * m.size
        if n <= 1 or stats[1:, cv2.CC_STAT_AREA].max() < min_area:
            return self._none("no_contact_observed", "no_bright_region")
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        blob = (lab == i).astype(np.uint8)
        cs, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        filled = np.zeros_like(blob)
        cv2.drawContours(filled, [c], -1, 1, cv2.FILLED)          # holes are contact too

        s, (x0, y0) = self._scale, self.roi[:2]
        poly = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(np.float64) * s + [x0, y0]
        area = float(filled.sum()) * s * s
        H, W = frame.shape[:2]
        full = np.zeros((H, W), np.uint8)
        cv2.fillPoly(full, [np.round(poly).astype(np.int32)], 1)
        bx, by, bw, bh = cv2.boundingRect(np.round(poly).astype(np.int32))
        mom = cv2.moments(filled, binaryImage=True)
        center = (mom["m10"] / mom["m00"] * s + x0, mom["m01"] / mom["m00"] * s + y0)

        # Front velocity: change of the equivalent radius, lagged and smoothed.
        r = float(np.sqrt(area / np.pi))
        lag = p.velocity_lag_s * self.fps
        base = next(((i0, r0) for i0, r0 in reversed(self._hist) if self._idx - i0 >= lag), None)
        if base is None and self._hist:
            base = self._hist[0]
        raw_v = None
        if base is not None and self._idx > base[0]:
            raw_v = (r - base[1]) / ((self._idx - base[0]) / self.fps)
            if self._vel is None:
                self._vel = raw_v
            else:
                dt = (self._idx - self._hist[-1][0]) / self.fps     # real elapsed time (live skips frames)
                k = 1.0 - np.exp(-dt / p.velocity_tau_s)
                self._vel = (1 - k) * self._vel + k * raw_v
        self._hist = [(i0, r0) for i0, r0 in self._hist if i0 >= self._idx - 2 * lag] + [(self._idx, r)]

        contrast = float(np.median(brighter[filled.astype(bool)]))
        self.status = "contact"
        self.diagnostics.update(status="contact", reason="bright_region", contrast=round(contrast, 1))
        info = {
            "contact_area_px": area,
            "area_method": "brightness_blob",
            "velocity_method": "equivalent_radius",
            "front_velocity_px_per_s": None if self._vel is None else float(self._vel),
            "front_velocity_raw_px_per_s": raw_v,
            "boundary": np.round(poly).astype(int).tolist(),
            "contrast_L": round(contrast, 1),
            "roi": list(map(int, self.roi)),
        }
        conf = float(np.clip(contrast / (3 * p.delta_ref), 0, 1))
        return TrackResult(bbox=(bx, by, bw, bh), center=center, confidence=conf, mask=full, info=info)


@register("touchdown")
def _make(fps: float = 30.0, frame_step: int = 1, params: TouchdownParams | None = None,
          roi: tuple[int, int, int, int] | None = None) -> TouchdownTracker:
    return TouchdownTracker(fps=fps, frame_step=frame_step, params=params, roi=roi)
