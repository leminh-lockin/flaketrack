"""Stamp contact-region tracker (deliverable 2), registered as "stamp".

What it tracks: the region where the PDMS/PC stamp is in contact with the
chip. In our videos that region is optically *uniform* (no air gap, so no
fringes) and is bounded on its outside by Newton's-ring fringes from the
air wedge around it. The innermost fringe is the sharpest and most vivid
one; further out the fringes get finer and fade. So, per frame:

  1. Gradient magnitude of the blurred Lab image. Fringes, flake edges
     and the field-stop edge are bright; uniform areas are dark.
  2. Uniform areas (low gradient) inside the illuminated field are split
     into connected components; holes are filled because flakes and dust
     inside the contact region are not "outside" it.
  3. Each component is scored as a contact region by walking outward along
     the normal from each point of its free boundary and finding the
     gradient peaks on that line:
       ring_frac - fraction of the free boundary whose outward colour
                   profile oscillates (fringes) rather than stepping once
                   (a flake edge). This separates the contact region from
                   big uniform flakes.
       chirp     - among those, the fraction whose fringe spacing shrinks
                   outward. The air gap steepens away from the contact
                   region, so fringes get finer going out from contact and
                   coarser going out from the far, non-contact side. This
                   picks the right side of the ring system even when the
                   front is too straight to have a usable curvature.
       concave   - whether the region's centroid lies on the concave side
                   of a circle fitted to its ring-facing boundary. The
                   contact region is convex. Used as a x0.2-1 factor rather
                   than a hard gate: partial fronts can fit poorly.
     Boundary pixels against the field stop or frame edge are "clipped",
     not "free": the contact region is often larger than the field, and
     the ellipse is fitted to the ring-facing boundary only. Slivers of
     uniform colour between two fringes are rejected by inscribed radius.
  4. Across frames the region is tracked with hysteresis (a higher score to
     acquire than to keep) and a plausibility gate on area change and
     overlap with the previous region. Implausible jumps are rejected; too
     many consecutive rejections and the tracker reports lost (None).

The accuracy pipeline adds secondary-scale agreement, a small beam of competing
regions, native normal-profile refinement, and motion-reference diagnostics.

Here the rings are the signal. In flake tracking they are the main
distractor - opposite roles, same physics.

Processing scale: frames are downscaled to `proc_width` (default 768).
That is deliberately different from the thin-flake rule (crop, never
downscale): the contact region is hundreds of pixels across at that scale
and its fringes are the largest-scale structure in the frame.

Outputs per frame (TrackResult): bbox / mask of the visible contact region,
center of the fitted ellipse (or of the region when the free boundary is
too short or too straight for an ellipse), confidence from the score and
temporal agreement. When only an arc of a large contact region is in view
the ellipse centre can lie outside the frame; that is the physical centre
estimate, while bbox and mask describe only the visible part. TrackResult.info carries contact_area_px,
front_velocity_px_per_s and the ellipse, all in full-resolution pixels.

`detect_contact_onset(video)` and `scan_contact(video)` run the same
per-frame detector without a click, for the flake tracker (re-estimate the
contrast reference at contact) and for finding events in long recordings.
"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterator, Protocol

import cv2
import numpy as np

from . import register
from .base import BaseTracker, TrackResult
from .stamp_geometry import mask_iou, refine_boundary, substrate_motion, warp_mask


# --------------------------------------------------------------------------
# Parameters. One set for every clip - no per-clip tuning.
# Gradient values are in Lab units per processing-scale pixel after blur.
# --------------------------------------------------------------------------
@dataclass
class StampParams:
    proc_width: int = 768
    blur_sigma: float = 1.5          # denoise before the gradient
    grad_sigma: float = 3.0          # smooth the gradient into bands
    edge_thresh: float = 1.0         # Gs above this = structure, below = uniform
    field_rel: float = 0.3           # illuminated field = gray > field_rel * p99
    field_blur: float = 12.0         # wide enough that a dark fringe cannot split the field
    field_erode_px: int = 14         # stay clear of the field-stop edge glow
    min_field_frac: float = 0.2      # less lit than this = blackout frame
    min_area_frac: float = 0.004     # of the field (keeping; acquiring needs acquire_area_frac)
    min_free_frac: float = 0.15      # part of boundary that is not field edge
    min_free_pts: int = 25
    min_inscribed_px: float = 10.0   # slivers between two fringes are thinner
    # Fringe profiles along the outward normal of the free boundary
    profile_len: int = 80            # px at processing scale
    profile_every: int = 3           # sample every Nth boundary pixel
    peak_prom_abs: float = 0.3       # Lab/px
    peak_prom_rel: float = 0.15      # of the profile's max
    min_peaks: int = 3               # peaks needed to measure a fringe spacing trend
    edge_skip_px: int = 6            # the region's own boundary edge is not a fringe
    osc_ratio: float = 2.5           # colour path length / max excursion: >this = oscillating
    min_ring_pts: int = 15
    min_chirp_pts: int = 10
    # score = ring_term * chirp_term * (floor + (1-floor) * concave_term), each 0..1
    ring_lo: float = 0.35            # fraction of free boundary that faces rings
    ring_hi: float = 0.6
    chirp_lo: float = 0.4            # fraction of ring profiles whose fringe
    chirp_hi: float = 0.6            # spacing shrinks outward (contact side)
    concave_hi: float = 0.25         # (R - |centroid - circle centre|) / R for full credit
    flat_radius: float = 4.0         # ring arc radius > this x frame diagonal = straight
    flat_sagitta_px: float = 8.0     # arc bows less than this from its chord = no usable curvature
    flat_concave: float = 0.75       # concave_term for a straight front (no curvature info)
    concave_floor: float = 0.2       # score multiplier when the region is on the convex side
    acquire_score: float = 0.35
    acquire_area_frac: float = 0.015 # of the field; small clutter between flakes can look
                                     # ring-faced, real contact is large when first picked up
    keep_score: float = 0.12
    # temporal gate, per second of video
    max_area_rate: float = 1.5       # |d ln(area)/dt|, 1/s
    area_slack: float = 0.15         # plus this much ln-area regardless of dt
    min_overlap: float = 0.3         # |new & prev| / min(|new|,|prev|)
    max_miss_s: float = 0.5
    velocity_lag_s: float = 0.3      # compare the front with where it was this long ago
    velocity_tau_s: float = 0.2      # EMA time constant for the reported velocity
    # Accuracy pipeline; all distances below are processing pixels unless named otherwise.
    # Thin channels cut into the region by texture inside the contact (a row of
    # trapped bubbles, scratches) are filled when their colour matches the
    # region; fringe pockets around trapped particles differ in colour and stay.
    channel_close_px: int = 11       # closing radius, processing px; 0 = off
    channel_max_delta_e: float = 12.0
    refine_native: bool = True
    refine_max_points: int = 600
    refine_radius_proc: float = 12.0
    refine_arc_distance_px: float = 5.0
    refine_min_gradient: float = 1.0
    refine_offset_penalty: float = 0.35
    # Which boundary to snap to the native-resolution edge. "free": everything
    # not clipped by the field stop. "ring": only the longest ring-facing arc;
    # this left the rest ~10 proc px inside the true edge (grad_sigma band),
    # visible as a gap wherever rings are cut short, e.g. near the frame edge.
    refine_scope: str = "free"
    # A region with weak ring support must at least be compact. Real contact
    # has rings around most of its free edge (ring_frac >= 0.73 on almost all
    # accepted frames of the reference clips); a chip corner's shadow band
    # (ring_frac ~0.6) and patchy, uneven contact (~0.4-0.55) pass the ring
    # score but give irregular outlines (solidity 0.70-0.86 vs >= 0.78, and
    # >= 0.88 whenever ring_frac < 0.65 on real contact). Both conditions
    # together -> "uncertain" instead of a wrong outline.
    weak_ring_frac: float = 0.65
    weak_ring_min_solidity: float = 0.87
    refine_smoothness: float = 0.12
    refine_min_support: float = 0.5
    refine_max_limit_frac: float = 0.35
    multiscale: bool = True
    secondary_scale: float = 0.8
    scale_min_iou: float = 0.65
    hypothesis_count: int = 3
    ambiguity_margin: float = 0.08
    hypothesis_decay: float = 0.8
    motion_features: int = 180
    motion_exclusion_px: int = 30
    motion_min_inliers: int = 8
    motion_residual_px: float = 1.5


@dataclass
class Candidate:
    field_area: int
    roi: np.ndarray                  # bool, holes filled, inside its bounding box
    x0: int                          # roi offset in the processing-scale frame
    y0: int
    frame_hw: tuple[int, int]
    area: int
    centroid: tuple[float, float]
    free_pts: np.ndarray             # (N, 2) float32, x/y processing scale
    ring_pts: np.ndarray             # subset of free boundary that faces rings
    free_frac: float
    ring_frac: float
    chirp: float
    concave: float                   # 0..1 term: region on the concave side of its ring arc
    ellipse: tuple | None            # cv2 RotatedRect at processing scale
    score: float = 0.0
    _full: np.ndarray | None = None

    @property
    def mask(self) -> np.ndarray:
        """Full processing-scale bool mask (built on first use only)."""
        if self._full is None:
            m = np.zeros(self.frame_hw, bool)
            h, w = self.roi.shape
            m[self.y0:self.y0 + h, self.x0:self.x0 + w] = self.roi
            self._full = m
        return self._full

    def overlap(self, full_mask: np.ndarray) -> int:
        h, w = self.roi.shape
        return int((full_mask[self.y0:self.y0 + h, self.x0:self.x0 + w] & self.roi).sum())


@dataclass
class _State:
    mask: np.ndarray
    area: int
    frame_idx: int
    velocity: float | None = None    # smoothed, full-res px/s
    history: list = field(default_factory=list)   # [(frame_idx, mask)] for the velocity baseline


# --------------------------------------------------------------------------
# Per-frame detection (stateless)
# --------------------------------------------------------------------------
def _ramp(x: float, lo: float, hi: float) -> float:
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def to_proc(frame: np.ndarray, p: StampParams) -> tuple[np.ndarray, float]:
    """Downscale to processing width. Returns (small, full_px_per_small_px)."""
    h, w = frame.shape[:2]
    if w <= p.proc_width:
        return frame, 1.0
    s = p.proc_width / w
    small = cv2.resize(frame, (p.proc_width, int(round(h * s))), interpolation=cv2.INTER_AREA)
    return small, w / p.proc_width


def gradient_maps(small: np.ndarray, p: StampParams
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(g, gs, lab): Lab gradient magnitude after a light denoise, the same
    smoothed into bands, and the denoised Lab image. gs segments uniform vs
    structured areas; g and lab keep individual fringes resolved for the
    normal profiles."""
    # Blur AFTER the float conversion. Blurring the uint8 image first leaves
    # the Lab values quantised, and the step noise inflates the colour path
    # length that the ring test measures (tried: flakes then pass as rings).
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2Lab).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (0, 0), p.blur_sigma)
    gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    g = np.sqrt((gx * gx + gy * gy).sum(axis=2))
    return g, cv2.GaussianBlur(g, (0, 0), p.grad_sigma), lab


def field_mask(small: np.ndarray, p: StampParams) -> np.ndarray | None:
    """Illuminated field (octagonal field stop, or the whole frame), eroded
    so its own edge never counts as contact boundary. The outermost pixels
    of the frame are always excluded so frame edges count as clipping too.
    Returns None for a dark (blackout / cut) frame."""
    # Work at quarter resolution: the field stop is a large smooth shape and
    # the percentile is the expensive part of this function.
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    q = cv2.resize(gray, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    q = cv2.GaussianBlur(q, (0, 0), p.field_blur / 4)
    thr = p.field_rel * float(np.percentile(q, 99))
    m = (q > thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == big).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m[:] = 0
    cv2.drawContours(m, cnts, -1, 1, thickness=cv2.FILLED)
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    m[:2, :] = 0
    m[-2:, :] = 0
    m[:, :2] = 0
    m[:, -2:] = 0
    k = 2 * p.field_erode_px + 1
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if m.sum() < p.min_field_frac * m.size:
        return None
    return m.astype(bool)


def _ellipse_ok(e, shape) -> bool:
    (cx, cy), (a, b), _ = e
    diag = float(np.hypot(*shape))
    if not np.all(np.isfinite([cx, cy, a, b])) or min(a, b) <= 1:
        return False
    # Nearly straight fronts give needle-thin or enormous ellipses; those
    # carry no curvature information worth trusting.
    return max(a, b) < 6 * diag and max(a, b) / min(a, b) < 12


def _outward_normals(contour: np.ndarray, filled: np.ndarray, k: int = 5) -> np.ndarray:
    """Unit normals of an ordered closed contour (coordinates in `filled`'s
    frame), pointing out of `filled`."""
    c = contour.astype(np.float32)
    t = np.roll(c, -k, axis=0) - np.roll(c, k, axis=0)
    n = np.stack([t[:, 1], -t[:, 0]], axis=1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    h, w = filled.shape
    probe = np.clip(np.round(c + 3 * n).astype(int), 0, [w - 1, h - 1])
    flip = filled[probe[:, 1], probe[:, 0]]
    n[flip] *= -1
    return n


def _fringe_profiles(lab: np.ndarray, g: np.ndarray, field: np.ndarray, pts: np.ndarray,
                     normals: np.ndarray, p: StampParams
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Walk outward along the normal from each boundary point.

    Returns (oscillates, has_peaks, shrinks):
      oscillates - the colour swings back and forth: path length through
                   Lab space over the walk is > osc_ratio x the largest
                   distance it ever gets from the start colour. A flake
                   edge is one step (ratio ~1-2); fringes keep returning.
                   Works even for broad low-order fringes where only one
                   or two gradient peaks fit in the window.
      has_peaks  - >= min_peaks gradient peaks, so a spacing trend exists
      shrinks    - that spacing decreases outward. The air gap steepens
                   away from contact, so seen from the contact region the
                   fringes get finer going out; seen from the far side
                   they get coarser.
    """
    L = p.profile_len
    d = np.arange(L, dtype=np.float32)
    mx = (pts[:, 0:1] + normals[:, 0:1] * d).astype(np.float32)
    my = (pts[:, 1:2] + normals[:, 1:2] * d).astype(np.float32)
    gp = cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    cp = cv2.remap(lab, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    in_field = cv2.remap(field.astype(np.uint8), mx, my, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    # each walk stops at the field edge: its glow is not a fringe
    stop = np.where(in_field.all(axis=1), L, np.argmin(in_field, axis=1))
    valid = d[None, :] < stop[:, None]
    usable = stop >= 20

    # oscillation: Lab path length vs largest excursion from the start colour
    step = np.linalg.norm(np.diff(cp, axis=1), axis=2) * valid[:, 1:]
    tv = step.sum(axis=1)
    exc = (np.linalg.norm(cp - cp[:, :1, :], axis=2) * valid).max(axis=1)
    osc = usable & (tv > p.osc_ratio * (exc + 3.0))

    # gradient peaks: local maxima whose drop to the lowest point within
    # +-w on both sides exceeds the prominence threshold
    w = 8
    gv = np.where(valid, gp, 0.0)
    # 1-D min filters via erode: anchor at the kernel's last / first cell
    # gives min(gv[i-w..i]) and min(gv[i..i+w]); including gv[i] itself
    # does not change the minimum on either side of a peak.
    gv = np.ascontiguousarray(gv, dtype=np.float32)
    k = np.ones((1, w + 1), np.uint8)
    left_min = cv2.erode(gv, k, anchor=(w, 0), borderType=cv2.BORDER_REPLICATE)
    right_min = cv2.erode(gv, k, anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
    prom = gv - np.maximum(left_min, right_min)
    thr = np.maximum(p.peak_prom_abs, p.peak_prom_rel * gv.max(axis=1, keepdims=True))
    # minimum peak separation 3 px: a peak must be the max within +-2
    loc_max = cv2.dilate(gv, np.ones((1, 5), np.uint8), borderType=cv2.BORDER_REPLICATE)
    is_pk = np.zeros_like(valid)
    is_pk[:, 1:-1] = ((gv[:, 1:-1] > gv[:, :-2]) & (gv[:, 1:-1] >= gv[:, 2:])
                      & (gv[:, 1:-1] >= loc_max[:, 1:-1])
                      & (prom[:, 1:-1] >= thr) & valid[:, 1:-1])
    # The first peak is usually the region's own boundary step, which sits
    # closer to the first fringe than fringes sit to each other; counting it
    # would read broad fringes as "coarser outward" and flip the chirp.
    is_pk[:, :p.edge_skip_px] = False
    counts = is_pk.sum(axis=1)
    has_pk = usable & (counts >= p.min_peaks)
    # Spacing trend: mean of the first half of the gaps vs the second half.
    # Single gaps are noisy (the three colour channels beat against each
    # other), so first-vs-last gap alone is unreliable.
    shrinks = np.zeros(len(pts), bool)
    rows, cols = np.nonzero(is_pk)              # row-major: sorted by row, then position
    if len(rows):
        kmax = int(counts.max())
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        rank = np.arange(len(rows)) - starts[rows]
        P = np.full((len(pts), kmax), np.nan, np.float32)
        P[rows, rank] = cols
        gaps = np.diff(P, axis=1)                       # NaN past each row's last peak
        ng = (counts - 1).clip(min=0)[:, None]
        m = ng // 2
        j = np.arange(max(kmax - 1, 1))[None, :gaps.shape[1]]
        first = j < m
        second = (j >= ng - m) & (j < ng)
        g0 = np.where(first, gaps, 0).sum(axis=1) / np.maximum(m[:, 0], 1)
        g1 = np.where(second, gaps, 0).sum(axis=1) / np.maximum(m[:, 0], 1)
        shrinks = has_pk & (m[:, 0] >= 1) & (g1 < g0)
    return osc, has_pk, shrinks


def _longest_arc(cidx: np.ndarray, flags: np.ndarray, n: int, every: int,
                 max_gap: int = 2) -> np.ndarray:
    """Mask of the longest run of flagged samples along a closed contour.

    cidx: contour index of each sample (increasing), flags: ring-facing or
    not. A run tolerates up to max_gap unflagged samples and continues
    across the contour's start/end. The contact front is one long
    continuous arc; flake outlines that cut into a region and happen to
    face fringes give short scattered runs that must not steer the fit.
    """
    m = len(cidx)
    best = np.zeros(m, bool)
    if m == 0 or not flags.any():
        return best
    # walk twice around so a run crossing the start is seen whole
    order = np.concatenate([np.arange(m), np.arange(m)])
    pos = np.concatenate([cidx, cidx + n])
    best_len, start, last, gap = 0, None, None, 0
    for k in range(2 * m):
        i = order[k]
        contiguous = last is not None and pos[k] - pos[last] <= every * (max_gap + 1)
        if flags[i] and (start is not None and contiguous):
            last, gap = k, 0
        elif flags[i]:
            start, last, gap = k, k, 0
        else:
            gap += 1
            if gap > max_gap:
                start, last = None, None
            continue
        length = pos[last] - pos[start]
        if length > best_len and last - start < m:
            best_len = length
            best[:] = False
            sel = order[start:last + 1]
            best[sel[flags[sel]]] = True
    return best


def _concave_term(arc: np.ndarray, centroid: tuple[float, float], p: StampParams,
                  shape) -> float:
    """Is the region on the concave side of its ring-facing boundary?
    The contact region is convex, so the centre of curvature of its front
    lies inside it (or beyond it, off-field); the far side of the ring
    system wraps around the contact and sees its front curve away.
    A least-squares circle is used rather than the ellipse because it is
    stable on short, shallow arcs. Fronts whose bow over their own span is
    under flat_sagitta_px get a neutral value: their centre is fit noise."""
    x, y = arc[:, 0].astype(np.float64), arc[:, 1].astype(np.float64)
    A = np.stack([x, y, np.ones_like(x)], axis=1)
    sol, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    r2 = sol[2] + cx * cx + cy * cy
    diag = float(np.hypot(*shape))
    if not np.isfinite(r2) or r2 <= 0 or np.sqrt(r2) > p.flat_radius * diag:
        return p.flat_concave
    R = float(np.sqrt(r2))
    # Is the curvature measurable at all? Sagitta of the arc over its span:
    # a gently bowed front has a centre that is fit noise, not evidence.
    pts = np.stack([x, y], axis=1)
    ctr = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - ctr, full_matrices=False)
    proj = (pts - ctr) @ vt[0]
    half = 0.5 * float(proj.max() - proj.min())
    sag = R - np.sqrt(max(R * R - half * half, 0.0)) if half < R else R
    if sag < p.flat_sagitta_px:
        return p.flat_concave
    d = float(np.hypot(centroid[0] - cx, centroid[1] - cy))
    return _ramp((R - d) / R, 0.0, p.concave_hi)


def find_candidates(small: np.ndarray, p: StampParams) -> list[Candidate]:
    """All plausible contact regions in one processing-scale frame, best first."""
    field = field_mask(small, p)
    if field is None:
        return []
    g, gs, lab_img = gradient_maps(small, p)
    uniform = (field & (gs < p.edge_thresh)).astype(np.uint8)
    uniform = cv2.morphologyEx(uniform, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(uniform, connectivity=4)
    field_area = int(field.sum())
    min_area = p.min_area_frac * field_area
    # distance inside the (eroded) field: boundary pixels close to its edge
    # are clipped by the field stop / frame, not free contact boundary
    d_field = cv2.distanceTransform(field.astype(np.uint8), cv2.DIST_L2, 3)
    H, W = small.shape[:2]
    out: list[Candidate] = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        x, y, w, h = stats[i, :4]
        x0, y0, x1, y1 = max(0, x - 2), max(0, y - 2), min(W, x + w + 2), min(H, y + h + 2)
        comp = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=len).reshape(-1, 2)
        filled_roi = np.zeros_like(comp)
        cv2.drawContours(filled_roi, [cnt.reshape(-1, 1, 2)], -1, 1, thickness=cv2.FILLED)
        inscribed = float(cv2.distanceTransform(filled_roi, cv2.DIST_L2, 3).max())
        if inscribed < p.min_inscribed_px:
            continue
        normals = _outward_normals(cnt, filled_roi.astype(bool))
        mom = cv2.moments(filled_roi, binaryImage=True)
        area = int(mom["m00"])
        centroid = (mom["m10"] / mom["m00"] + x0, mom["m01"] / mom["m00"] + y0)
        cnt = cnt + [x0, y0]
        free_sel = d_field[cnt[:, 1], cnt[:, 0]] > 3
        free_frac = float(free_sel.mean())
        sub = np.zeros(len(cnt), bool)
        sub[::p.profile_every] = True
        sel = free_sel & sub
        cidx = np.nonzero(sel)[0]
        if free_frac < p.min_free_frac or sel.sum() * p.profile_every < p.min_free_pts:
            continue
        pts = cnt[sel].astype(np.float32)
        periodic, has_pk, shrinks = _fringe_profiles(lab_img, g, field, pts, normals[sel], p)
        ring_frac = float(periodic.mean())
        # Geometry (ellipse, curvature side, front velocity) uses only the
        # longest contiguous ring-facing arc: the actual front.
        ring_pts = pts[_longest_arc(cidx, periodic, len(cnt), p.profile_every)]
        # too few measurable spacings: no evidence either way
        chirp = float(shrinks[has_pk].mean()) if has_pk.sum() >= p.min_chirp_pts else 0.5
        ell = None
        concave = p.flat_concave
        if len(ring_pts) >= max(5, p.min_ring_pts):
            e = cv2.fitEllipseDirect(ring_pts)
            if _ellipse_ok(e, (H, W)):
                ell = e
            concave = _concave_term(ring_pts, centroid, p, (H, W))
        c = Candidate(field_area=field_area, roi=filled_roi.astype(bool), x0=x0, y0=y0, frame_hw=(H, W), area=area,
                      centroid=centroid, free_pts=pts, ring_pts=ring_pts,
                      free_frac=free_frac, ring_frac=ring_frac, chirp=chirp,
                      concave=concave, ellipse=ell)
        if len(ring_pts) >= p.min_ring_pts:
            c.score = (_ramp(ring_frac, p.ring_lo, p.ring_hi)
                       * _ramp(chirp, p.chirp_lo, p.chirp_hi)
                       * (p.concave_floor + (1 - p.concave_floor) * concave))
        out.append(c)
    # A candidate enclosing a *better-scoring* candidate is the far side of a
    # closed ring system (its "hole" is the contact disc), so it cannot be
    # the contact region. Only better-scoring inner ones count: a contact
    # disc often encloses small uniform patches of its own (inside a defect
    # ring, a flake), and those must not disqualify it.
    raw = {id(c): c.score for c in out}
    for c in out:
        h, w = c.roi.shape
        for d in out:
            if d is c or d.area >= c.area or raw[id(d)] <= raw[id(c)]:
                continue
            u, v = int(d.centroid[0]) - c.x0, int(d.centroid[1]) - c.y0
            if 0 <= v < h and 0 <= u < w and c.roi[v, u]:
                c.score = 0.0
                break
    # ties (several regions saturate at 1.0) go to the larger region
    out.sort(key=lambda c: (round(c.score, 2), c.area), reverse=True)
    return out


def fill_channels(c: Candidate, small: np.ndarray, p: StampParams) -> Candidate:
    """Close narrow non-contact channels whose colour is the region's own.

    The uniform-region test excludes anything textured, so a row of tiny
    bubbles or a scratch running in from the front carves a channel into the
    region (and the drawn outline follows it). A morphological closing
    proposes those pixels; only ones within channel_max_delta_e (Lab) of the
    region's median colour are added, so rainbow fringe pockets around
    trapped particles - real non-contact - are kept out.
    """
    r = p.channel_close_px
    if r <= 0:
        return c
    H, W = c.frame_hw
    h, w = c.roi.shape
    x0, y0 = max(0, c.x0 - r), max(0, c.y0 - r)
    x1, y1 = min(W, c.x0 + w + r), min(H, c.y0 + h + r)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    m[c.y0 - y0:c.y0 - y0 + h, c.x0 - x0:c.x0 - x0 + w] = c.roi
    lab = cv2.cvtColor(small[y0:y1, x0:x1], cv2.COLOR_BGR2Lab).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (0, 0), p.blur_sigma)
    core = cv2.erode(m, np.ones((5, 5), np.uint8)).astype(bool)
    if core.sum() < 50:
        return c
    ref = np.median(lab[core], axis=0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    add = (cv2.morphologyEx(m, cv2.MORPH_CLOSE, k) > 0) & (m == 0)
    add &= np.linalg.norm(lab - ref, axis=2) < p.channel_max_delta_e
    if not add.any():
        return c
    m[add] = 1
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)], -1, 1, thickness=cv2.FILLED)
    ys, xs = np.nonzero(filled)
    bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    return replace(c, roi=filled[by0:by1, bx0:bx1].astype(bool), x0=int(x0 + bx0), y0=int(y0 + by0),
                   area=int(filled.sum()), _full=None)


def acquirable(c: Candidate, p: StampParams) -> bool:
    """Strong and large enough to start tracking with no prior."""
    return c.score >= p.acquire_score and c.area >= p.acquire_area_frac * c.field_area


def best_contact(frame: np.ndarray, p: StampParams | None = None) -> Candidate | None:
    """Best acquirable contact region in a full-res frame, no temporal
    context; None if nothing qualifies."""
    p = p or StampParams()
    small, _ = to_proc(frame, p)
    return next((c for c in find_candidates(small, p) if acquirable(c, p)), None)


# --------------------------------------------------------------------------
# Tracker
# --------------------------------------------------------------------------
@register("stamp")
class StampTracker(BaseTracker):
    """Tracks the stamp contact region. init(frame, None) self-initialises.

    fps and frame_step are needed only to express velocity in px/s; the
    harness reads fps from the container and passes both.
    """

    def __init__(self, fps: float = 30.0, frame_step: int = 1,
                 params: StampParams | None = None):
        self.p = params or StampParams()
        self.fps = float(fps)
        if not np.isfinite(self.fps) or self.fps <= 0 or frame_step < 1:
            raise ValueError("fps and frame_step must be positive")
        self.frame_step = int(frame_step)
        self._state: _State | None = None
        self._idx = 0
        self._last_seen = -10**9
        self._scale = 1.0
        self._init_point: tuple[int, int] | None = None
        self.init_result: TrackResult | None = None
        self.status = "no_contact_observed"
        self.diagnostics: dict = {}
        self._ever_contact = False
        self._previous_gray = None
        self._hypotheses = []
        self._ambiguous = False
        self._motion_chain_valid = True
        self._motion = None
        self._velocity_reference = None

    @property
    def name(self) -> str:
        return "stamp"

    # -- BaseTracker ------------------------------------------------------
    def init(self, frame: np.ndarray, point: tuple[int, int] | None = None) -> None:
        """point=None: pick up contact automatically (now, or on the first
        later frame where it appears). point=(x, y): track the contact
        region containing that full-res point. The init frame's result is
        kept in `init_result` because the contact may already be present."""
        self._state = None
        self._previous_gray = None
        self._hypotheses = []
        self._ever_contact = False
        self._motion_chain_valid = True
        self._velocity_reference = None
        self._last_seen = -10**9
        self._init_point = point
        self._idx = 0
        self.init_result = self._process(frame)

    def update(self, frame: np.ndarray) -> TrackResult | None:
        return self.step(frame, self._idx + self.frame_step)

    def step(self, frame: np.ndarray, frame_idx: float) -> TrackResult | None:
        """update() for irregular input: `frame_idx` is this frame's position
        in source frames since init (fractional allowed). Live streams skip
        frames unevenly, and velocity must use the real elapsed time."""
        if not np.isfinite(frame_idx) or frame_idx <= self._idx:
            raise ValueError("frame_idx must increase strictly; call init to restart")
        self._idx = frame_idx
        return self._process(frame)

    def _process(self, frame: np.ndarray) -> TrackResult | None:
        small, self._scale = to_proc(frame, self.p)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        previous_mask = self._state.mask if self._state is not None else None
        if self._previous_gray is not None and self._previous_gray.shape != gray.shape:
            self._state, self._hypotheses = None, []
            previous_mask = None
        self._motion, self.diagnostics = substrate_motion(self._previous_gray, gray, previous_mask, self.p)
        self._previous_gray = gray
        reference = "substrate" if self._motion is not None else "image_unverified"
        if self._state is not None and reference != self._velocity_reference:
            self._state.history = []
            self._state.velocity = None
        self._velocity_reference = reference
        self._motion_chain_valid = self._motion is not None
        if self._motion is not None:
            if self._state is not None:
                self._state.mask = warp_mask(self._state.mask, self._motion)
                self._state.history = [(i, warp_mask(m, self._motion)) for i, m in self._state.history]
            self._hypotheses = [(warp_mask(m, self._motion), area, idx, score)
                                for m, area, idx, score in self._hypotheses]
        cands = find_candidates(small, self.p)
        chosen, overlap = self._choose(cands)
        reason = "no_supported_boundary"
        if self._ambiguous:
            chosen, reason = None, "competing_contact_regions"
        if chosen is not None and self.p.multiscale:
            hh, ww = small.shape[:2]
            secondary = cv2.resize(small, (max(32, round(ww * self.p.secondary_scale)),
                                          max(32, round(hh * self.p.secondary_scale))),
                                   interpolation=cv2.INTER_AREA)
            # Scale spatial parameters together; gradient thresholds change inversely.
            q = self.p.secondary_scale
            pp = replace(self.p, blur_sigma=self.p.blur_sigma*q, grad_sigma=self.p.grad_sigma*q,
                         edge_thresh=self.p.edge_thresh/q, field_blur=self.p.field_blur*q,
                         field_erode_px=max(1, round(self.p.field_erode_px*q)),
                         min_inscribed_px=self.p.min_inscribed_px*q,
                         profile_len=max(20, round(self.p.profile_len*q)),
                         edge_skip_px=max(1, round(self.p.edge_skip_px*q)))
            alternatives = find_candidates(secondary, pp)
            agreement = max((mask_iou(chosen.mask, cv2.resize(c.mask.astype(np.uint8), (ww, hh),
                              interpolation=cv2.INTER_NEAREST).astype(bool))
                             for c in alternatives if c.score >= pp.keep_score), default=0.0)
            self.diagnostics["scale_iou"] = agreement
            if agreement < self.p.scale_min_iou:
                chosen, reason = None, "scale_disagreement"
        if chosen is None:
            if self._state is not None and (self._idx - self._last_seen) / self.fps > self.p.max_miss_s:
                self._state = None
            self.status = "uncertain" if self._ever_contact or any(c.score >= self.p.keep_score for c in cands) else "no_contact_observed"
            if field_mask(small, self.p) is None:
                self.status = "uncertain"
                reason = "unusable_field"
            self.diagnostics.update(status=self.status, reason=reason)
            return None
        chosen = fill_channels(chosen, small, self.p)
        result = self._accept(chosen, overlap, frame.shape[:2])
        if self.p.refine_native:
            anchor = chosen.free_pts if self.p.refine_scope == "free" else chosen.ring_pts
            mask, poly, quality = refine_boundary(frame, chosen.mask, anchor, self.p)
            self.diagnostics.update(quality)
            if (quality["refinement_support"] < self.p.refine_min_support
                    or quality["refinement_limit_frac"] > self.p.refine_max_limit_frac):
                self.status = "uncertain"
                self.diagnostics.update(status=self.status, reason="weak_native_boundary")
                return None
            result.mask = mask
            result.bbox = tuple(int(v) for v in cv2.boundingRect(poly))
            result.info.update(boundary=poly.tolist(), contact_area_px=float(mask.sum()),
                               area_method="native_contour")
        if chosen.ring_frac < self.p.weak_ring_frac:
            outline = np.asarray(result.info["boundary"], np.float32).reshape(-1, 2)
            hull = cv2.contourArea(cv2.convexHull(outline)) if len(outline) >= 3 else 0.0
            solidity = cv2.contourArea(outline) / hull if hull > 0 else 0.0
            self.diagnostics["solidity"] = round(float(solidity), 3)
            if solidity < self.p.weak_ring_min_solidity:
                self.status = "uncertain"
                self.diagnostics.update(status=self.status, reason="irregular_weak_rings")
                return None
        self.status = "contact"
        self._init_point = None
        self._ever_contact = True
        self.diagnostics.update(status=self.status, reason="supported_boundary")
        result.info.update(self.diagnostics)
        result.info["velocity_reference"] = "substrate" if self._motion_chain_valid and self._motion is not None else "image_unverified"
        # Legacy velocity remains available with explicit reference; automation uses
        # only a validated substrate-relative estimate.
        result.info["substrate_velocity_px_per_s"] = (result.info["front_velocity_px_per_s"]
            if result.info["velocity_reference"] == "substrate" else None)
        return result

    # -- internals ----------------------------------------------------------
    def _choose(self, cands: list[Candidate]) -> tuple[Candidate | None, float]:
        p = self.p
        self._ambiguous = False
        scored = []
        for c in cands:
            if c.score < p.keep_score:
                continue
            point = self._init_point
            if point is not None:
                px, py = int(point[0] / self._scale), int(point[1] / self._scale)
                if not (0 <= py < c.mask.shape[0] and 0 <= px < c.mask.shape[1] and c.mask[py, px]):
                    continue
            links = []
            for mask, area, idx, score in self._hypotheses:
                dt = max(self._idx - idx, 1) / self.fps
                if dt > p.max_miss_s:
                    continue
                ov = c.overlap(mask) / max(1, min(c.area, area))
                if abs(np.log(c.area / area)) <= p.max_area_rate * dt + p.area_slack and ov >= p.min_overlap:
                    links.append((p.hypothesis_decay * score + (1-p.hypothesis_decay) * c.score * ov, ov))
            if links:
                value, ov = max(links)
            elif acquirable(c, p) or (point is not None and c.score >= p.acquire_score):
                value, ov = c.score * (1-p.hypothesis_decay), 0.0
            else:
                continue
            scored.append((value, c, ov))
        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored:
            self._hypotheses = [(m, a, i, v) for m, a, i, v in self._hypotheses
                                if (self._idx-i)/self.fps <= p.max_miss_s]
            return None, 0.0
        self._hypotheses = [(c.mask, c.area, self._idx, value)
                            for value, c, _ in scored[:p.hypothesis_count]]
        value, best, ov = scored[0]
        for other_value, other, _ in scored[1:p.hypothesis_count]:
            if mask_iou(best.mask, other.mask) < 0.5 and value - other_value < p.ambiguity_margin * max(value, 0.01):
                self._ambiguous = True
        if self._state is not None and ov == 0.0:
            self._ambiguous = True
        self.diagnostics["hypothesis_count"] = len(self._hypotheses)
        # The winning beam parent can differ from the last emitted region.
        # Velocity must compare against the last accepted state, not that parent.
        state_overlap = (best.overlap(self._state.mask) / max(1, min(best.area, self._state.area))
                         if self._state is not None else 0.0)
        return best, state_overlap

    def _accept(self, c: Candidate, overlap: float, full_hw) -> TrackResult:
        p, s = self.p, self._scale
        prev = self._state
        if prev is None:
            self._motion_chain_valid = True
        elif overlap < self.p.min_overlap:
            # A new region must never inherit the previous region's velocity.
            prev = None
            self._motion_chain_valid = True
        raw_v = None
        vel = None
        history = [] if prev is None else prev.history
        # baseline: the newest stored mask at least velocity_lag_s old
        lag = p.velocity_lag_s * self.fps
        base = next(((i, m) for i, m in reversed(history) if self._idx - i >= lag), None)
        if base is None and history:
            base = history[0]
        if base is not None:
            # Signed distance of today's front from the baseline's region
            # edge: >0 outside (expanding), <0 inside (retreating). The front
            # is the ring-facing boundary (falling back to all free boundary
            # when short), so field-stop clipping and flake outlines cutting
            # into the region do not count as front motion.
            # Boundary pixels sit half a pixel inside their region on both
            # masks; the +1 / sign handling below removes that offset.
            bi, bm = base
            bm8 = bm.astype(np.uint8)
            sd = (cv2.distanceTransform(1 - bm8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                  - cv2.distanceTransform(bm8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE))
            front = c.ring_pts if len(c.ring_pts) >= p.min_ring_pts else c.free_pts
            q = np.clip(np.round(front).astype(int), 0, [bm.shape[1] - 1, bm.shape[0] - 1])
            v = sd[q[:, 1], q[:, 0]]
            v = np.where(v < 0, v + 1.0, v)
            dt = (self._idx - bi) / self.fps
            raw_v = float(np.median(v)) * s / dt
            if prev.velocity is None:
                vel = raw_v
            else:
                k = 1.0 - np.exp(-((self._idx - prev.frame_idx) / self.fps) / p.velocity_tau_s)
                vel = (1 - k) * prev.velocity + k * raw_v
        keep_from = self._idx - 2 * lag
        history = [(i, m) for i, m in history if i >= keep_from] + [(self._idx, c.mask)]
        self._state = _State(mask=c.mask, area=c.area, frame_idx=self._idx, velocity=vel,
                             history=history)
        self._last_seen = self._idx

        ys, xs = np.nonzero(c.roi)
        x0, y0 = xs.min() + c.x0, ys.min() + c.y0
        x1, y1 = xs.max() + 1 + c.x0, ys.max() + 1 + c.y0
        bbox = (int(x0 * s), int(y0 * s), int((x1 - x0) * s), int((y1 - y0) * s))
        if c.ellipse is not None and c.concave >= 0.5:
            (ecx, ecy), (ea, eb), eang = c.ellipse
            center = (float(ecx * s), float(ecy * s))
            ell = {"cx": center[0], "cy": center[1], "axis_a": float(ea * s),
                   "axis_b": float(eb * s), "angle_deg": float(eang)}
        else:
            center = (float(c.centroid[0] * s), float(c.centroid[1] * s))
            ell = None
        temporal = overlap if prev is not None else 1.0
        conf = float(np.clip(0.6 * c.score + 0.4 * temporal, 0, 1))
        H, W = full_hw
        full_mask = cv2.resize(c.mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(c.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        poly = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 1.0, True).reshape(-1, 2) * s
        info = {
            "contact_area_px": float(c.area * s * s),
            "area_method": "coarse_mask",
            "velocity_method": "coarse_front_distance",
            "front_velocity_px_per_s": None if vel is None else float(vel),
            "front_velocity_raw_px_per_s": None if raw_v is None else float(raw_v),
            "ellipse": ell,
            "free_boundary_frac": round(c.free_frac, 3),
            "score": round(c.score, 3),
            "ring_frac": round(c.ring_frac, 3),
            "chirp": round(c.chirp, 3),
            "concave": round(c.concave, 3),
            "overlap_prev": round(overlap, 3) if prev is not None else None,
            "boundary": np.round(poly).astype(int).tolist(),
        }
        return TrackResult(bbox=bbox, center=center, confidence=conf, mask=full_mask, info=info)


# --------------------------------------------------------------------------
# Contact onset / episodes (no click, no tracker state)
# --------------------------------------------------------------------------
@dataclass
class ContactScan:
    fps: float
    frame_step: int
    frames: list[int] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    statuses: list[str] = field(default_factory=list)
    episodes: list[tuple[int, int]] = field(default_factory=list)   # [start, end] frame idx

    def to_dict(self) -> dict:
        return asdict(self)


def scan_contact(video: str | Path, *, start_frame: int = 0, end_frame: int | None = None,
                 sample_hz: float = 10.0, sustain_s: float = 1.0, gap_s: float = 0.5,
                 params: StampParams | None = None) -> ContactScan:
    """Run the stamp tracker over sampled frames (no click) and group the
    frames where it reports contact into episodes. Uses the tracker rather
    than per-frame detection so that the acquire/keep hysteresis and the
    plausibility gate apply: weak but continuous fronts stay one episode.
    An episode starts at the first sample of a run that lasts `sustain_s`
    (bridging dropouts up to `gap_s`) and ends at its last present sample.
    Frame indices are absolute in the file; `scores` holds the tracker's
    confidence per sample (0 = no contact)."""
    p = params or StampParams()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        raise IOError(f"{video}: container reports no fps")
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = n_total if end_frame is None else min(end_frame, n_total)
    step = max(1, int(round(fps / sample_hz)))
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    tracker = StampTracker(fps=fps, frame_step=step, params=p)
    scan = ContactScan(fps=fps, frame_step=step)
    idx = start_frame
    while idx < end:
        if (idx - start_frame) % step == 0:
            ok, frame = cap.read()
            if not ok:
                break
            if idx == start_frame:
                tracker.init(frame, None)
                res = tracker.init_result
            else:
                res = tracker.step(frame, idx - start_frame)
            scan.frames.append(idx)
            scan.statuses.append(tracker.status)
            scan.scores.append(round(res.confidence, 4) if res is not None else 0.0)
        elif not cap.grab():
            break
        idx += 1
    cap.release()
    scan.episodes = segment_events(scan.frames, [sc > 0 for sc in scan.scores], fps,
                                   sustain_s, gap_s)
    return scan


def _episodes(frames, scores, fps, thr, sustain_s, gap_s) -> list[tuple[int, int]]:
    return segment_events(frames, [sc >= thr for sc in scores], fps, sustain_s, gap_s)


def segment_events(frames, present, fps: float, sustain_s: float = 1.0,
                   gap_s: float = 0.5) -> list[tuple[int, int]]:
    """Group per-frame contact presence into events [(first, last) frame].
    Dropouts up to gap_s are bridged; events shorter than sustain_s are
    discarded as blips."""
    eps: list[tuple[int, int]] = []
    start = last = None
    for f, here in zip(frames, present):
        if here:
            if start is None or (f - last) / fps > gap_s:
                if start is not None and (last - start) / fps >= sustain_s:
                    eps.append((start, last))
                start = f
            last = f
    if start is not None and (last - start) / fps >= sustain_s:
        eps.append((start, last))
    return eps


def detect_contact_onset(video: str | Path, **kwargs) -> int | None:
    """Frame index (absolute in the file) where the first sustained contact
    begins, or None if the stamp never contacts in the scanned range.

    Returns `start_frame` (0 by default) when the video already opens in
    contact: for a contrast reference that means "frame 0 is already
    post-contact". Resolution is one sample (1/sample_hz s, default 0.1 s).
    Keyword arguments go to scan_contact().
    """
    eps = scan_contact(video, **kwargs).episodes
    return eps[0][0] if eps else None


# --------------------------------------------------------------------------
# Live streaming (readout, optional stage trigger)
# --------------------------------------------------------------------------
# Design: a capture thread reads the source as fast as the source delivers
# and writes each frame into a single-slot mailbox, overwriting any frame the
# processor has not taken yet. The processor always takes the newest frame.
# So at most one frame ever waits, and a slow processor degrades by skipping
# frames (counted) instead of falling behind: latency stays bounded by one
# processing time plus at most one frame interval.

class LiveSource(Protocol):
    fps: float

    def read(self) -> tuple[bool, np.ndarray | None, int, float]:
        """-> (ok, frame, source_frame_idx, t_available). t_available is the
        time.monotonic() at which the frame existed at the source."""
        ...


class CaptureSource:
    """A real camera / capture device behind cv2.VideoCapture. The driver
    buffer is set to one frame where the backend supports it; frames are
    stamped when read() returns. Camera exposure, readout and transfer
    latency happen before that and are not measured here."""

    def __init__(self, cap: cv2.VideoCapture, fps: float | None = None):
        self.cap = cap
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.fps = float(fps or cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self._i = -1

    def read(self):
        ok, frame = self.cap.read()
        self._i += 1
        return ok, frame, self._i, time.monotonic()


class SimulatedLiveSource:
    """Plays a video file like a camera: frame i becomes available at
    t0 + (i - first) / (fps * speed) on the wall clock, whether or not anyone
    is ready for it. read() blocks until the next frame is due. If decoding
    itself runs late, the frame keeps its scheduled time, so that delay
    shows up in the measured latency rather than being hidden."""

    def __init__(self, video: str | Path, start_s: float = 0.0, end_s: float | None = None,
                 speed: float = 1.0):
        self.cap = cv2.VideoCapture(str(video))
        if not self.cap.isOpened():
            raise IOError(f"cannot open {video}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not self.fps or self.fps <= 0:
            raise IOError(f"{video}: container reports no fps")
        n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.first = int(round(start_s * self.fps))
        self.end = n if end_s is None else min(n, int(round(end_s * self.fps)))
        if self.first:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.first)
        self.speed = speed
        self._i = self.first - 1
        self._t0: float | None = None
        self.max_late_s = 0.0

    def read(self):
        if self._i + 1 >= self.end:
            return False, None, self._i, time.monotonic()
        ok, frame = self.cap.read()
        if not ok:
            return False, None, self._i, time.monotonic()
        self._i += 1
        if self._t0 is None:
            self._t0 = time.monotonic()
        due = self._t0 + (self._i - self.first) / (self.fps * self.speed)
        now = time.monotonic()
        if now < due:
            time.sleep(due - now)
        else:
            self.max_late_s = max(self.max_late_s, now - due)
        return True, frame, self._i, due


@dataclass
class ContactReading:
    frame_idx: int                     # source frame index
    t_capture: float                   # monotonic: frame available at the source
    t_emit: float                      # monotonic: this reading handed to the caller
    present: bool
    contact_area_px: float | None
    front_velocity_px_per_s: float | None
    confidence: float | None
    dropped_before: int                # source frames skipped since the previous reading
    status: str = "contact"
    velocity_reference: str = "image_unverified"

    @property
    def latency_s(self) -> float:
        return self.t_emit - self.t_capture


@dataclass
class TriggerCondition:
    """When to signal the stage. Thresholds have NO defaults on purpose:
    which quantity and what value is the lab's decision (open question for An).
    All given conditions must hold (AND), on `hold` consecutive readings.
    After firing, the trigger re-arms only once the condition has been false
    for `rearm_s` of video time, so tracker dropouts (a reading with no
    contact) do not make it fire again and again."""
    area_above_px: float | None = None
    velocity_below_px_per_s: float | None = None
    hold: int = 1
    rearm_s: float = 2.0

    def __post_init__(self):
        if self.area_above_px is None and self.velocity_below_px_per_s is None:
            raise ValueError("TriggerCondition needs at least one threshold")

    def holds(self, r: ContactReading) -> bool:
        if not r.present:
            return False
        if self.area_above_px is not None and not (
                r.contact_area_px is not None and r.contact_area_px > self.area_above_px):
            return False
        if self.velocity_below_px_per_s is not None and not (
                r.velocity_reference == "substrate"
                and r.front_velocity_px_per_s is not None
                and r.front_velocity_px_per_s < self.velocity_below_px_per_s):
            return False
        return True


@dataclass
class TriggerEvent:
    frame_idx: int                     # the frame whose reading completed the condition
    t_capture: float
    t_signal: float                    # monotonic, immediately before on_trigger is called
    reading: ContactReading

    @property
    def latency_s(self) -> float:
        return self.t_signal - self.t_capture


@dataclass
class StreamStats:
    source_frames: int = 0
    processed: int = 0
    dropped: int = 0                   # overwritten in the mailbox, never processed
    wall_s: float = 0.0
    latencies_s: list[float] = field(default_factory=list)
    triggers: list[TriggerEvent] = field(default_factory=list)

    @property
    def processing_fps(self) -> float:
        return self.processed / self.wall_s if self.wall_s > 0 else 0.0

    def summary(self) -> dict:
        lat = np.asarray(self.latencies_s) * 1e3
        tl = np.asarray([t.latency_s for t in self.triggers]) * 1e3
        def q(a, x):
            return round(float(np.percentile(a, x)), 1) if len(a) else None
        return {
            "source_frames": self.source_frames, "processed": self.processed,
            "dropped": self.dropped,
            "dropped_frac": round(self.dropped / max(1, self.source_frames), 3),
            "wall_s": round(self.wall_s, 2), "processing_fps": round(self.processing_fps, 2),
            "latency_ms_median": q(lat, 50), "latency_ms_p95": q(lat, 95),
            "latency_ms_max": round(float(lat.max()), 1) if len(lat) else None,
            "n_triggers": len(self.triggers),
            "trigger_latency_ms": [round(float(x), 1) for x in tl],
        }


class StampStream:
    """Live contact readout over a LiveSource.

        stream = StampStream(SimulatedLiveSource("clip.mp4"))
        for r in stream.readings():
            print(r.frame_idx, r.contact_area_px, r.front_velocity_px_per_s)

    With `trigger` and `on_trigger`, each time the condition becomes true
    (edge-triggered; re-arms once it is false again) on_trigger(event) is
    called synchronously from the processing loop, before the reading is
    yielded. event.latency_s = signal time - triggering frame's availability:
    mailbox wait + processing + the check. Not included: camera-side delay
    before the frame reaches the PC, and the velocity estimator's own lag
    (it averages the front motion over velocity_lag_s with an EMA of
    velocity_tau_s, so a velocity condition reflects motion ~0.3-0.4 s old).
    """

    def __init__(self, source: LiveSource, params: StampParams | None = None,
                 trigger: TriggerCondition | None = None,
                 on_trigger: Callable[[TriggerEvent], None] | None = None,
                 tracker: StampTracker | None = None):
        self.src = source
        self.tracker = tracker or StampTracker(fps=source.fps, params=params)
        self.trigger = trigger
        self.on_trigger = on_trigger
        self.stats = StreamStats()
        self._cond = threading.Condition()
        self._slot: tuple | None = None
        self._done = False
        self._capture_error = None
        self._stop = False

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()

    def _capture(self) -> None:
        try:
            while not self._stop:
                ok, frame, idx, t = self.src.read()
                with self._cond:
                    if not ok:
                        return
                    self.stats.source_frames += 1
                    if self._slot is not None:
                        self.stats.dropped += 1
                    self._slot = (frame, idx, t)
                    self._cond.notify_all()
        except Exception as exc:
            self._capture_error = exc
        finally:
            with self._cond:
                self._done = True
                self._cond.notify_all()

    def readings(self) -> Iterator[ContactReading]:
        th = threading.Thread(target=self._capture, name="stamp-capture", daemon=True)
        t_start = time.monotonic()
        th.start()
        first_idx = last_idx = None
        armed, run, false_since = True, 0, None
        try:
            while True:
                with self._cond:
                    while self._slot is None and not self._done and not self._stop:
                        self._cond.wait()
                    if self._slot is None:
                        if self._capture_error is not None:
                            raise RuntimeError("stamp capture failed") from self._capture_error
                        break
                    frame, idx, t_cap = self._slot
                    self._slot = None
                if first_idx is None:
                    first_idx = idx
                    self.tracker.init(frame, None)
                    res = self.tracker.init_result
                else:
                    res = self.tracker.step(frame, idx - first_idx)
                info = res.info if res is not None else {}
                r = ContactReading(
                    frame_idx=idx, t_capture=t_cap, t_emit=0.0, present=res is not None,
                    contact_area_px=info.get("contact_area_px"),
                    front_velocity_px_per_s=info.get("front_velocity_px_per_s"),
                    confidence=None if res is None else res.confidence,
                    dropped_before=0 if last_idx is None else idx - last_idx - 1,
                    status=self.tracker.status,
                    velocity_reference=info.get("velocity_reference", "image_unverified"))
                last_idx = idx
                self.stats.processed += 1
                if self.trigger is not None:
                    if self.trigger.holds(r):
                        run, false_since = run + 1, None
                    elif r.status == "uncertain":
                        run, false_since = 0, None
                    else:
                        run = 0
                        false_since = idx if false_since is None else false_since
                        if not armed and (idx - false_since) / self.src.fps >= self.trigger.rearm_s:
                            armed = True
                    if run >= self.trigger.hold and armed:
                        armed = False
                        ev = TriggerEvent(frame_idx=idx, t_capture=t_cap,
                                          t_signal=time.monotonic(), reading=r)
                        if self.on_trigger is not None:
                            self.on_trigger(ev)
                        self.stats.triggers.append(ev)
                r.t_emit = time.monotonic()
                self.stats.latencies_s.append(r.latency_s)
                yield r
        finally:
            self.stop()
            th.join(timeout=2.0)
            self.stats.wall_s = time.monotonic() - t_start
