"""Frame-to-frame motion of the tracked flake (processing scale).

ECC (Euclidean: translation + rotation) on edge images inside an ROI around
the flake. Edge images rather than colour: at stamp contact the flake's
colour flips but its outline stays, and ECC on colour would lose it.

Transforms are 2x3 float64 matrices in global processing coordinates that
map a point in the previous frame to its position in the current frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import masks
from .preprocess import edge_image

IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


@dataclass
class MotionResult:
    step: np.ndarray            # 2x3, previous -> current, global processing coords
    corr: float                 # ECC correlation, or phase-correlation response
    method: str                 # "ecc" | "phase" | "none"
    reliable: bool
    roi: tuple[int, int, int, int] | None   # (x0, y0, x1, y1)
    note: str = ""


# ---------------------------------------------------------------- transforms

def to3(m: np.ndarray) -> np.ndarray:
    return np.vstack([m, [0.0, 0.0, 1.0]])


def compose(second: np.ndarray, first: np.ndarray) -> np.ndarray:
    """Transform applying `first`, then `second`."""
    return (to3(second) @ to3(first))[:2]


def rotation_deg(m: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))


def motion_identity() -> np.ndarray:
    return IDENTITY.copy()


def translation(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])


def global_to_roi(g: np.ndarray, origin: tuple[int, int]) -> np.ndarray:
    """Same motion expressed in ROI coordinates (q = p - origin)."""
    o = np.asarray(origin, np.float64)
    r = g[:, :2]
    return np.hstack([r, (r @ o + g[:, 2] - o)[:, None]])


def roi_to_global(w: np.ndarray, origin: tuple[int, int]) -> np.ndarray:
    o = np.asarray(origin, np.float64)
    r = w[:, :2]
    return np.hstack([r, (w[:, 2] - r @ o + o)[:, None]])


def warp_mask(mask: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Forward-warp a mask (dst(m(p)) = src(p)), nearest neighbour."""
    h, w = mask.shape
    out = cv2.warpAffine(mask.astype(np.uint8), m, (w, h), flags=cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out.astype(bool)


def seed_distance(a: np.ndarray, b: np.ndarray, p: tuple[float, float]) -> float:
    """Distance between where transforms a and b send point p."""
    q = np.asarray(p)
    return float(np.hypot(*((a[:, :2] @ q + a[:, 2]) - (b[:, :2] @ q + b[:, 2]))))


def point_shift(m: np.ndarray, p: tuple[float, float]) -> float:
    """How far `m` moves point p."""
    q = m[:, :2] @ np.asarray(p) + m[:, 2]
    return float(np.hypot(*(q - np.asarray(p))))


# ---------------------------------------------------------------- scene motion

@dataclass
class SceneStep:
    step: np.ndarray        # 2x3 translation, processing coords
    response: float
    reliable: bool


class SceneMotion:
    """Whole-frame translation by phase correlation on a small edge image.

    Independent of the flake mask, so it can (a) veto a flake step that
    disagrees with how the substrate moved, i.e. a jump to another flake, and
    (b) be coasted on when the flake's own motion is unreliable or it has
    left the frame. Agrees with the tracked flake to < 2 px on the real clips
    (4 px worst case on a blurred 10 fps jump), ~3 ms/frame.
    """

    def __init__(self, proc_size: tuple[int, int], cfg: dict):
        mc = cfg["motion"]
        self.cfg = cfg
        s = min(1.0, mc["scene_max_side"] / max(proc_size))
        # Even size: avoids the OpenCV 5 odd-size 0.5 px phaseCorrelate bias.
        self.size = (max(2, int(proc_size[0] * s) // 2 * 2), max(2, int(proc_size[1] * s) // 2 * 2))
        self.to_proc = np.array([proc_size[0] / self.size[0], proc_size[1] / self.size[1]])
        self.window = cv2.createHanningWindow(self.size, cv2.CV_32F)
        self.prev: np.ndarray | None = None

    def _edges(self, proc: np.ndarray) -> np.ndarray:
        ec = self.cfg["edge"]
        small = cv2.resize(proc, self.size, interpolation=cv2.INTER_AREA)
        return edge_image(small, ec["pre_blur_sigma"], ec["norm_percentile"])

    def reset(self, proc: np.ndarray) -> None:
        self.prev = self._edges(proc)

    def update(self, proc: np.ndarray) -> SceneStep:
        cur = self._edges(proc)
        # Copies: OpenCV 5 phaseCorrelate modifies src2 in place.
        (dx, dy), resp = cv2.phaseCorrelate(self.prev.copy(), cur.copy(), self.window)
        self.prev = cur
        t = translation(dx * self.to_proc[0], dy * self.to_proc[1])
        return SceneStep(t, float(resp), resp >= self.cfg["motion"]["scene_min_response"])


# ---------------------------------------------------------------- estimation

def flake_size(mask: np.ndarray) -> float:
    """Longest bbox side, processing px."""
    b = masks.bbox(mask)
    return float(max(b[2], b[3])) if b else 0.0


def roi_around(mask: np.ndarray, pad_min_px: int, pad_frac: float) -> tuple[int, int, int, int] | None:
    b = masks.bbox(mask)
    if b is None:
        return None
    x, y, w, h = b
    pad = int(round(max(pad_min_px, pad_frac * max(w, h))))
    H, W = mask.shape
    return max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)


def _ecc(tmpl: np.ndarray, inp: np.ndarray, tmpl_mask: np.ndarray, w0: np.ndarray,
         iters: int, eps: float, gauss: int) -> tuple[float, np.ndarray]:
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps)
    w = w0.astype(np.float32).copy()
    if hasattr(cv2, "findTransformECCWithMask"):
        # Band on the template side: it is built from the previous mask, so it
        # is exactly where the flake was, independent of the motion guess.
        ones = np.full(inp.shape, 255, np.uint8)
        cc, w = cv2.findTransformECCWithMask(tmpl, inp, tmpl_mask, ones, w, cv2.MOTION_EUCLIDEAN, crit, gauss)
    else:
        # Older OpenCV: only an input-side mask; place the band at the guessed position.
        band = cv2.warpAffine(tmpl_mask, w0.astype(np.float32), inp.shape[::-1], flags=cv2.INTER_NEAREST)
        cc, w = cv2.findTransformECC(tmpl, inp, w, cv2.MOTION_EUCLIDEAN, crit, band, gauss)
    if not np.isfinite(cc) or not np.all(np.isfinite(w)):
        raise cv2.error("ECC produced non-finite values")
    return float(cc), w.astype(np.float64)


def resize_transform(src_size: tuple[int, int], dst_size: tuple[int, int]) -> np.ndarray:
    """2x3 map from pixel coords of an image to those of its cv2.resize copy.

    Per axis and about pixel centres (x' = (x + 0.5) * s - 0.5): odd sizes
    make the two scales differ from 0.5, and under rotation the centre
    offset matters too.
    """
    sx, sy = dst_size[0] / src_size[0], dst_size[1] / src_size[1]
    return np.array([[sx, 0.0, 0.5 * sx - 0.5], [0.0, sy, 0.5 * sy - 0.5]])


def conjugate(w: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Express warp `w` in the coordinates that `s` maps into: s . w . s^-1."""
    return (to3(s) @ to3(w) @ np.linalg.inv(to3(s)))[:2]


def _ecc_coarse_to_fine(e_prev, e_cur, band, w_guess, mc) -> tuple[float, np.ndarray]:
    """2x-downscaled pass for a wider capture range, then full processing scale."""
    w = w_guess
    h, wd = e_prev.shape
    if min(h, wd) >= 2 * mc["min_roi_px"]:
        size = (wd // 2, h // 2)
        small = [cv2.resize(e, size, interpolation=cv2.INTER_AREA) for e in (e_prev, e_cur)]
        band_s = cv2.resize(band, size, interpolation=cv2.INTER_NEAREST)
        down = resize_transform((wd, h), size)
        try:
            cc, wc = _ecc(small[0], small[1], band_s, conjugate(w_guess, down),
                          mc["ecc_iters_coarse"], mc["ecc_eps"], mc["ecc_gauss"])
            if cc >= mc["min_corr"]:
                w = conjugate(wc, resize_transform(size, (wd, h)))
        except cv2.error:
            pass  # the fine pass still starts from the guess
    return _ecc(e_prev, e_cur, band, w, mc["ecc_iters_fine"], mc["ecc_eps"], mc["ecc_gauss"])


def _phase(e_prev: np.ndarray, e_cur: np.ndarray) -> tuple[float, np.ndarray]:
    # Even size: OpenCV 5 phaseCorrelate reports a 0.5 px shift along an odd
    # axis even for identical images. Cropping the far edge keeps the origin.
    h, w = (s // 2 * 2 for s in e_prev.shape)
    a, b = e_prev[:h, :w], e_cur[:h, :w]
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    # Copies: OpenCV 5 phaseCorrelate modifies src2 in place when no DFT padding is needed.
    (dx, dy), resp = cv2.phaseCorrelate(a.copy(), b.copy(), win)
    return float(resp), translation(dx, dy)


def _try_ecc(e_prev, e_cur, band, w0, mc) -> tuple[float, np.ndarray | None, str]:
    """(corr, roi warp or None, failure note)."""
    try:
        corr, w = _ecc_coarse_to_fine(e_prev, e_cur, band, w0, mc)
    except cv2.error as e:
        return 0.0, None, f"ecc failed: {str(getattr(e, 'err', e))[:40]}"
    if corr < mc["min_corr"]:
        return corr, None, f"ecc corr {corr:.2f} < {mc['min_corr']}"
    return corr, w, ""


def estimate(prev: np.ndarray, cur: np.ndarray, prev_mask: np.ndarray, guess: np.ndarray, cfg: dict,
             scene: SceneStep | None = None) -> MotionResult:
    """Motion of the flake from `prev` to `cur` (BGR, processing scale).

    `guess` (2x3, global) is the constant-velocity prediction; it seeds ECC.
    `scene`, if reliable, is a second seed and an identity check: the flake
    may drift relative to the substrate (stamp pickup) but not jump.
    When the result is unreliable, step = guess; the caller decides how to coast.
    """
    mc = cfg["motion"]
    ec = cfg["edge"]
    roi = roi_around(prev_mask, mc["pad_min_px"], mc["pad_frac"])
    if roi is None:
        return MotionResult(guess, 0.0, "none", False, None, "empty mask")
    x0, y0, x1, y1 = roi
    if min(x1 - x0, y1 - y0) < mc["min_roi_px"]:
        return MotionResult(guess, 0.0, "none", False, roi, "roi too small")

    sl = (slice(y0, y1), slice(x0, x1))
    e_prev = edge_image(prev[sl], ec["pre_blur_sigma"], ec["norm_percentile"])
    e_cur = edge_image(cur[sl], ec["pre_blur_sigma"], ec["norm_percentile"])
    band = masks.as_u8(masks.dilate(prev_mask[sl], mc["band_px"]))

    size = flake_size(prev_mask)
    centre = masks.centroid(prev_mask)
    # Absolute floor: on 10 fps clips the stage moves up to 44 px/frame at
    # processing scale, so 0.5 x size alone rejects genuine motion of small
    # flakes (recording1: a 38 px flake jumping 40 px after a repeated frame).
    max_step = max(mc["max_step_frac"] * size, mc["max_step_px"])

    def implausible(m: np.ndarray) -> str:
        """Why a step cannot be the flake's motion ("" if plausible).

        The rotation check matters as much as the step check: a wrong ECC
        optimum can rotate the ROI ~25 deg about the flake, which barely moves
        its centroid. Real stage motion has no rotation (<= 0.3 deg/frame in
        all clips) and synthetic stays under 1 deg/frame.
        """
        shift, rot = point_shift(m, centre), abs(rotation_deg(m))
        if shift > max_step:
            return f"step {shift:.1f} px > {max_step:.1f} px"
        if rot > mc["max_rot_deg"]:
            return f"rotation {rot:.1f} deg > {mc['max_rot_deg']}"
        if scene is not None and scene.reliable:
            q = m[:, :2] @ np.asarray(centre) + m[:, 2]
            off = float(np.hypot(*(q - (np.asarray(centre) + scene.step[:, 2]))))
            if off > mc["identity_tol_px"]:
                return f"disagrees with scene motion by {off:.1f} px"
        return ""

    # Start points: the constant-velocity guess, then zero motion. The second
    # matters on real clips, where 20-30% of frames during stage moves repeat
    # the previous frame exactly; from a ~7 px velocity guess ECC's narrow
    # basin on edge images does not reach the true zero shift. Each result
    # must also be plausible, otherwise the next start is tried.
    origin = (x0, y0)
    seeds = [guess]
    if scene is not None and scene.reliable:
        seeds.append(scene.step)
    seeds.append(motion_identity())
    kept: list[np.ndarray] = []
    for g in seeds:  # skip seeds that put the flake within 0.5 px of an earlier one
        if all(seed_distance(g, k, centre) > 0.5 for k in kept):
            kept.append(g)
    starts = [global_to_roi(g, origin) for g in kept]
    notes: list[str] = []
    for w0 in starts:
        corr, w, why = _try_ecc(e_prev, e_cur, band, w0, mc)
        if w is not None:
            step = roi_to_global(w, origin)
            why = implausible(step)
            if not why:
                return MotionResult(step, corr, "ecc", True, roi, "; ".join(notes))
        notes.append(why)

    resp, t = _phase(e_prev, e_cur)
    if resp < mc["phase_min_response"]:
        notes.append(f"phase response {resp:.2f} < {mc['phase_min_response']}")
        return MotionResult(guess, resp, "none", False, roi, "; ".join(notes))
    # Phase gives a robust translation; let ECC add rotation from there.
    c2, w, why = _try_ecc(e_prev, e_cur, band, global_to_roi(t, origin), mc)
    if w is not None:
        step = roi_to_global(w, origin)
        why = implausible(step)
        if not why:
            notes.append("ecc from phase init")
            return MotionResult(step, c2, "ecc", True, roi, "; ".join(notes))
    notes.append(why)
    why = implausible(t)
    if why:
        notes.append(why)
        return MotionResult(guess, resp, "phase", False, roi, "; ".join(notes))
    return MotionResult(t, resp, "phase", True, roi, "; ".join(notes))


# ---------------------------------------------------------------- substrate vs. a keyframe

class SubstrateAnchor:
    """Where the substrate is now relative to the selection frame.

    Corner features of the keyframe (flakes, particles: not fringes, which
    are lines) are followed by pyramidal LK straight from the keyframe to
    the current frame, forward/back checked, and fitted with RANSAC
    (translation + rotation + scale ~1). Measuring against the keyframe,
    not chaining frame-to-frame steps, is what keeps it from drifting: on
    260911161447 (stamp sweeping past static flakes) chained steps drifted
    30 px over 37 s, the keyframe estimate stayed within 1 px. SceneMotion
    (phase correlation) is fooled by the moving fringe pattern there too.

    When the keyframe can no longer be matched (a long stage move), the
    last frame that matched becomes the new keyframe, carrying its
    transform. `current` is None when the substrate motion is unknown.
    """

    def __init__(self, gray0: np.ndarray, cfg: dict):
        self.mc = cfg["motion"]
        self.current: np.ndarray | None = IDENTITY.copy()   # keyframe-0 -> now
        self._set_key(gray0, IDENTITY.copy())
        self._last_good = (gray0, IDENTITY.copy())

    def _set_key(self, gray: np.ndarray, acc: np.ndarray) -> None:
        h, w = gray.shape
        allowed = np.zeros((h, w), np.uint8)
        b = 8
        allowed[b:h - b, b:w - b] = 255
        self.key, self.key_acc = gray, acc
        self.pts = cv2.goodFeaturesToTrack(gray, self.mc["anchor_features"], 0.02, 8, mask=allowed)

    def _match(self, gray: np.ndarray) -> np.ndarray | None:
        mc = self.mc
        if self.pts is None or len(self.pts) < mc["anchor_min_inliers"]:
            return None
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(self.key, gray, self.pts, None, maxLevel=4)
        if nxt is None:
            return None
        back, bok, _ = cv2.calcOpticalFlowPyrLK(gray, self.key, nxt, None, maxLevel=4)
        if back is None:
            return None
        good = (ok.ravel() > 0) & (bok.ravel() > 0) & (np.linalg.norm(back - self.pts, axis=2).ravel() < 1.0)
        a, b = self.pts[good, 0], nxt[good, 0]
        if len(a) < mc["anchor_min_inliers"]:
            return None
        m, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if m is None or inl is None:
            return None
        keep = inl.ravel().astype(bool)
        h, w = gray.shape
        spread = np.ptp(a[keep], axis=0) if keep.any() else np.zeros(2)
        if (keep.sum() < mc["anchor_min_inliers"] or keep.mean() < 0.5
                or min(spread) < 0.15 * min(h, w) or not 0.97 < np.hypot(m[0, 0], m[1, 0]) < 1.03):
            return None
        return m

    def update(self, gray: np.ndarray) -> np.ndarray | None:
        m = self._match(gray)
        if m is None and self._last_good[0] is not self.key:
            self._set_key(*self._last_good)          # re-key on the last matched frame
            m = self._match(gray)
        if m is None:
            self.current = None
            return None
        self.current = compose(m, self.key_acc)
        self._last_good = (gray, self.current)
        return self.current
