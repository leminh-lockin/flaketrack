"""Pixel-accurate outlines for tiny and faint flakes.

The network finds the flake; this module places its boundary.

Physics: a flake multiplies the substrate's reflectance by a fixed colour
ratio, and the microscope blurs that step with its point-spread function. In
the blurred image the true edge sits where the flake signal is HALF way between
substrate and flake interior (for any symmetric blur). So:

  1. Background: fit a smooth (quadratic) surface per colour channel to the
     pixels in a ring around the flake - follows vignetting, gradients and the
     slow part of interference rings.
  2. Flake signal: project (I / background - 1) onto the flake's own colour
     contrast direction (a matched filter). That is ~1 inside the flake, ~0 on
     substrate, uses all three channels, and suppresses noise in other colour
     directions - faint flakes are often a colour shift more than a brightness one.
  3. Boundary = the 0.5 level of that signal, evaluated at 4x upsampling so the
     edge is placed to a fraction of a pixel, then area-correctly resampled.
  4. Temporal integration (optional): a flake does not move on the wafer, so the
     last few frames, aligned by the tracked motion, are combined by a median
     before steps 1-3. Noise drops ~sqrt(N); a sweeping ring is rejected by the
     median.

The result is accepted only if it agrees with the network's outline (overlap
and size), otherwise the network's outline is kept.
"""
from __future__ import annotations

import cv2
import numpy as np


def _design(xs: np.ndarray, ys: np.ndarray, cx: float, cy: float, sc: float) -> np.ndarray:
    u, v = (xs - cx) / sc, (ys - cy) / sc
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], 1)


def fit_background(img: np.ndarray, flake: np.ndarray, ring_px: float) -> np.ndarray | None:
    """Quadratic background per channel from a ring around `flake` (bool)."""
    k = max(3, int(round(ring_px)))
    near = cv2.dilate(flake.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2)) > 0
    guard = cv2.dilate(flake.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    ring = near & ~guard
    ys, xs = np.nonzero(ring)
    if len(xs) < 30:
        return None
    f = img.astype(np.float32)
    H, W = flake.shape
    cy, cx, sc = H / 2, W / 2, max(H, W) / 2
    A = _design(xs.astype(np.float32), ys.astype(np.float32), cx, cy, sc)
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    G = _design(gx.ravel(), gy.ravel(), cx, cy, sc)
    bg = np.empty_like(f)
    for c in range(3):
        y = f[ys, xs, c]
        # robust: two passes, dropping the worst 20 % (dust, neighbouring flakes in the ring)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = np.abs(A @ coef - y)
        keep = r <= np.quantile(r, 0.8)
        coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        bg[..., c] = (G @ coef).reshape(H, W)
    return np.maximum(bg, 1.0)


def background_residual(img: np.ndarray, bg: np.ndarray, flake: np.ndarray, ring_px: float) -> float:
    """How much structure the smooth background does NOT explain around the flake
    (median |I/bg - 1| over the ring, max over channels). Interference rings,
    neighbouring flakes and residue all raise it."""
    k = max(3, int(round(ring_px)))
    near = cv2.dilate(flake.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2)) > 0
    guard = cv2.dilate(flake.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    ring = near & ~guard
    if ring.sum() < 30:
        return 1.0
    rel = np.abs(img.astype(np.float32)[ring] / bg[ring] - 1.0)
    return float(np.median(rel, 0).max())


def flake_signal(img: np.ndarray, bg: np.ndarray, core: np.ndarray) -> tuple[np.ndarray, float]:
    """Matched-filter signal, ~1 inside the flake and ~0 on substrate; also the
    contrast magnitude |d| of the flake (for deciding if it is resolvable)."""
    rel = img.astype(np.float32) / bg - 1.0
    d = np.median(rel[core], 0) if core.sum() >= 3 else rel[core].mean(0)
    n2 = float(d @ d)
    if n2 < 1e-8:
        return np.zeros(core.shape, np.float32), 0.0
    return (rel @ d) / n2, float(np.sqrt(n2))


def half_max_mask(sig: np.ndarray, seed: np.ndarray, up: int = 4, level: float = 0.5) -> np.ndarray:
    """0.5-level region of `sig` connected to `seed`, placed at 1/`up` pixel and
    returned as a native-resolution mask (pixel in if >= half of it is in)."""
    H, W = sig.shape
    s = cv2.GaussianBlur(sig, (0, 0), 0.6)  # tame pixel noise before the level cut
    su = cv2.resize(s, (W * up, H * up), interpolation=cv2.INTER_CUBIC)
    m = (su >= level).astype(np.uint8)
    n, lab = cv2.connectedComponents(m, connectivity=8)
    half_max_mask.last_contours = []
    if n < 2:
        return np.zeros((H, W), bool)
    seed_u = cv2.resize(seed.astype(np.uint8), (W * up, H * up), interpolation=cv2.INTER_NEAREST) > 0
    hits = np.bincount(lab[seed_u], minlength=n)
    hits[0] = 0
    if hits.max() == 0:
        return np.zeros((H, W), bool)
    comp = (lab == int(np.argmax(hits))).astype(np.float32)
    cs, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # contour at 1/up px: pixel centres of the upsampled grid map to (i + 0.5) / up - 0.5 natively
    half_max_mask.last_contours = [(c[:, 0, :].astype(np.float32) + 0.5) / up - 0.5 for c in cs if len(c) >= 3]
    cov = cv2.resize(comp, (W, H), interpolation=cv2.INTER_AREA)
    out = cov >= 0.5
    if out.any():
        ff = out.astype(np.uint8)
        h2, w2 = ff.shape
        fill = np.zeros((h2 + 2, w2 + 2), np.uint8)
        inv = ff.copy()
        cv2.floodFill(inv, fill, (0, 0), 1)
        out = out | (inv == 0)
    return out


class BoundaryRefiner:
    """Places the outline at the half-maximum of the flake signal, optionally on
    a temporal median of recent motion-aligned frames."""

    def __init__(self, n_frames: int = 5, max_area: float = 60000.0, tiny_px: int = 24):
        self.n = n_frames
        self.tiny_px = tiny_px  # flakes up to this extent use the peak (FWHM) level
        self.max_area = max_area  # big flakes: the network's outline is already pixel-accurate enough
        self.buf: list[tuple[np.ndarray, np.ndarray]] = []  # (roi image, roi top-left in current coords)

    def reset(self) -> None:
        self.buf = []

    @staticmethod
    def _residual_shift(ref: np.ndarray, moving: np.ndarray, max_px: float = 2.0) -> tuple[np.ndarray, bool]:
        """Sub-pixel shift of `moving` relative to `ref` (both ROI-sized, `moving`
        may have NaN borders); ok=False when they do not match reliably."""
        valid = ~np.isnan(moving).any(2)
        if valid.mean() < 0.7:
            return np.zeros(2), False
        a = ref.mean(2).astype(np.float32)
        b = np.where(valid, np.nan_to_num(moving).mean(2), a).astype(np.float32)
        win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
        d = np.array([dx, dy])
        return d, bool(resp > 0.2 and np.abs(d).max() <= max_px)

    def shift(self, d: np.ndarray) -> None:
        """Scene moved by d (px) since the last frame: move stored ROIs with it."""
        self.buf = [(im, o + d) for im, o in self.buf]

    def __call__(self, frame: np.ndarray, net_mask: np.ndarray, use_time: bool = True) -> tuple[np.ndarray, dict]:
        info = {"used": False}
        if not net_mask.any() or net_mask.sum() > self.max_area:
            return net_mask, info
        ys, xs = np.nonzero(net_mask)
        ext = max(np.ptp(xs), np.ptp(ys)) + 1
        pad = int(max(12, 1.5 * ext))
        H, W = net_mask.shape
        x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
        x1, y1 = min(W, xs.max() + pad + 1), min(H, ys.max() + pad + 1)
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        m = net_mask[y0:y1, x0:x1]
        origin = np.array([x0, y0], np.float64)
        img = roi
        if use_time and self.n > 1:
            stack = [roi]
            for im, o in self.buf[-(self.n - 1):]:
                # place the stored ROI into this ROI's coordinates (sub-pixel)
                t = o - origin
                M = np.float32([[1, 0, t[0]], [0, 1, t[1]]])
                w = cv2.warpAffine(im, M, (roi.shape[1], roi.shape[0]), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan, np.nan, np.nan))
                # The motion estimate can be off by a pixel, which on a tiny flake
                # costs a third of its overlap: register to this frame directly
                # (sub-pixel phase correlation) and drop frames that do not match.
                d, ok = self._residual_shift(roi, w)
                if not ok:
                    continue
                if abs(d[0]) > 0.05 or abs(d[1]) > 0.05:
                    M = np.float32([[1, 0, t[0] - d[0]], [0, 1, t[1] - d[1]]])
                    w = cv2.warpAffine(im, M, (roi.shape[1], roi.shape[0]), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan, np.nan, np.nan))
                stack.append(w)
            if len(stack) >= 3:
                img = np.nanmedian(np.stack(stack), 0)
                img = np.where(np.isnan(img), roi, img).astype(np.float32)
            self.buf.append((roi.copy(), origin))
            self.buf = self.buf[-self.n:]
        core = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 if m.sum() > 20 else m
        if core.sum() < 2:
            core = m
        bg = fit_background(img, m, ring_px=max(6, 0.8 * ext))
        if bg is None:
            return net_mask, info
        sig, contrast = flake_signal(img, bg, core)
        resid = background_residual(img, bg, m, max(6, 0.8 * ext))
        info.update(contrast=contrast, resid=round(resid, 4))
        if contrast < 0.008:  # below ~1 %: not resolvable, keep the network's outline
            return net_mask, info
        if resid > 0.3 * contrast:
            # The surroundings are not a smooth background at this flake's contrast
            # level (e.g. stamp interference rings over a faint flake): a level cut
            # would follow ring stripes, so trust the network's outline instead.
            return net_mask, info
        # Half of the flake's PEAK signal (full width at half maximum): for a flake
        # about as small as the blur its interior never reaches the full level, so
        # half of the median would put the edge too far out.
        # Only for flakes near the blur size: a larger flake reaches its full
        # level inside, and if it is uneven (thicker part, wrinkle) its peak
        # is the thick part, so half of the peak would cut the thin part off.
        sb = cv2.GaussianBlur(sig, (0, 0), 0.6)[core]
        if ext <= self.tiny_px and core.sum() >= 3:
            ref_level = float(np.percentile(sb, 90))
        else:
            ref_level = float(np.median(sb)) if core.sum() >= 3 else 1.0
        hm = half_max_mask(sig, core, level=0.5 * max(ref_level, 0.3))
        if not hm.any():
            return net_mask, info
        inter = float((hm & m).sum())
        iou = inter / float((hm | m).sum())
        r = hm.sum() / max(m.sum(), 1)
        info.update(iou_net=round(iou, 3), ratio=round(float(r), 3))
        # the network's own core must stay inside: a refined outline that drops
        # part of the flake (a faint half of an uneven flake) is not an improvement
        cover = float((hm & core).sum()) / max(float(core.sum()), 1.0)
        info.update(cover=round(cover, 3))
        if iou < 0.55 or not (0.5 < r < 2.2) or cover < 0.9:
            return net_mask, info  # disagrees with the network: refinement leaked or failed
        out = np.zeros_like(net_mask)
        out[y0:y1, x0:x1] = hm
        info["used"] = True
        info["polygons"] = [c + np.array([x0, y0], np.float32) for c in half_max_mask.last_contours]
        return out, info
