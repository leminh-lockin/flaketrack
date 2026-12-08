"""GPU flake tracker: the prompted U-Net applied frame by frame.

    python -m flaketrack.learned.track --video V --out runs/x --init-point X Y \
        [--ckpt runs/learned/v1/best.pt] [--overlay]

Per frame:
  1. Scene motion: phase correlation of the whole (downscaled) frame against
     the previous one shifts the previous outline - the same idea as the
     classical tracker's scene step; it keeps a small flake inside the crop
     during fast stage moves.
  2. Crop: a square window around the shifted outline, side = 3 x the flake's
     extent (at least 256 px, native - small flakes are never downscaled).
  3. The network segments the flake the prompt points at; the connected
     component that best overlaps the prompt is kept, holes filled.
  4. Confidence = mean network probability inside the mask x area agreement
     with a slow running reference; OK / LOW / LOST like the classical tracker.

The first frame is prompted by the click instead, at several window sizes;
the smallest window whose answer does not touch the window border wins.

Outputs masks.jsonl / summary.json in the classical tracker's format, so
flaketrack/eval/metrics.py scores both the same way.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .. import masks
from ..video_io import MasksJsonlWriter, VideoReader
from .model import load
from .appearance import AppearanceLock, same_flake, signature
from .refine import BoundaryRefiner
from .render import OUT, gaussian_point

DEFAULT_CKPT = "runs/learned/v1/best.pt"


class SceneMotion:
    """Whole-frame translation between consecutive frames (phase correlation)."""

    def __init__(self, max_side: int = 480, min_response: float = 0.1):
        self.max_side, self.min_response = max_side, min_response
        self.prev = None
        self.win = None

    def __call__(self, frame: np.ndarray) -> tuple[float, float] | None:
        s = self.max_side / max(frame.shape[:2])
        g = cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g = g.astype(np.float32)
        g = g - cv2.GaussianBlur(g, (0, 0), 8)  # flatten vignetting / rings drift
        if self.win is None or self.win.shape != g.shape:
            self.win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
        out = None
        if self.prev is not None:
            (dx, dy), resp = cv2.phaseCorrelate(self.prev, g, self.win)
            if resp >= self.min_response:
                out = (dx / s, dy / s)
        self.prev = g
        return out


class FeatureMotion:
    """Whole-frame translation from ORB feature matches + RANSAC.

    More precise than phase correlation for fast stage pans (recording 4 moves
    ~15 px/frame at 5440 px), and robust to the parts of the scene that do NOT
    move with the wafer (vignetting, the stamp's interference rings) because
    RANSAC keeps only the majority motion. Falls back to phase correlation when
    too few features match (blank substrate)."""

    def __init__(self, max_side: int = 1280, min_inliers: int = 12):
        self.max_side, self.min_inliers = max_side, min_inliers
        self.orb = cv2.ORB_create(nfeatures=1500, fastThreshold=8)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.prev = None
        self.fallback = SceneMotion()
        self.last_inliers = 0
        self.last_A = None
        self.angles: list[float] = []

    def at(self, x: float, y: float, fallback: tuple[float, float] | None) -> tuple[float, float] | None:
        """Displacement of the scene point (x, y) over the last frame step."""
        if self.last_A is None:
            return fallback
        q = self.last_A @ np.array([x, y, 1.0])
        return float(q[0] - x), float(q[1] - y)

    def __call__(self, frame: np.ndarray) -> tuple[float, float] | None:
        s = min(1.0, self.max_side / max(frame.shape[:2]))
        g = cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
        kp, des = self.orb.detectAndCompute(g, None)
        fb = self.fallback(frame)
        out = None
        self.last_inliers = 0
        self.last_A = None
        if self.prev is not None and des is not None and self.prev[1] is not None:
            m = self.bf.match(self.prev[1], des)
            if len(m) >= self.min_inliers:
                a = np.float32([self.prev[0][x.queryIdx].pt for x in m])
                b = np.float32([kp[x.trainIdx].pt for x in m])
                S = np.diag([s, s, 1.0])  # full-res -> analysis scale
                # Model 1: pure translation (real stages slide), consensus of
                # match displacements.
                d = b - a
                best, n_t = None, 0
                rng = np.random.default_rng(len(m))
                for i in rng.choice(len(m), min(len(m), 200), replace=False):
                    k = int((np.abs(d - d[i]).max(1) < 1.5).sum())
                    if k > n_t:
                        best, n_t = d[i], k
                # Model 2: similarity (rotation + scale + translation) by RANSAC,
                # used only when it explains clearly more matches - a small
                # rotation error times a 5000 px lever arm is tens of px.
                A, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.5,
                                                     maxIters=500, confidence=0.995)
                n_s = int(inl.sum()) if inl is not None else 0
                ang = float(np.degrees(np.arctan2(A[1, 0], A[0, 0]))) if A is not None else 0.0
                self.angles = (self.angles + [ang])[-7:]
                # Real stages slide; a rotation estimate on real footage is
                # sporadic noise (blurred frames). Trust rotation only when the
                # recent frames consistently agree on it (a rotating camera).
                steady_rot = len(self.angles) >= 4 and abs(float(np.median(self.angles))) > 0.04
                if A is not None and steady_rot and n_s >= 0.8 * n_t:
                    n_in, Af = n_s, np.vstack([A, [0, 0, 1]])
                elif best is not None:
                    t = np.median(d[np.abs(d - best).max(1) < 1.5], 0)
                    n_in, Af = n_t, np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]], np.float64)
                else:
                    n_in, Af = 0, None
                # Below ~100 agreeing matches (texture-poor scenes) phase
                # correlation was measured to be the more accurate.
                if Af is not None and n_in >= max(self.min_inliers, 100):
                    Af = np.linalg.inv(S) @ Af @ S  # x' = S^-1 A S x, in full-resolution coordinates
                    self.last_A = Af[:2]
                    c = np.array([frame.shape[1] / 2, frame.shape[0] / 2, 1.0])
                    tt = self.last_A @ c - c[:2]
                    out = (float(tt[0]), float(tt[1]))
                self.last_inliers = n_in
        if out is None:
            out = fb
        self.prev = (kp, des)
        return out


class LearnedTracker:
    def __init__(self, ckpt: str = DEFAULT_CKPT, device: str = "cuda", ok_threshold: float = 0.6,
                 lost_after: int = 15, window_factor: float = 3.0, area_ema: float = 0.1, refine: bool = True,
                 appearance: bool = True, veto: bool = False):
        self.model = load(ckpt, device)
        self.device = device
        self.ok, self.lost_after, self.k, self.area_ema = ok_threshold, lost_after, window_factor, area_ema
        self.reliable_inliers = 200  # real lab videos match 700-1500 features per frame
        # Boundary placement at the half-maximum of the flake signal (see refine.py):
        # the network finds the flake, this puts its edge where the image says.
        self.refiner = BoundaryRefiner() if refine else None
        # What the flake looks like (appearance.py): corrects the predicted
        # position by patch matching, and vetoes outlines that do not show the
        # flake's colour change (empty substrate, a different neighbour).
        self.use_appearance = appearance
        # Colour veto: off by default. On real scans the appearance lock already
        # keeps the track on the flake, and a flake's colour legitimately changes
        # under stamp contact, which made the veto drop correct frames.
        self.use_veto = veto
        self.lock = AppearanceLock()
        self.sig_ref: np.ndarray | None = None
        self.scene = FeatureMotion()
        self.mask: np.ndarray | None = None  # last reported outline, full res
        self.polys = None  # sub-pixel refined outline of this frame, when the refiner produced it
        self.shown = None  # the matching refined mask (reporting only)
        # The flake's remembered shape and where it is in wafer coordinates. The
        # position may lie partly or wholly outside the frame: while the stage
        # pans away and back, it keeps moving with the scene so the flake is
        # found again when it returns.
        self.tmpl: np.ndarray | None = None
        self.pos = np.zeros(2)  # (x, y) of the template's top-left corner
        # Where the flake must be if it sits still on the wafer: the first
        # outline's centre moved by measured scene motion only. Accepted
        # outlines may stray from it only by a small amount that grows with the
        # distance the camera travelled (motion-estimate error), so per-frame
        # corrections cannot add up to a creep - e.g. an outline sliding along
        # with a contact front sweeping over a faint flake on a static camera.
        self.anchor = np.zeros(2)
        self.travel = 0.0
        self.ref_area = 0.0
        self.bad = 0
        self.status = "OK"

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _window(shape, cx: float, cy: float, side: int) -> tuple[int, int, int]:
        H, W = shape[:2]
        side = int(min(side, H, W))
        x0 = int(np.clip(round(cx - side / 2), 0, W - side))
        y0 = int(np.clip(round(cy - side / 2), 0, H - side))
        return x0, y0, side

    @torch.no_grad()
    def _infer(self, crops: list[np.ndarray], prompts: list[np.ndarray]) -> np.ndarray:
        img = torch.from_numpy(np.stack([c.transpose(2, 0, 1) for c in crops])).to(self.device)
        pr = torch.from_numpy(np.stack(prompts)[:, None].astype(np.float32)).to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.sigmoid(self.model(img, pr).float())[:, 0].cpu().numpy()

    @staticmethod
    def _crop(frame, x0, y0, side):
        c = frame[y0:y0 + side, x0:x0 + side]
        return cv2.resize(c, (OUT, OUT), interpolation=cv2.INTER_AREA) if side != OUT else np.ascontiguousarray(c)

    def _paste(self, prob: np.ndarray, shape, x0, y0, side) -> tuple[np.ndarray, np.ndarray]:
        p = cv2.resize(prob, (side, side), interpolation=cv2.INTER_LINEAR) if side != OUT else prob
        full = np.zeros(shape[:2], bool)
        full[y0:y0 + side, x0:x0 + side] = p > 0.5
        pfull = np.zeros(shape[:2], np.float32)
        pfull[y0:y0 + side, x0:x0 + side] = p
        return full, pfull

    @staticmethod
    def edge_support(crop: np.ndarray, comp: np.ndarray) -> float:
        """How much stronger the image gradient is on the outline than off it.
        A real flake boundary sits on an edge; a blob the network invents inside a
        large uniform flake (or on empty substrate) does not."""
        f = crop.astype(np.float32)
        g = np.zeros(crop.shape[:2], np.float32)
        for ch in range(3):  # colour edges: a faint flake may differ in hue only
            g = np.maximum(g, np.hypot(cv2.Sobel(f[..., ch], cv2.CV_32F, 1, 0), cv2.Sobel(f[..., ch], cv2.CV_32F, 0, 1)))
        c8 = comp.astype(np.uint8)
        edge = cv2.morphologyEx(c8, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        near = cv2.dilate(c8, np.ones((15, 15), np.uint8)) > 0
        inner = cv2.erode(c8, np.ones((7, 7), np.uint8)) > 0
        far = (near & ~cv2.dilate(edge.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)) | inner
        if not edge.any():
            return 0.0
        off = float(np.median(g[far])) if far.sum() > 8 else float(np.median(g))
        return float(np.mean(g[edge])) / (off + 2.0)

    # ------------------------------------------------------------ API
    def init(self, frame: np.ndarray, point: tuple[float, float]) -> np.ndarray:
        """Segment the clicked flake at several window sizes and keep the answer
        whose outline is best supported by image edges (ties: the smaller window).
        Taking the first non-border-touching answer, as v1 did, returned a small
        blob inside large uniform flakes, where the small window sees no edge."""
        x, y = point
        H, W = frame.shape[:2]
        sides = [s for s in (256, 512, 1024, 2048, 4096) if s <= min(H, W)] or [min(H, W)]
        wins = [self._window(frame.shape, x, y, s) for s in sides]
        crops = [self._crop(frame, *w) for w in wins]
        prompts = [gaussian_point((OUT, OUT), (x - x0) * OUT / s, (y - y0) * OUT / s) for x0, y0, s in wins]
        probs = self._infer(crops, prompts)
        cands, fallback = [], (-1.0, None)
        for (x0, y0, s), pr, crop in zip(wins, probs, crops):
            m = pr > 0.5
            n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
            cx, cy = int(np.clip((x - x0) * OUT / s, 0, OUT - 1)), int(np.clip((y - y0) * OUT / s, 0, OUT - 1))
            if n < 2:
                continue
            k = lab[cy, cx]
            if k == 0:  # click just outside the predicted region: nearest component
                d = cv2.distanceTransform((lab == 0).astype(np.uint8), cv2.DIST_L2, 3)
                if d[cy, cx] > 4:
                    continue
                ys, xs = np.nonzero(lab)
                k = lab[ys, xs][np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)]
            comp = lab == k
            ys, xs = np.nonzero(comp)
            touches = xs.min() <= 1 or ys.min() <= 1 or xs.max() >= OUT - 2 or ys.max() >= OUT - 2
            p = float(pr[comp].mean())
            if p > fallback[0]:
                fallback = (p, (x0, y0, s, comp))
            if touches or max(np.ptp(xs), np.ptp(ys)) >= 0.7 * OUT or comp.sum() < 3:
                continue
            cands.append((p * min(self.edge_support(crop, comp), 6.0), s, (x0, y0, s, comp)))
        if cands:
            top = max(c[0] for c in cands)
            # smallest window within 15 % of the best score: finest detail for small flakes
            chosen = min((c for c in cands if c[0] >= 0.85 * top), key=lambda c: c[1])[2]
        else:
            chosen = fallback[1]
        if chosen is None:
            raise RuntimeError("no flake found at the click")
        x0, y0, s, comp = chosen
        full, _ = self._paste(comp.astype(np.float32), frame.shape, x0, y0, s)
        full = masks.fill_holes(full)
        # Refine: the winning window may be large (coarse, blocky outline once
        # upsampled). Re-segment once in a window sized to the flake, prompted
        # with this outline - the same view every later frame gets.
        ys, xs = np.nonzero(full)
        ext = max(np.ptp(xs), np.ptp(ys)) + 1
        side = int(max(OUT, self.k * ext))
        if side < s:
            wx0, wy0, ws = self._window(frame.shape, xs.mean(), ys.mean(), side)
            pr = full[wy0:wy0 + ws, wx0:wx0 + ws].astype(np.float32)
            pr = cv2.resize(pr, (OUT, OUT), interpolation=cv2.INTER_AREA) if ws != OUT else pr
            pr = (pr >= min(0.5, pr.max())).astype(np.float32)
            prob = self._infer([self._crop(frame, wx0, wy0, ws)], [pr])[0]
            pw = cv2.resize(prob, (ws, ws), interpolation=cv2.INTER_LINEAR) if ws != OUT else prob
            prior_w = full[wy0:wy0 + ws, wx0:wx0 + ws]
            ref = masks.component_best_overlap(pw > 0.5, prior_w)
            if ref.any():
                ref = masks.fill_holes(ref)
                inter = float((ref & prior_w).sum())
                iou = inter / float((ref | prior_w).sum())
                # a third of the size is allowed: the first, coarse answer often
                # includes the bright halo stamp videos show around a flake
                if (iou > 0.3 or (ref & prior_w).sum() >= 0.9 * ref.sum()) and 0.33 < ref.sum() / max(prior_w.sum(), 1) < 2.0:
                    full = np.zeros(frame.shape[:2], bool)
                    full[wy0:wy0 + ws, wx0:wx0 + ws] = ref
        self.polys = None
        self.shown = None
        if self.refiner is not None:
            self.refiner.reset()
            shown, rinfo = self.refiner(frame, full, use_time=False)
            self.polys = rinfo.get("polygons")
            if self.polys:
                self.shown = shown
        self.mask = full
        self._set_template(self.mask)
        ays, axs = np.nonzero(full)
        self.anchor = np.array([axs.mean(), ays.mean()])
        self.travel = 0.0
        self.ref_area = float(self.mask.sum())
        self.area_long = self.ref_area  # slow reference: a gradual shrink must not redefine the flake
        self.scene = FeatureMotion()  # a new click starts a new track
        self.scene(frame)
        self.lock = AppearanceLock()
        self.sig_ref = None
        self.vel = np.zeros(2)  # flake's last per-frame image motion (px)
        self.motion_ema = 0.0  # how much the camera has been moving lately (px/frame)
        if self.use_appearance:
            self.lock.store(frame, self.mask, first=True)
            self.sig_ref = signature(frame, self.mask)
        self.status, self.bad = "OK", 0
        return self.output()

    def _set_template(self, m: np.ndarray) -> None:
        ys, xs = np.nonzero(m)
        self.tmpl = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
        self.pos = np.array([xs.min(), ys.min()], np.float64)

    def _render(self, shape) -> np.ndarray:
        """The template drawn at its current position, clipped to the frame."""
        H, W = shape[:2]
        h, w = self.tmpl.shape
        x0, y0 = int(round(self.pos[0])), int(round(self.pos[1]))
        out = np.zeros((H, W), bool)
        xs, ys, xe, ye = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if xe > xs and ye > ys:
            out[ys:ye, xs:xe] = self.tmpl[ys - y0:ye - y0, xs - x0:xe - x0]
        return out

    @staticmethod
    def _shape_iou(a: np.ndarray, b: np.ndarray) -> float:
        """IoU of two masks after moving b so the centroids coincide (shape only)."""
        ya, xa = np.nonzero(a)
        yb, xb = np.nonzero(b)
        if not len(ya) or not len(yb):
            return 0.0
        ca = np.array([ya.mean(), xa.mean()])
        cb = np.array([yb.mean(), xb.mean()])
        pa = np.stack([ya, xa], 1) - np.round(ca).astype(int)
        pb = np.stack([yb, xb], 1) - np.round(cb).astype(int)
        lo = np.minimum(pa.min(0), pb.min(0))
        hi = np.maximum(pa.max(0), pb.max(0)) - lo + 1
        A = np.zeros(hi, bool)
        B = np.zeros(hi, bool)
        A[tuple((pa - lo).T)] = True
        B[tuple((pb - lo).T)] = True
        return float((A & B).sum()) / float((A | B).sum())

    def _select(self, pw: np.ndarray, prior_w: np.ndarray, expected: float, ext: float,
                strict: bool = True) -> tuple[np.ndarray, float]:
        """Pick the segment in the window that is this flake: plausible size,
        close to where scene motion says it should be, and the same shape as the
        remembered outline. A segment overlapping the prediction but shaped
        differently (a band of the stamp's interference ring sweeping over a
        faint flake, a touching neighbour flake) is refused - better to coast on
        the prediction for a few frames than to jump. Returns (mask, confidence)."""
        n, lab, st, cen = cv2.connectedComponentsWithStats((pw > 0.5).astype(np.uint8), connectivity=8)
        if n < 2 or not prior_w.any():
            return np.zeros(pw.shape, bool), 0.0
        py, px = np.nonzero(prior_w)
        pc = np.array([px.mean(), py.mean()])
        prior_crop = prior_w[py.min():py.max() + 1, px.min():px.max() + 1]
        tiny = expected < 120  # a few pixels across: shape is mostly pixelation, judge by size/position
        # With a reliable motion estimate the prediction is already within a few
        # pixels, so a flake cannot jump far or change size much in one frame;
        # a far / resized segment is something else (ring band, neighbour).
        # Without one (blank substrate, or re-acquiring a lost flake) allow more.
        max_d = (0.35 * ext + 12.0) if strict else 2.0 * max(ext, 40.0)
        r_lo, r_hi = (0.5, 2.0) if strict else (0.3, 3.0)
        best, best_score = None, 0.0
        order = np.argsort(-st[1:, cv2.CC_STAT_AREA])[:12] + 1
        for k in order:
            a = float(st[k, cv2.CC_STAT_AREA])
            r = a / max(expected, 1.0)
            if not (r_lo < r < r_hi):
                continue
            dpx = float(np.linalg.norm(cen[k] - pc))
            if dpx > max_d:
                continue
            d = dpx / max(ext, 40.0)
            x, y, w, h = st[k, :4]
            comp = lab[y:y + h, x:x + w] == k
            comp = masks.fill_holes(comp)
            sh = 1.0 if tiny else self._shape_iou(prior_crop, comp)
            if sh < 0.35:
                continue
            p = float(pw[y:y + h, x:x + w][comp].mean())
            overlap = bool((prior_w[y:y + h, x:x + w] & comp).any())
            # area is noisy for small flakes (blur, pixelation): soften its penalty
            ka = 0.5 if expected < 400 else 1.0
            score = p * min(1.0, sh / 0.6) * float(np.exp(-ka * abs(np.log(r)))) * float(np.exp(-max(0.0, d - 0.3)))
            score *= 1.0 if overlap else 0.8  # a jump to a non-overlapping segment needs a clear win
            if score > best_score:
                best_score = score
                best = (x, y, w, h, comp)
        if best is None:
            return np.zeros(pw.shape, bool), 0.0
        x, y, w, h, comp = best
        out = np.zeros(pw.shape, bool)
        out[y:y + h, x:x + w] = comp
        return out, best_score

    def step(self, frame: np.ndarray) -> tuple[np.ndarray, str, float]:
        H, W = frame.shape[:2]
        pos_prev = self.pos.copy()
        shift = self.scene(frame)
        reliable = self.scene.last_inliers >= self.reliable_inliers
        if shift is not None:
            th, tw = self.tmpl.shape
            fc = self.pos + np.array([tw / 2, th / 2])
            d_flake = np.array(self.scene.at(fc[0], fc[1], shift))
            d_anchor = np.array(self.scene.at(self.anchor[0], self.anchor[1], shift))
            self.pos = self.pos + d_flake
            self.anchor = self.anchor + d_anchor
            if self.refiner is not None:
                self.refiner.shift(d_flake)
            # motion-estimate error budget: small when many features agree
            self.travel += float(np.hypot(*d_anchor)) * (1.0 if reliable else 8.0)
        step_px = float(np.hypot(*d_anchor)) if shift is not None else 0.0
        duplicate = shift is not None and step_px < 0.05 and self.scene.last_inliers >= 1000
        if shift is not None and not duplicate:  # a repeated video frame says nothing about the camera
            self.motion_ema = 0.7 * self.motion_ema + 0.3 * step_px
        moving = self.motion_ema > 0.5 or shift is None
        if self.use_appearance and self.lock.first is not None and moving:
            # Put the prediction where the flake's own appearance is, within
            # the motion estimate's plausible error. Only while the camera
            # moves: on a still camera the motion estimate is exact, and moving
            # contact rings can pull a patch match off the flake.
            th, tw = self.tmpl.shape
            ty, tx = np.nonzero(self.tmpl)
            c = self.pos + np.array([tx.mean(), ty.mean()])
            ext0 = float(max(th, tw))
            radius = min(120.0, max(12.0, 0.6 * ext0) if reliable else max(24.0, 1.5 * ext0))
            loc, _ = self.lock.locate(frame, c, radius)
            if loc is None and float(np.hypot(*self.vel)) > 5.0 and not duplicate:
                # Fast scan: the feature motion can lock onto a near-repeat of the
                # scene and badly under- or over-shoot. Try where the flake would
                # be if the camera kept its recent velocity.
                c2 = pos_prev + self.vel + np.array([tx.mean(), ty.mean()])
                loc2, s2 = self.lock.locate(frame, c2, max(24.0, 1.5 * ext0))
                if loc2 is not None and s2 >= 0.7:
                    loc = loc2
            if loc is None:
                # Wider look around the prediction (a blurred frame mid-pan can
                # leave the motion estimate tens of px off), against the
                # clicked flake's own patch only, and only if it is unmistakable.
                loc, _ = self.lock.locate(frame, c, min(120.0, max(64.0, 3.0 * ext0)), first_only=True, min_score=0.8)
            if loc is not None:
                d = loc - c
                self.pos = self.pos + d
                if self.refiner is not None:
                    self.refiner.shift(d)
                if moving:
                    # the anchor follows the same motion-estimate error; on a
                    # static camera it stays put (guards against creep)
                    self.anchor = self.anchor + d
                if not duplicate:
                    self.vel = self.pos - pos_prev
        prior = self._render(frame.shape)
        visible = float(prior.sum()) / max(float(self.tmpl.sum()), 1.0)
        if visible < 0.3:
            # Mostly outside the field of view: nothing to segment. Keep moving
            # the remembered position with the scene and report it as lost.
            self.bad += 1
            self.status = "LOST"
            self.mask = prior
            self.polys, self.shown = None, None
            return np.zeros((H, W), bool), "LOST", 0.0
        ys, xs = np.nonzero(prior)
        ext = max(np.ptp(xs), np.ptp(ys)) + 1
        side = int(max(OUT, self.k * ext * (2 if self.status == "LOST" else 1)))
        x0, y0, s = self._window(frame.shape, xs.mean(), ys.mean(), side)
        crop = self._crop(frame, x0, y0, s)
        p_prompt = prior[y0:y0 + s, x0:x0 + s].astype(np.float32)
        p_prompt = cv2.resize(p_prompt, (OUT, OUT), interpolation=cv2.INTER_AREA) if s != OUT else p_prompt
        if p_prompt.max() > 0:
            p_prompt = (p_prompt >= min(0.5, p_prompt.max())).astype(np.float32)
        prob = self._infer([crop], [p_prompt])[0]
        # Work inside the window only: full-frame component labelling of a
        # 6 MP frame would cost more than the network.
        pw = cv2.resize(prob, (s, s), interpolation=cv2.INTER_LINEAR) if s != OUT else prob
        prior_w = prior[y0:y0 + s, x0:x0 + s]
        expected = self.ref_area * min(1.0, visible)
        strict = reliable and self.status != "LOST"
        cand_w, conf = self._select(pw, prior_w, expected, ext, strict)
        cand = np.zeros(frame.shape[:2], bool)
        cand[y0:y0 + s, x0:x0 + s] = cand_w
        cys, cxs = np.nonzero(cand) if cand_w.any() else (np.array([]), np.array([]))
        clipped = cand_w.any() and (cxs.min() <= 1 or cys.min() <= 1 or cxs.max() >= W - 2 or cys.max() >= H - 2)
        off_anchor = False
        if cand_w.any() and not clipped:
            lim = 0.15 * ext + 10.0 + 0.03 * self.travel
            if float(np.hypot(cxs.mean() - self.anchor[0], cys.mean() - self.anchor[1])) > lim:
                conf = min(conf, 0.29)  # would pull the flake off its place on the wafer: coast instead
                off_anchor = True
        size_bad = False
        if cand_w.any() and not clipped and visible >= 0.98:
            a_c = float(cand_w.sum())
            lo, hi = max(self.ref_area, self.area_long), min(self.ref_area, self.area_long)
            if (a_c < 0.45 * lo or a_c > 2.2 * max(hi, 1.0)) and conf >= 0.3:
                # A flake does not halve or double between frames: this is a part
                # of it (a contact ring hiding the rest) or something else merged
                # in. Report the remembered shape, flagged, instead.
                conf = min(conf, 0.29)
                size_bad = True
        sig = None
        if self.use_appearance and cand_w.any() and conf >= 0.3:
            sig = signature(frame, cand)
            # Only while the camera moves: the veto catches motion-estimate
            # errors that put the outline on empty substrate. On a still camera
            # (stamp videos) the flake's colour itself drifts as contact rings
            # sweep across it, and the position cannot jump anyway.
            if self.use_veto and moving and same_flake(sig, self.sig_ref) < 0.35:
                conf = min(conf, 0.29)  # does not look like this flake: do not report it as found
        # Boundary refinement only changes the outline that is REPORTED. The
        # tracker's own state (template, position, area) stays on the network's
        # outline: feeding a refined outline back made tracking less stable.
        self.polys, self.shown = None, None
        if self.refiner is not None and cand.any() and conf >= 0.3:
            shown, rinfo = self.refiner(frame, cand)
            if rinfo.get("polygons"):
                self.polys, self.shown = rinfo["polygons"], shown
        if conf >= self.ok:
            self.mask = cand
            if clipped or visible < 0.98:
                # cut by the frame edge: keep the remembered full shape, only
                # nudge its position by how far the visible part moved
                d = np.array([cxs.mean() - xs.mean(), cys.mean() - ys.mean()])
                if np.abs(d).max() < 0.25 * ext:
                    self.pos = self.pos + 0.5 * d
            else:
                inter = float((cand_w & prior_w).sum())
                iou = inter / max(float((cand_w | prior_w).sum()), 1.0)
                if iou >= 0.6:  # same flake, same place: refresh the remembered shape
                    self._set_template(cand)
                    if self.use_appearance:
                        self.lock.store(frame, cand)
                        if sig is not None and self.sig_ref is not None:
                            self.sig_ref = 0.9 * self.sig_ref + 0.1 * sig
                else:  # accept the outline but keep the shape memory (no erosion creep)
                    d = np.array([cxs.mean() - xs.mean(), cys.mean() - ys.mean()])
                    self.pos = self.pos + 0.5 * d
                self.ref_area = (1 - self.area_ema) * self.ref_area + self.area_ema * float(cand.sum())
                self.area_long = 0.99 * self.area_long + 0.01 * float(cand.sum())
            self.bad = 0
            self.status = "OK"
        else:
            self.bad += 1
            if cand.any() and conf >= 0.3:
                # Show it, flagged, but do NOT move the remembered position: an
                # uncertain frame (motion blur merging two touching flakes, a
                # ring band) nudging the prediction is how a track slides onto a
                # neighbour over two or three frames. Only confident frames move it.
                self.mask = cand
            else:
                self.mask = prior  # coast on scene motion
                self.polys, self.shown = None, None
            if off_anchor:  # put the prediction back where the flake must be
                h, w = self.tmpl.shape
                ty, tx = np.nonzero(self.tmpl)
                self.pos = self.anchor - np.array([tx.mean(), ty.mean()])
            # LOST means no plausible segment for a while - not merely an
            # uncertain one that keeps agreeing with the prediction.
            weak = not (cand.any() and conf >= 0.3) and not size_bad
            self.status = "LOST" if (self.bad > self.lost_after and weak) else "LOW"
        return self.output(), self.status, conf

    def output(self) -> np.ndarray:
        """The mask to report: the refined one when this frame produced it."""
        return self.shown if self.shown is not None else self.mask


def run(video: str | Path, out_dir: str | Path, point: tuple[float, float], ckpt: str = DEFAULT_CKPT,
        max_frames: int | None = None, overlay: bool = False) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    tr = LearnedTracker(ckpt)
    reader = VideoReader(video, 4)
    counts = {"OK": 0, "LOW": 0, "LOST": 0}
    n, t_model = 0, 0.0
    ow = None
    with MasksJsonlWriter(out / "masks.jsonl") as jw:
        for i, frame in reader:
            if max_frames is not None and i >= max_frames:
                break
            t0 = time.perf_counter()
            if i == 0:
                m, status, conf = tr.init(frame, point), "OK", 1.0
            else:
                m, status, conf = tr.step(frame)
            t_model += time.perf_counter() - t0
            counts[status] += 1
            if status == "LOST":
                polys = []
            else:
                polys = masks.to_polygons(m)
            jw.write(i, status, polys)
            if overlay:
                if ow is None:
                    s = min(1.0, 1280 / max(frame.shape[:2]))
                    size = (int(frame.shape[1] * s) // 2 * 2, int(frame.shape[0] * s) // 2 * 2)
                    ow = cv2.VideoWriter(str(out / "tracked.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), reader.fps, size)
                small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                col = {"OK": (0, 255, 0), "LOW": (0, 200, 255), "LOST": (0, 0, 255)}[status]
                for p in polys:
                    pts = (np.array(p) * size[0] / frame.shape[1]).astype(np.int32)
                    cv2.polylines(small, [pts], True, col, 2)
                cv2.putText(small, f"{i} {status} {conf:.2f}", (10, 30), 0, 0.8, col, 2)
                ow.write(small)
            n += 1
    if ow is not None:
        ow.release()
    t = time.perf_counter() - t_start
    summary = {"video": str(video), "frames": n, "fps": round(n / t, 2),
               "fps_tracker_only": round(n / max(t_model, 1e-9), 2), "counts": counts,
               "tracker": "learned", "ckpt": str(ckpt), "init": {"x": point[0], "y": point[1]}}
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="flaketrack.learned.track")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-point", nargs=2, type=float, required=True, metavar=("X", "Y"))
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--overlay", action="store_true")
    a = ap.parse_args(argv)
    s = run(a.video, a.out, tuple(a.init_point), a.ckpt, a.max_frames, a.overlay)
    print(json.dumps(s))


if __name__ == "__main__":
    main()
