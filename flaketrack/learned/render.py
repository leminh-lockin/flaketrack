"""Paste physically coloured synthetic flakes onto real background crops.

Two products:

* `train_sample`  - one 256x256 crop + prompt + exact mask, for training the
  GPU segmenter (flaketrack/learned/model.py).
* `make_clip`     - a short video with a moving camera over a real background
  frame, one target flake (+ distractors), a stamp-contact event that changes
  the flake's colour, and exact per-frame GT. Written in the same layout as
  flaketrack/eval/synthetic.py (video.mp4, gt_masks/, meta.json, init.json),
  so flaketrack/eval/metrics.py scores any tracker on it unchanged.

Colour comes from optics.py (thin-film interference): the flake multiplies
the real background by R_flake / R_background per channel. Shapes are
crystal-like: straight edges at multiples of 30 degrees (hBN/graphene/TMD
cleave along lattice directions), with random broken corners, optional
terraces of different thickness, and optional ragged edges.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import optics

OUT = 256  # training crop side, px


# ---------------------------------------------------------------- shapes

def crystal_mask(rng: np.random.Generator, extent: float, ss: int) -> tuple[np.ndarray, np.ndarray]:
    """Binary flake mask at supersample `ss` (side ~ extent*ss + margin) and a
    terrace map (0 = base thickness, 1 = thicker step) of the same size."""
    side = int(np.ceil(extent * ss * 1.15)) + 8
    c = side / 2
    yy, xx = np.mgrid[0:side, 0:side].astype(np.float32)
    # Convex polygon as an intersection of half-planes along lattice directions.
    base = rng.uniform(0, 30)
    n_planes = rng.integers(4, 9)
    angles = base + 30 * rng.choice(12, n_planes, replace=False) + rng.normal(0, 1.5, n_planes)
    aspect = rng.uniform(1.0, 3.0) if rng.random() < 0.6 else 1.0
    stretch_dir = np.deg2rad(rng.uniform(0, 180))
    m = np.ones((side, side), bool)
    r0 = extent * ss / 2
    for a in np.deg2rad(angles):
        nx, ny = np.cos(a), np.sin(a)
        # Distance to the cut shrinks for directions across the long axis.
        across = abs(np.cos(a - stretch_dir))
        dist = r0 * rng.uniform(0.55, 1.0) * (1 / aspect + (1 - 1 / aspect) * across)
        m &= (xx - c) * nx + (yy - c) * ny <= dist
    if m.sum() < 4 * ss * ss:  # degenerate - fall back to a disc
        m = (xx - c) ** 2 + (yy - c) ** 2 <= max(r0, ss) ** 2
    # Broken corners / notches: subtract random wedges near the boundary.
    for _ in range(rng.integers(0, 3)):
        a = np.deg2rad(base + 30 * rng.integers(12))
        p = np.array([c, c]) + r0 * rng.uniform(0.3, 0.9) * np.array([np.cos(a), np.sin(a)])
        b1, b2 = np.deg2rad(base + 30 * rng.integers(12, size=2))
        cut = (((xx - p[0]) * np.cos(b1) + (yy - p[1]) * np.sin(b1)) > 0) & \
              (((xx - p[0]) * np.cos(b2) + (yy - p[1]) * np.sin(b2)) > 0)
        trial = m & ~cut
        if trial.sum() > 0.5 * m.sum():
            m = trial
    # Ragged edge for some flakes (tears rather than cleaves).
    if rng.random() < 0.3 and extent > 12:
        noise = cv2.GaussianBlur(rng.normal(0, 1, (side, side)).astype(np.float32), (0, 0), ss * 2)
        dist_in = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        dist_out = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
        sdf = dist_in - dist_out
        m = sdf + noise / (np.abs(noise).max() + 1e-6) * ss * rng.uniform(1, 3) > 0
    # Keep the largest component only (the label must be one flake).
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n > 2:
        m = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    terrace = np.zeros_like(m, np.uint8)
    if rng.random() < 0.35 and extent > 15:
        a = np.deg2rad(base + 30 * rng.integers(12))
        off = rng.uniform(-0.4, 0.4) * r0
        terrace = (m & ((xx - c) * np.cos(a) + (yy - c) * np.sin(a) > off)).astype(np.uint8)
    return m, terrace


def coverage(mask_ss: np.ndarray, ss: int) -> np.ndarray:
    """Area fraction per output pixel of a supersampled binary mask."""
    h, w = mask_ss.shape
    h2, w2 = h // ss * ss, w // ss * ss
    m = mask_ss[:h2, :w2].astype(np.float32)
    return m.reshape(h2 // ss, ss, w2 // ss, ss).mean((1, 3))


# ---------------------------------------------------------------- appearance

@dataclass
class FlakeLook:
    ratio: np.ndarray          # (3,) BGR ratio of the base region
    terrace_ratio: np.ndarray  # (3,) BGR ratio of the thicker step
    optics: dict
    stack: optics.Stack


def random_look(rng: np.random.Generator, faint: bool | None = None,
                stack: optics.Stack | None = None) -> FlakeLook:
    stack = stack or optics.random_stack(rng)
    o = optics.random_flake_optics(rng, faint)
    r = optics.flake_ratio(o["material"], o["thickness_nm"], stack)
    t = optics.flake_ratio(o["material"], o["thickness_nm"] * rng.uniform(1.3, 3.0), stack)
    # Real optics differ from the idealised model (NA, lamp, sensor): jitter.
    j = rng.normal(1, 0.08, 3)
    r = 1 + (r - 1) * j
    t = 1 + (t - 1) * j
    return FlakeLook(r.astype(np.float32), t.astype(np.float32), o, stack)


def look_after_contact(look: FlakeLook, above: str = "PDMS") -> FlakeLook:
    """Same flake once the stamp touches it: the medium above changes."""
    s = optics.Stack(look.stack.oxide_nm, above, look.stack.gap_nm)
    o = look.optics
    r = optics.flake_ratio(o["material"], o["thickness_nm"], s)
    scale = (look.terrace_ratio - 1) / np.where(np.abs(look.ratio - 1) > 1e-4, look.ratio - 1, 1e-4)
    t = 1 + (r - 1) * np.clip(scale, -5, 5)
    return FlakeLook(r.astype(np.float32), t.astype(np.float32), o, s)


def contrast_strength(look: FlakeLook) -> float:
    return float(np.abs(look.ratio - 1).max())


def paste(img: np.ndarray, cov: np.ndarray, terr: np.ndarray, look: FlakeLook,
          x0: int, y0: int, psf_sigma: float, edge_line: float = 0.0, shading: float = 0.15) -> None:
    """Multiply img (float32 BGR, modified in place) by the flake's ratio map,
    with its top-left corner at (x0, y0). cov/terr are coverage maps at img scale."""
    h, w = cov.shape
    ys, xs = max(0, y0), max(0, x0)
    ye, xe = min(img.shape[0], y0 + h), min(img.shape[1], x0 + w)
    if ye <= ys or xe <= xs:
        return
    c = cov[ys - y0:ye - y0, xs - x0:xe - x0]
    t = terr[ys - y0:ye - y0, xs - x0:xe - x0]
    delta = (look.ratio - 1) + t[..., None] * (look.terrace_ratio - look.ratio)
    if shading and min(c.shape) > 8:
        # Gentle non-uniformity inside the flake (thickness gradient, bubbles).
        f = cv2.GaussianBlur(np.random.default_rng(int(c.sum() * 1000) % 2**31)
                             .normal(0, 1, c.shape).astype(np.float32), (0, 0), max(c.shape) / 6)
        delta = delta * (1 + shading * f[..., None] / (np.abs(f).max() + 1e-6))
    gain = 1 + c[..., None] * delta
    if edge_line:
        # Thin bright/dark line along the edge (edge scattering).
        grad = cv2.morphologyEx(c, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        gain = gain * (1 + edge_line * grad[..., None])
    if psf_sigma > 0.3:
        pad = int(3 * psf_sigma) + 1
        gain = cv2.copyMakeBorder(gain, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        gain = cv2.GaussianBlur(gain, (0, 0), psf_sigma)[pad:-pad, pad:-pad]
    img[ys:ye, xs:xe] *= gain


def render_flake(rng: np.random.Generator, extent: float, ss: int | None = None):
    ss = ss or (8 if extent < 24 else 4 if extent < 120 else 2)
    m, terr = crystal_mask(rng, extent, ss)
    return coverage(m, ss), coverage(terr.astype(bool), ss)


# ---------------------------------------------------------------- placement

def busyness(img: np.ndarray, footprint: float) -> np.ndarray:
    """Mean edge strength over a footprint-sized box at every pixel. A flake
    lying on top of other flakes is physically rare (and would make its GT
    region full of someone else's edges), so targets go where this is low."""
    g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    mag = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    k = max(3, int(footprint) | 1)
    return cv2.blur(mag, (k, k))


def quiet_point(rng: np.random.Generator, img: np.ndarray, footprint: float, centre: np.ndarray,
                radius: np.ndarray, quantile: float = 0.3) -> np.ndarray:
    """Random point within centre +/- radius whose busyness is in the lowest `quantile`."""
    b = busyness(img, footprint)
    x0, y0 = np.maximum(0, (centre - radius).astype(int))
    x1, y1 = np.minimum(np.array(img.shape[1::-1]) - 1, (centre + radius).astype(int))
    sub = b[y0:y1 + 1:2, x0:x1 + 1:2]
    ys, xs = np.nonzero(sub <= np.quantile(sub, quantile))
    i = rng.integers(len(xs))
    return np.array([x0 + 2 * xs[i], y0 + 2 * ys[i]], float)


# ---------------------------------------------------------------- training sample

def stamp_effects(rng: np.random.Generator, img: np.ndarray, p_ring: float = 0.25, p_tint: float = 0.2,
                  p_motion: float = 0.15, p_defocus: float = 0.1) -> np.ndarray:
    """What the real stamp/stage videos add on top of a flake, applied to the
    whole crop (flake included) so the flake's own contrast ratio is kept:
      * rainbow interference rings near the stamp's contact edge, sweeping over
        flakes as the stamp moves;
      * a contact-front tint: inside the contact region everything shifts in
        brightness and hue, with a soft edge that can cut through the flake;
      * linear motion blur from fast stage pans; defocus blur.
    Real videos showed the tracker jumping onto ring bands and losing faint
    flakes as the front passed - cases v1's training data almost never had."""
    H, W = img.shape[:2]
    if rng.random() < p_ring or rng.random() < p_tint:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        ang = rng.uniform(0, 2 * np.pi)
        R = rng.uniform(0.6, 4.0) * W  # contact circle, usually much larger than the crop
        cx = W / 2 + np.cos(ang) * (R + rng.uniform(-0.4, 0.4) * W)
        cy = H / 2 + np.sin(ang) * (R + rng.uniform(-0.4, 0.4) * W)
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) - R  # signed distance to the contact edge
        if rng.random() < p_ring / max(p_ring + p_tint, 1e-6):
            lam = rng.uniform(5, 40)
            amp = rng.uniform(0.04, 0.3)
            width = rng.uniform(1.5, 6) * lam
            env = np.exp(-0.5 * (r / width) ** 2)
            phase = rng.uniform(0, 2 * np.pi) + np.array([0.0, 2.1, 4.2]) * rng.uniform(0.3, 1.0)
            for c in range(3):
                img[..., c] *= 1 + amp * env * np.sin(2 * np.pi * r / lam + phase[c])
        else:
            tint = rng.normal(0, 0.08, 3) + rng.uniform(-0.15, 0.15)
            soft = 1 / (1 + np.exp(r / rng.uniform(2, 15)))
            img *= 1 + soft[..., None] * tint.astype(np.float32)
    if rng.random() < p_motion:
        L = int(rng.integers(3, 16))
        k = np.zeros((L, L), np.float32)
        k[L // 2, :] = 1
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), float(rng.uniform(0, 180)), 1.0), (L, L))
        img = cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))
    if rng.random() < p_defocus:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.8, 2.5))
    return img


def photometric(rng: np.random.Generator, img: np.ndarray) -> np.ndarray:
    img = img * rng.uniform(0.75, 1.25) * rng.normal(1, 0.04, 3).astype(np.float32)
    if rng.random() < 0.3:
        img = img + rng.normal(0, rng.uniform(1, 4), img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        q = int(rng.integers(60, 96))
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return img


def click_prompt(rng: np.random.Generator, mask: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    ys, xs = np.nonzero(dist >= 0.4 * dist.max())
    i = rng.integers(len(xs))
    return gaussian_point(mask.shape, xs[i] + rng.normal(0, 0.5), ys[i] + rng.normal(0, 0.5), sigma)


def gaussian_point(shape, x: float, y: float, sigma: float = 3.0) -> np.ndarray:
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    return np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / sigma ** 2)


def mask_prompt(rng: np.random.Generator, mask: np.ndarray) -> np.ndarray:
    """The previous frame's outline as a tracker would carry it: shifted by a
    motion-estimation error, slightly rotated/scaled, a bit too big or small."""
    ys, xs = np.nonzero(mask)
    ext = max(xs.max() - xs.min(), ys.max() - ys.min()) + 1
    cx, cy = xs.mean(), ys.mean()
    big_miss = rng.random() < 0.08
    sd = max(0.07 * ext, 1.2) * (3 if big_miss else 1)
    tx, ty = rng.normal(0, sd, 2)
    a = rng.normal(0, 3)
    s = rng.uniform(0.9, 1.1)
    m = cv2.getRotationMatrix2D((float(cx), float(cy)), float(a), float(s))
    m[:, 2] += (tx, ty)
    p = cv2.warpAffine(mask.astype(np.uint8), m, mask.shape[::-1], flags=cv2.INTER_NEAREST)
    k = int(rng.integers(-2, 3))
    if k and ext > 8:
        op = cv2.dilate if k > 0 else cv2.erode
        p = op(p, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(k) + 1,) * 2))
    if not p.any():
        p = mask.astype(np.uint8)
    return p.astype(np.float32)


def sample_extent(rng: np.random.Generator) -> float:
    """Flake extent in native px; log-uniform 4..900, so every size bucket
    (area < 100, 100-500, 500-2000, > 2000 px) gets plenty of samples."""
    return float(np.exp(rng.uniform(np.log(4), np.log(900))))


def train_sample(rng: np.random.Generator, bgs: list[np.ndarray], p_click: float = 0.35) -> dict:
    bg_full = bgs[rng.integers(len(bgs))]
    H, W = bg_full.shape[:2]
    ext_native = sample_extent(rng)
    win = int(np.clip(ext_native * rng.uniform(1.6, 5.0), OUT, min(H, W)))
    ext = ext_native * OUT / win  # extent at crop scale
    x0, y0 = rng.integers(0, W - win + 1), rng.integers(0, H - win + 1)
    crop = bg_full[y0:y0 + win, x0:x0 + win]
    crop = cv2.resize(crop, (OUT, OUT), interpolation=cv2.INTER_AREA) if win != OUT else crop.copy()
    if crop.mean() < 35:  # outside the microscope aperture: a flake here would be invisible but labelled
        return train_sample(rng, bgs, p_click)
    k = int(rng.integers(4))
    crop = np.rot90(crop, k).copy()
    if rng.random() < 0.5:
        crop = crop[:, ::-1].copy()
    img = crop.astype(np.float32)

    psf = rng.uniform(0.4, 2.5) * OUT / win + rng.uniform(0, 0.6)
    stack = optics.random_stack(rng)
    look = random_look(rng, stack=stack)
    if rng.random() < 0.3:
        # Contrast lost to stray light / defocus / viewing through the stamp:
        # the hard faint case (a few percent) that pure thin-film optics under-samples.
        k_att = rng.uniform(0.05, 0.5)
        look = FlakeLook(1 + (look.ratio - 1) * k_att, 1 + (look.terrace_ratio - 1) * k_att, look.optics, stack)
    cov, terr = render_flake(rng, ext)
    h, w = cov.shape
    if rng.random() < 0.65:
        cx, cy = quiet_point(rng, img, ext, np.array([OUT / 2, OUT / 2]), np.array([0.2, 0.2]) * OUT)
    else:  # sometimes on a busy spot anyway, for robustness
        cx = OUT / 2 + rng.uniform(-0.2, 0.2) * OUT
        cy = OUT / 2 + rng.uniform(-0.2, 0.2) * OUT
    tx, ty = int(round(cx - w / 2)), int(round(cy - h / 2))
    label = np.zeros((OUT, OUT), np.float32)
    ys, xs = max(0, ty), max(0, tx)
    ye, xe = min(OUT, ty + h), min(OUT, tx + w)
    label[ys:ye, xs:xe] = cov[ys - ty:ye - ty, xs - tx:xe - tx]
    label = (label >= 0.5).astype(np.uint8)
    if label.sum() < 3:
        return train_sample(rng, bgs, p_click)

    # Distractors first so the target is drawn on top of any overlap.
    for _ in range(rng.integers(0, 5)):
        d_look = random_look(rng, stack=stack) if rng.random() < 0.6 else \
            FlakeLook(1 + (look.ratio - 1) * rng.uniform(0.8, 1.2), look.terrace_ratio, look.optics, stack)
        d_ext = ext * rng.uniform(0.3, 1.5)
        dcov, dterr = render_flake(rng, d_ext)
        ang = rng.uniform(0, 2 * np.pi)
        touching = rng.random() < 0.25 and not np.allclose(d_look.ratio, look.ratio)
        dist = (ext + d_ext) / 2 * (rng.uniform(0.6, 0.9) if touching else rng.uniform(1.05, 2.5))
        dx = int(cx + dist * np.cos(ang) - dcov.shape[1] / 2)
        dy = int(cy + dist * np.sin(ang) - dcov.shape[0] / 2)
        paste(img, dcov, dterr, d_look, dx, dy, psf)
    paste(img, cov, terr, look, tx, ty, psf, edge_line=rng.uniform(-0.15, 0.15) if rng.random() < 0.3 else 0)

    img = stamp_effects(rng, img)
    img = photometric(rng, img)
    prompt = click_prompt(rng, label) if rng.random() < p_click else mask_prompt(rng, label)
    return {"image": img, "prompt": prompt.astype(np.float32), "mask": label,
            "area": int(label.sum() * (win / OUT) ** 2), "contrast": contrast_strength(look)}


# ---------------------------------------------------------------- benchmark clips

def camera_path(rng: np.random.Generator, n: int, lim: np.ndarray, max_speed: float) -> tuple[np.ndarray, np.ndarray]:
    pos, v = np.zeros((n, 2)), np.zeros(2)
    for t in range(1, n):
        v = 0.9 * v + rng.normal(0, 0.15 * max_speed, 2) - 0.002 * pos[t - 1]
        sp = np.linalg.norm(v)
        if sp > max_speed:
            v *= max_speed / sp
        pos[t] = np.clip(pos[t - 1] + v, -lim, lim)
    rot = gaussian_filter1d(np.cumsum(rng.normal(0, 1, n)), 10, mode="nearest")
    rot = (rot - rot[0]) * rng.uniform(0, 4) / max(np.abs(rot - rot[0]).max(), 1e-9)
    return pos, rot


def scale_look(look: FlakeLook, k: float) -> FlakeLook:
    return FlakeLook(1 + (look.ratio - 1) * k, 1 + (look.terrace_ratio - 1) * k, look.optics, look.stack)


def make_clip(out: Path, world: np.ndarray, seed: int, extent: float, faint: bool,
              size: tuple[int, int] = (1536, 1024), n_frames: int = 120, fps: float = 30.0,
              strength: float | None = None) -> dict:
    """Moving-camera clip over a real background frame with one target flake.

    `world` is a full real frame; the camera window (`size`) pans over it at
    1:1 scale, so clip pixels are native pixels."""
    from ..eval.synthetic import VideoSink, interior_point, motion_kernel

    rng = np.random.default_rng(seed)
    out = Path(out)
    (out / "gt_masks").mkdir(parents=True, exist_ok=True)
    cw, ch = size
    Hw, Ww = world.shape[:2]
    lim = np.array([(Ww - cw) / 2 - 20, (Hw - ch) / 2 - 20]).clip(0)
    pos, rot = camera_path(rng, n_frames, lim, max_speed=rng.uniform(1.5, 8.0))
    contact = int(rng.integers(n_frames // 3, 2 * n_frames // 3))
    stack = optics.Stack(oxide_nm=float(rng.choice([90.0, 285.0])), above="air")
    look0 = random_look(rng, faint=faint, stack=stack)
    look1 = look_after_contact(look0, str(rng.choice(["PDMS", "PC"])))
    if strength is not None:
        # Pin the target's peak channel contrast (e.g. 2% for the faint set);
        # the contact change keeps its physical direction, scaled alike.
        k = strength / max(contrast_strength(look0), 1e-4)
        look0, look1 = scale_look(look0, k), scale_look(look1, k)
    psf = rng.uniform(0.6, 2.5)

    # Flakes live in world coords as supersampled masks around their centres.
    ss = 8 if extent < 24 else 4 if extent < 120 else 2
    wc = quiet_point(rng, world.astype(np.float32), extent, np.array([Ww / 2, Hw / 2]),
                     0.15 * np.array([cw, ch]), quantile=0.2)
    flakes = []  # (mask_ss, terr_ss, centre_world, look_before, look_after, is_target)
    m, t = crystal_mask(rng, extent, ss)
    # Benchmark targets are uniform single-thickness flakes (no terrace, weak
    # shading): the classical tracker's own assumption, so it is not handicapped
    # by a definition of "one flake" that it was never designed for.
    t = np.zeros_like(t)
    flakes.append((m, t, wc, look0, look1, True))
    for _ in range(rng.integers(2, 5)):
        d_ext = extent * rng.uniform(0.4, 1.6)
        dm, dt = crystal_mask(rng, d_ext, ss)
        ang = rng.uniform(0, 2 * np.pi)
        dist = (extent + d_ext) / 2 * rng.uniform(1.1, 3.0)
        dl0 = random_look(rng, faint=faint, stack=stack) if rng.random() < 0.6 else look0
        if strength is not None:
            dl0 = scale_look(dl0, strength * rng.uniform(0.6, 1.6) / max(contrast_strength(dl0), 1e-4))
        flakes.append((dm, dt, wc + dist * np.array([np.cos(ang), np.sin(ang)]), dl0,
                       look_after_contact(dl0, look1.stack.above), False))
    drift = rng.uniform(2, 8) * np.array([np.cos(a := rng.uniform(0, 6.3)), np.sin(a)])
    vig_gain = rng.uniform(0.92, 1.08)
    rows, init_xy, prev_m = [], None, None
    with VideoSink(out / "video.mp4", cw, ch, fps) as sink:
        for f in range(n_frames):
            a = np.deg2rad(rot[f])
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            cam = np.array([Ww / 2, Hw / 2]) + pos[f]
            M = np.hstack([R, (np.array([cw / 2, ch / 2]) - R @ cam)[:, None]])  # world -> frame
            img = cv2.warpAffine(world, M, (cw, ch), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT).astype(np.float32)
            w_contact = float(np.clip((f - contact) / 6, 0, 1))
            gt = np.zeros((ch, cw), np.uint8)
            target_cov = None
            for i, (fm, ft, centre, l0, l1, is_t) in enumerate(flakes):
                c_world = centre + (drift * w_contact if is_t else 0)
                # supersampled flake -> frame: scale by ss, rotate with camera.
                # Mask pixel m (at supersample ss) sits at world centre + (m - mc)/ss,
                # i.e. at frame point fc + R (m - mc)/ss. In a box with corner
                # (bx0, by0), also at ss: u = R m + ((fc - corner) ss - R mc).
                hs, ws = fm.shape
                mc = np.array([ws / 2, hs / 2])
                fc = M[:, :2] @ c_world + M[:, 2]
                half = int(max(hs, ws) / ss * 0.75) + 4
                bx0, by0 = int(fc[0]) - half, int(fc[1]) - half
                big = (2 * half) * ss
                A = np.hstack([R, ((fc - [bx0, by0]) * ss - R @ mc)[:, None]])
                cov_m = cv2.warpAffine(fm.astype(np.uint8) * 255, A, (big, big), flags=cv2.INTER_NEAREST) > 127
                cov_t = cv2.warpAffine(ft.astype(np.uint8) * 255, A, (big, big), flags=cv2.INTER_NEAREST) > 127
                cov, terr = coverage(cov_m, ss), coverage(cov_t, ss)
                look = l0 if w_contact == 0 else FlakeLook(
                    l0.ratio + (l1.ratio - l0.ratio) * w_contact,
                    l0.terrace_ratio + (l1.terrace_ratio - l0.terrace_ratio) * w_contact, l0.optics, l1.stack)
                if not is_t:
                    paste(img, cov, terr, look, bx0, by0, psf, shading=0.05)
                else:
                    target_cov = (cov, terr, look, bx0, by0)
            cov, terr, look, bx0, by0 = target_cov
            paste(img, cov, terr, look, bx0, by0, psf, shading=0.05)
            ys, xs = max(0, by0), max(0, bx0)
            ye, xe = min(ch, by0 + cov.shape[0]), min(cw, bx0 + cov.shape[1])
            if ye > ys and xe > xs:
                gt[ys:ye, xs:xe] = (cov[ys - by0:ye - by0, xs - bx0:xe - bx0] >= 0.5) * 255
            if prev_m is not None:
                d = (M @ [cw / 2, ch / 2, 1]) - (prev_m @ [cw / 2, ch / 2, 1])
                if np.linalg.norm(d) > 1.5:
                    img = cv2.filter2D(img, -1, motion_kernel(d, np.linalg.norm(d) * 0.6),
                                       borderType=cv2.BORDER_REFLECT)
            prev_m = M
            img = img * (1 + (vig_gain - 1) * np.sin(f / n_frames * np.pi)) \
                + rng.normal(0, 1.5, img.shape).astype(np.float32)
            sink.write(np.clip(img + 0.5, 0, 255).astype(np.uint8))
            cv2.imwrite(str(out / "gt_masks" / f"{f:06d}.png"), gt)
            ys_, xs_ = np.nonzero(gt)
            rows.append({"frame": f, "area_px": int(xs_.size)})
            if f == 0:
                init_xy = interior_point(gt > 0)
    areas = [r["area_px"] for r in rows if r["area_px"]]
    meta = {"seed": seed, "n_frames": n_frames, "contact_frame": contact, "fps": fps, "size": [cw, ch],
            "extent_px": round(extent, 1), "faint_requested": faint,
            "area_px_median": int(np.median(areas)) if areas else 0,
            "contrast_before": np.round(look0.ratio - 1, 4).tolist(),
            "contrast_after": np.round(look1.ratio - 1, 4).tolist(),
            "contrast_strength": round(contrast_strength(look0), 4),
            "optics": look0.optics, "oxide_nm": stack.oxide_nm, "after_medium": look1.stack.above,
            "psf_sigma": round(psf, 2), "init": {"x": init_xy[0], "y": init_xy[1]}}
    json.dump(meta, open(out / "meta.json", "w"), indent=2)
    json.dump({"x": init_xy[0], "y": init_xy[1], "frame": 0}, open(out / "init.json", "w"))
    return meta
