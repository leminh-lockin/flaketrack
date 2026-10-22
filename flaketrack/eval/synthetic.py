"""Synthetic microscope clip with exact ground truth for the target flake.

The scene lives in a "world" (sample) frame larger than the camera view. Each
video frame applies a camera pose (stage translation + rotation) to the world:
the substrate texture is resampled with warpAffine, while flakes are kept as
polygons and transformed analytically, so the GT mask comes from the true
geometry rather than from a resampled raster.

Flakes are rendered as a multiplicative contrast on the substrate (thin films
change reflectance relative to what is underneath), so they inherit the
vignetting, residue blotches and brightness drift exactly like real flakes.

Usage:
    python -m flaketrack.eval.synthetic --out runs/synth [--seed 0] [--frames 300]
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

# Supersampling factor for polygon coverage; GT = coverage >= 0.5, so the
# anti-aliased image edge and the GT boundary agree by construction.
SUPERSAMPLE = 4


@dataclass
class SynthParams:
    width: int = 640
    height: int = 480
    fps: float = 30.0
    n_frames: int = 300
    contact_frame: int = 180
    substrate_bgr: tuple[float, float, float] = (150.0, 120.0, 170.0)
    noise_sigma: float = 3.0            # per-pixel Gaussian noise, 0-255 units
    vignette_strength: float = 0.25     # relative darkening at the corners
    blotch_count: int = 40              # tape-residue blobs in the world
    brightness_drift: float = 0.08      # max |gain - 1| over the clip
    max_speed: float = 3.0              # px/frame stage translation cap
    max_rotation_deg: float = 10.0
    max_offset: tuple[float, float] = (150.0, 100.0)  # keeps target in view
    blur_speed: float = 1.5             # px/frame above which motion blur applies
    exposure_fraction: float = 0.7      # blur length = speed * this
    target_diameter: tuple[float, float] = (60.0, 90.0)
    target_contrast: tuple[float, float] = (0.04, 0.08)
    contact_contrast: tuple[float, float] = (0.06, 0.12)
    near_gap: tuple[float, float] = (8.0, 22.0)  # edge-to-edge px, near distractor
    contact_drift_px: tuple[float, float] = (6.0, 12.0)
    contact_rot_deg: float = 3.0
    world_size: tuple[int, int] = (1400, 1200)  # (w, h)


@dataclass
class Flake:
    verts: np.ndarray       # (n, 2) world coords, (x, y)
    contrast: np.ndarray    # (3,) relative BGR change: pixel = bg * (1 + c)


# ---------------------------------------------------------------- geometry

def random_polygon(rng: np.random.Generator, diameter: float, n_range=(6, 9)) -> np.ndarray:
    """Irregular, mostly convex polygon centred on the origin."""
    n = int(rng.integers(n_range[0], n_range[1] + 1))
    # Evenly spaced angles with jitter: avoids bunched vertices, which would
    # produce slivers and strong concavities that real flakes rarely have.
    angles = (np.arange(n) + rng.uniform(-0.3, 0.3, n)) * 2 * np.pi / n + rng.uniform(0, 2 * np.pi)
    radii = diameter / 2 * rng.uniform(0.8, 1.15, n)
    return np.stack([np.cos(angles) * radii, np.sin(angles) * radii], axis=1)


def _point_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distances from points p (m,2) to segments a->b (k,2); returns (m,k)."""
    ab = b - a
    ap = p[:, None, :] - a[None, :, :]
    t = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    closest = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(p[:, None, :] - closest, axis=-1)


def polygon_gap(p: np.ndarray, q: np.ndarray) -> float:
    """Edge-to-edge distance of two non-intersecting polygons (vertex-edge minimum)."""
    pe, qe = np.roll(p, -1, 0), np.roll(q, -1, 0)
    return float(min(_point_segment_dist(p, q, qe).min(), _point_segment_dist(q, p, pe).min()))


def place_at_gap(target: np.ndarray, shape: np.ndarray, direction: float, gap: float) -> np.ndarray:
    """Slide `shape` toward `target` along `direction` until the edge gap reaches `gap`."""
    u = np.array([np.cos(direction), np.sin(direction)])
    centre = target.mean(0)
    for d in np.arange(400.0, 0.0, -0.5):
        cand = shape + centre + d * u
        if polygon_gap(target, cand) <= gap:
            return cand
    raise RuntimeError("could not place distractor")


def rotate(pts: np.ndarray, deg: float, about: np.ndarray) -> np.ndarray:
    a = np.deg2rad(deg)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (pts - about) @ r.T + about


def apply_affine(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ m[:, :2].T + m[:, 2]


def coverage(verts: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, tuple[slice, slice]] | None:
    """Fractional pixel coverage of a polygon inside an image of `shape` (h, w).

    Returns (coverage ROI, (row slice, col slice)) or None if fully outside.
    Pixel i covers [i-0.5, i+0.5] (OpenCV centre convention).
    """
    h, w = shape
    x0, y0 = np.floor(verts.min(0)).astype(int) - 2
    x1, y1 = np.ceil(verts.max(0)).astype(int) + 3
    if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
        return None
    s = SUPERSAMPLE
    sup = np.zeros(((y1 - y0) * s, (x1 - x0) * s), np.uint8)
    # Frame coordinate x maps to supersampled centre coordinate (x - x0 + 0.5)*s - 0.5.
    sp = (verts - [x0, y0] + 0.5) * s - 0.5
    cv2.fillPoly(sup, [np.round(sp * 16).astype(np.int32)], 255, lineType=cv2.LINE_8, shift=4)
    cov = cv2.resize(sup, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    roi = cov[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    return roi, (slice(cy0, cy1), slice(cx0, cx1))


# ---------------------------------------------------------------- scene

def make_world_background(rng: np.random.Generator, p: SynthParams) -> np.ndarray:
    """Substrate colour x (smooth large-scale variation + residue blotches), float32 BGR."""
    ww, wh = p.world_size
    smooth = gaussian_filter(rng.normal(0, 1, (wh, ww)), 80)
    smooth *= 0.02 / max(np.abs(smooth).max(), 1e-9)
    gain = np.ones((wh, ww, 3), np.float32) * (1 + smooth[..., None])

    yy, xx = np.mgrid[0:wh, 0:ww].astype(np.float32)
    for _ in range(p.blotch_count):
        cx, cy = rng.uniform(0, ww), rng.uniform(0, wh)
        sx, sy = rng.uniform(10, 45, 2)
        theta = rng.uniform(0, np.pi)
        c, s = np.cos(theta), np.sin(theta)
        u = ((xx - cx) * c + (yy - cy) * s) / sx
        v = (-(xx - cx) * s + (yy - cy) * c) / sy
        # Residue is comparable in contrast to flakes but soft-edged and slightly
        # tinted, so a tracker that only looks at colour will be tempted by it.
        amp = rng.uniform(0.02, 0.06) * rng.choice([-1, 1]) * rng.uniform(0.7, 1.3, 3)
        gain *= (1 + np.exp(-0.5 * (u * u + v * v))[..., None] * amp).astype(np.float32)
    return gain * np.array(p.substrate_bgr, np.float32)


def make_flakes(rng: np.random.Generator, p: SynthParams) -> tuple[Flake, list[Flake], dict]:
    ww, wh = p.world_size
    centre = np.array([ww / 2, wh / 2])
    diameter = rng.uniform(*p.target_diameter)
    target_verts = random_polygon(rng, diameter) + centre
    m = rng.uniform(*p.target_contrast)
    # Mostly darker than substrate, per-channel variation gives a slight hue shift.
    target_c = -m * rng.uniform(0.75, 1.25, 3)
    target = Flake(target_verts, target_c)

    near_dir = rng.uniform(0, 2 * np.pi)
    near_gap = rng.uniform(*p.near_gap)
    near = place_at_gap(target_verts, random_polygon(rng, rng.uniform(45, 80)), near_dir, near_gap)

    for _ in range(100):
        far_dir = near_dir + np.pi + rng.uniform(-np.pi / 2, np.pi / 2)
        far_dist = rng.uniform(130, 190)
        far = random_polygon(rng, rng.uniform(50, 90)) + centre + far_dist * np.array([np.cos(far_dir), np.sin(far_dir)])
        if polygon_gap(far, near) > 30 and polygon_gap(far, target_verts) > 30:
            break
    distractors = [Flake(v, target_c * rng.uniform(0.85, 1.15, 3)) for v in (near, far)]
    info = {"target_diameter": diameter, "near_gap_px": polygon_gap(target_verts, near), "near_dir": near_dir}
    return target, distractors, info


def smooth_walk(rng: np.random.Generator, n: int, sigma: float) -> np.ndarray:
    x = gaussian_filter1d(np.cumsum(rng.normal(0, 1, n)), sigma, mode="nearest")
    return x - x[0]


def camera_path(rng: np.random.Generator, p: SynthParams) -> tuple[np.ndarray, np.ndarray]:
    """Stage offset (n,2) in world px and rotation (n,) in degrees."""
    n = p.n_frames
    pos = np.zeros((n, 2))
    v = np.zeros(2)
    lim = np.array(p.max_offset)
    for t in range(1, n):
        # Damped random acceleration -> smooth velocity; weak spring toward the
        # start keeps the target in view without hard stops most of the time.
        v = 0.9 * v + rng.normal(0, 0.45, 2) - 0.003 * pos[t - 1]
        speed = np.linalg.norm(v)
        if speed > p.max_speed:
            v *= p.max_speed / speed
        pos[t] = np.clip(pos[t - 1] + v, -lim, lim)
    rot = smooth_walk(rng, n, 15)
    rot *= rng.uniform(0.6, 1.0) * p.max_rotation_deg / max(np.abs(rot).max(), 1e-9)
    return pos, rot


def brightness_gain(rng: np.random.Generator, p: SynthParams) -> np.ndarray:
    d = gaussian_filter1d(rng.normal(0, 1, p.n_frames), p.n_frames / 8, mode="reflect")
    d -= d.mean()
    return 1 + d * p.brightness_drift / max(np.abs(d).max(), 1e-9)


def contact_motion(rng: np.random.Generator, p: SynthParams, near_dir: float) -> tuple[np.ndarray, np.ndarray]:
    """Target offset (n,2) and extra rotation (n,) relative to the substrate."""
    n = p.n_frames
    off, rot = np.zeros((n, 2)), np.zeros(n)
    k = n - p.contact_frame
    if k <= 0:
        return off, rot
    # Drift away from the near distractor so the flakes never overlap (GT would
    # become ambiguous); +/-45 deg keeps it from being trivially radial.
    ang = near_dir + np.pi + rng.uniform(-np.pi / 4, np.pi / 4)
    u = np.linspace(0, 1, k)
    ease = u * u * (3 - 2 * u)
    total = rng.uniform(*p.contact_drift_px)
    jitter = np.stack([gaussian_filter1d(rng.normal(0, 1, k), 4) for _ in range(2)], 1) * 0.8
    off[p.contact_frame:] = ease[:, None] * total * np.array([np.cos(ang), np.sin(ang)]) + jitter
    rot[p.contact_frame:] = ease * rng.uniform(-1, 1) * p.contact_rot_deg
    return off, rot


def camera_matrix(p: SynthParams, offset: np.ndarray, rot_deg: float) -> np.ndarray:
    """2x3 world->frame affine: rotate about the camera centre, then centre in frame."""
    cam = np.array(p.world_size, float) / 2 + offset
    a = np.deg2rad(rot_deg)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    b = np.array([p.width / 2, p.height / 2]) - r @ cam
    return np.hstack([r, b[:, None]])


def vignette(p: SynthParams, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:p.height, 0:p.width].astype(np.float32)
    cx = p.width / 2 + rng.uniform(-30, 30)
    cy = p.height / 2 + rng.uniform(-30, 30)
    r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / ((p.width / 2) ** 2 + (p.height / 2) ** 2)
    return (1 - p.vignette_strength * r2)[..., None].astype(np.float32)


def motion_kernel(d: np.ndarray, length: float) -> np.ndarray:
    size = int(np.ceil(length)) | 1
    size += 2
    k = np.zeros((size * 8, size * 8), np.uint8)  # draw at 8x for sub-pixel lengths
    c = np.array([size * 4, size * 4], float)
    u = d / np.linalg.norm(d) * length * 4
    cv2.line(k, tuple(np.round(c - u).astype(int)), tuple(np.round(c + u).astype(int)), 255, 8)
    k = cv2.resize(k, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    return k / k.sum()


# ---------------------------------------------------------------- output

class VideoSink:
    """H.264 via an ffmpeg pipe when available (faint contrast survives better
    than with OpenCV's mp4v), else OpenCV mp4v."""

    def __init__(self, path: Path, w: int, h: int, fps: float):
        self.proc = None
        self.writer = None
        if shutil.which("ffmpeg"):
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                   "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", str(path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def write(self, frame: np.ndarray) -> None:
        if self.proc:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.writer.write(frame)

    def __enter__(self) -> "VideoSink":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()

    def close(self) -> None:
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError("ffmpeg encoding failed")
        else:
            self.writer.release()

    def abort(self) -> None:
        """Stop without finishing the file (generation failed part-way)."""
        if self.proc:
            self.proc.kill()
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.writer.release()


def interior_point(mask: np.ndarray) -> tuple[int, int]:
    """Deepest point of the mask (max distance to the boundary), as (x, y)."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return int(x), int(y)


# ---------------------------------------------------------------- main

def generate(out: Path, seed: int = 0, n_frames: int = 300, params: SynthParams | None = None) -> dict:
    p = params or SynthParams()
    p.n_frames = n_frames
    if p.width % 2 or p.height % 2:
        # H.264 yuv420p needs even sizes. Padding the video instead would make
        # it a different size from gt_masks/ and silently skew evaluation.
        raise ValueError(f"width and height must be even, got {p.width}x{p.height}")
    rng = np.random.default_rng(seed)
    out = Path(out)
    (out / "gt_masks").mkdir(parents=True, exist_ok=True)

    world = make_world_background(rng, p)
    target, distractors, info = make_flakes(rng, p)
    cam_pos, cam_rot = camera_path(rng, p)
    gain = brightness_gain(rng, p)
    rel_off, rel_rot = contact_motion(rng, p, info["near_dir"])
    contact_c = rng.uniform(*p.contact_contrast) * rng.uniform(0.6, 1.4, 3)  # brighter, new hue
    vig = vignette(p, rng)
    target_centre = target.verts.mean(0)

    rows, speeds, blurred = [], [], 0
    init_xy = None
    prev_m = None
    with VideoSink(out / "video.mp4", p.width, p.height, p.fps) as sink:
        for t in range(p.n_frames):
            m = camera_matrix(p, cam_pos[t], cam_rot[t])
            bg = cv2.warpAffine(world, m, (p.width, p.height), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT)

            contacted = t >= p.contact_frame
            tv = rotate(target.verts, rel_rot[t], target_centre) + rel_off[t]
            flakes = [(tv, contact_c if contacted else target.contrast)]
            flakes += [(d.verts, d.contrast) for d in distractors]

            contrast = np.zeros((p.height, p.width, 3), np.float32)
            gt = np.zeros((p.height, p.width), np.uint8)
            for i, (verts, c) in enumerate(flakes):
                cov = coverage(apply_affine(m, verts), (p.height, p.width))
                if cov is None:
                    continue
                roi, sl = cov
                contrast[sl] += roi[..., None] * c.astype(np.float32)
                if i == 0:
                    gt[sl] = np.where(roi >= 0.5, 255, 0).astype(np.uint8)
            img = bg * (1 + contrast)

            # Image motion at the frame centre between consecutive frames.
            speed = 0.0
            if prev_m is not None:
                w = apply_affine(cv2.invertAffineTransform(m), np.array([[p.width / 2, p.height / 2]]))
                d = (apply_affine(m, w) - apply_affine(prev_m, w))[0]
                speed = float(np.linalg.norm(d))
                if speed > p.blur_speed:
                    img = cv2.filter2D(img, -1, motion_kernel(d, speed * p.exposure_fraction),
                                       borderType=cv2.BORDER_REFLECT)
                    blurred += 1
            speeds.append(speed)
            prev_m = m

            img = img * vig * gain[t] + rng.normal(0, p.noise_sigma, img.shape).astype(np.float32)
            frame = np.clip(img + 0.5, 0, 255).astype(np.uint8)
            sink.write(frame)

            cv2.imwrite(str(out / "gt_masks" / f"{t:06d}.png"), gt)
            ys, xs = np.nonzero(gt)
            area = int(xs.size)
            cx, cy = (float(xs.mean()), float(ys.mean())) if area else (float("nan"), float("nan"))
            rows.append([t, round(t / p.fps, 4), round(cx, 3), round(cy, 3), area, int(contacted)])
            if t == 0:
                init_xy = interior_point(gt > 0)

    with open(out / "gt.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_s", "cx", "cy", "area_px", "contact"])
        wr.writerows(rows)
    with open(out / "init.json", "w") as f:
        json.dump({"x": init_xy[0], "y": init_xy[1], "frame": 0}, f)

    speeds_a = np.array(speeds[1:]) if len(speeds) > 1 else np.zeros(1)
    summary = {
        "seed": seed,
        "n_frames": p.n_frames,
        "contact_frame": p.contact_frame,
        "target_diameter_px": round(info["target_diameter"], 1),
        "near_gap_px": round(info["near_gap_px"], 1),
        "target_contrast": np.round(target.contrast, 4).tolist(),
        "contact_contrast": np.round(contact_c, 4).tolist(),
        "distractor_contrast": [np.round(d.contrast, 4).tolist() for d in distractors],
        "speed_mean_px": round(float(speeds_a.mean()), 2),
        "speed_max_px": round(float(speeds_a.max()), 2),
        "blurred_frames": blurred,
        "rotation_range_deg": [round(float(cam_rot.min()), 2), round(float(cam_rot.max()), 2)],
        "gain_range": [round(float(gain.min()), 3), round(float(gain.max()), 3)],
        "contact_drift_px": round(float(np.linalg.norm(rel_off[-1])), 2),
        "init": {"x": init_xy[0], "y": init_xy[1]},
        "params": asdict(p),
    }
    with open(out / "meta.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=300)
    args = ap.parse_args(argv)
    summary = generate(args.out, args.seed, args.frames)
    summary.pop("params")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
