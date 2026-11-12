"""Main tracking loop: init on frame 0, per-frame update, confidence, outputs.

Per frame: motion.py predicts where the flake went (rigid warp), refine.py
re-fits the outline to the image, and the confidence (agreement between the
two, area stability, motion quality) decides via StatusMachine whether the
refined mask is accepted (OK), the prediction is kept (LOW), or the track is
reported LOST.
"""

from __future__ import annotations

import csv
import json
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import init_mask, masks, motion
from .init_mask import InitError
from .refine import Refiner, make_refiner
from .preprocess import axis_scales, contrast_image, contrast_to_u8, edge_image, processing_size, resize
from .video_io import (CsvWriter, MasksJsonlWriter, OverlayWriter, VideoFileWriter, VideoReader,
                       even_video_size)

Scales = tuple[float, float]  # (sx, sy): full-res -> processing


@dataclass
class InitSpec:
    """How the user selected the flake. Coordinates are full-res frame-0 pixels."""
    kind: str                                   # "point" | "box" | "file"
    point: tuple[float, float] | None = None
    box: tuple[float, float, float, float] | None = None
    path: str | None = None


def initial_mask(proc: np.ndarray, full_shape: tuple[int, int], sxy: Scales,
                 spec: InitSpec, cfg: dict) -> tuple[np.ndarray, dict]:
    sx, sy = sxy
    if spec.kind == "point":
        # Full-res pixel centre -> processing pixel centre.
        x, y = spec.point
        return init_mask.from_point(proc, ((x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5), cfg)
    if spec.kind == "box":
        x, y, w, h = spec.box
        return init_mask.from_box(proc, (x * sx, y * sy, w * sx, h * sy), cfg)
    if spec.kind == "file":
        return init_mask.from_file(spec.path, proc.shape[:2], full_shape)
    raise ValueError(f"unknown init kind {spec.kind}")


def _gray(proc: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY) if proc.ndim == 3 else proc


def shape_check(refined: np.ndarray, selection: np.ndarray, tol_px: int) -> tuple[float, float]:
    """(missing, outside): fraction of the selection's core the mask lacks,
    and fraction of the mask beyond the selection's tolerance band. The
    band absorbs a few px of registration error, which on a small flake
    would otherwise sink a plain IoU."""
    ref_a = masks.area(refined)
    core = masks.erode(selection, tol_px)
    if not core.any():
        core = selection
    missing = 1.0 - masks.area(core & refined) / masks.area(core)
    outside = masks.area(refined & ~masks.dilate(selection, tol_px)) / ref_a if ref_a else 1.0
    return missing, outside


class MotionTracker:
    """Predicts the mask in the next frame by rigid motion.

    The prediction is the base mask warped by the motion accumulated since
    the base was set. The base is replaced only by a mask that GrabCut
    actually fitted to the image and that was accepted: re-basing on a
    prediction would re-raster it every frame, and nearest-neighbour
    rounding then eats sub-pixel motion (0.4 px/frame never moves at all).
    """

    def __init__(self, proc0: np.ndarray, mask0: np.ndarray, cfg: dict):
        self.cfg = cfg
        self.base = mask0                       # trusted anchor mask
        self.acc = motion.IDENTITY.copy()       # base frame -> current
        self.mask0 = mask0                      # reference shape (see FlakeTracker: settled)
        # Selection frame -> current by substrate motion (None = unknown). Not
        # the flake's own ECC motion nor SceneMotion: under a stamp both lock
        # onto the moving fringes (260911161447: 90 px and 60 px of drift
        # over 13 s with every frame reported reliable, flakes static).
        self.substrate = motion.SubstrateAnchor(_gray(proc0), cfg)
        self.velocity = motion.IDENTITY.copy()  # last step, the constant-velocity guess
        self.mask = mask0                       # mask reported for the latest frame
        self.prev = proc0
        self.rotation_deg = 0.0                 # total since frame 0, for angle_deg
        self.coast_run = 0
        self.scene = motion.SceneMotion((proc0.shape[1], proc0.shape[0]), cfg)
        self.scene.reset(proc0)

    def predict(self, proc: np.ndarray) -> tuple[np.ndarray, motion.MotionResult, motion.SceneStep, str]:
        """(predicted mask, flake motion, scene motion, coast mode or "")."""
        sc = self.scene.update(proc)
        res = motion.estimate(self.prev, proc, self.mask, self.velocity, self.cfg, sc)
        coast = ""
        if res.reliable:
            step, self.coast_run = res.step, 0
        else:
            # Coast on how the substrate moved if we know it (this also carries
            # an off-image prediction along until the flake comes back into
            # view); otherwise on velocity, but only briefly.
            self.coast_run += 1
            if sc.reliable:
                step, coast = sc.step, "scene"
            elif self.coast_run <= self.cfg["motion"]["max_coast_frames"]:
                step, coast = self.velocity, "velocity"
            else:
                step, coast = motion.IDENTITY.copy(), "stopped"
        self.acc = motion.compose(step, self.acc)
        self.substrate.update(_gray(proc))
        self.velocity = step
        self.rotation_deg += motion.rotation_deg(step)
        self.prev = proc
        return motion.warp_mask(self.base, self.acc), res, sc, coast

    def reanchor(self, mask: np.ndarray, proc: np.ndarray) -> None:
        """Make `mask`, on this frame, the reference shape."""
        self.mask0 = mask
        self.substrate = motion.SubstrateAnchor(_gray(proc), self.cfg)

    def selection_now(self) -> np.ndarray | None:
        """The selected mask carried with the substrate to the current frame;
        None when the substrate motion is unknown."""
        m = self.substrate.current
        return None if m is None else motion.warp_mask(self.mask0, m)

    def commit(self, mask: np.ndarray, rebase: bool) -> None:
        """Record this frame's mask; `rebase` makes it the new trusted anchor."""
        self.mask = mask
        if rebase:
            self.base = mask
            self.acc = motion.IDENTITY.copy()


def motion_score(res: motion.MotionResult) -> float:
    if not res.reliable:
        return 0.0
    return float(np.clip(res.corr, 0.0, 1.0))  # ECC correlation, or phase response


def confidence(predicted: np.ndarray, refined: np.ndarray, refine_status: str, ref_area: float,
               res: motion.MotionResult | None, cfg: dict,
               selection: np.ndarray | None = None) -> tuple[float, dict]:
    """Product of three scores in [0, 1], each raised to its weight.

    A product, not an average (arithmetic or geometric): one bad score must
    be enough to fail. With a geometric mean, a refined mask that had shrunk
    to 36% of the reference area still scored 0.61 (recording1 frame 31) and
    was accepted as OK, which then corrupted the reference.

    A failed refinement returns the prediction itself; scoring its IoU with
    the prediction (1.0) would count the failure as agreement, so it scores 0.
    Intentional motion-only frames (refiner off / skipped) score 1.

    "anchor" compares the mask's area with the selection's (`selection`:
    the selected mask carried by substrate motion; None = unknown, not
    scored). Area, not position: a flake picked up by the stamp moves
    relative to the substrate but keeps its size, and must still be
    followed. The other scores only compare neighbouring frames,
    so a mask losing ~1% per frame passes every one of them: under a stamp,
    the contact front changes the flake's colour as it sweeps across, and
    GrabCut gave up the covered part frame by frame (260911161447: 3900 ->
    1060 px over 12 s, all OK at conf >0.9). A flake is rigid, so an area
    off by more than track.anchor_max_frac scores 0.
    """
    tc = cfg["track"]
    a = masks.area(refined)
    ratio = a / ref_area if ref_area > 0 else 0.0
    parts = {
        "iou": 0.0 if refine_status == "failed" else masks.iou(predicted, refined),
        "area": min(ratio, 1 / ratio) if ratio > 0 else 0.0,
        "motion": motion_score(res) if res is not None else 1.0,
        "anchor": 1.0,
    }
    if selection is not None and selection.any():
        r = a / masks.area(selection)
        parts["anchor"] = 1.0 if abs(r - 1.0) <= tc["anchor_max_frac"] else 0.0
    weights = {"iou": tc["w_iou"], "area": tc["w_area"], "motion": tc["w_motion"], "anchor": 1.0}
    return float(np.prod([parts[k] ** w for k, w in weights.items()])), parts


class StatusMachine:
    """OK / LOW / LOST from the per-frame confidence.

    OK: confidence >= ok_threshold; accept the refined mask, update the
        reference area.
    LOW: below threshold; keep the prediction, freeze the reference.
    LOST: entered on the (lost_after + 1)-th consecutive bad frame, i.e. after
        lost_after LOW frames. Prediction continues from the trusted anchor;
        nothing is accepted while LOST. recover_frames consecutive good
        frames (refinement agreeing with that prediction) return to OK, and
        only then is the refined mask accepted.
    """

    def __init__(self, cfg: dict):
        tc = cfg["track"]
        self.thr, self.lost_after, self.recover = tc["ok_threshold"], tc["lost_after"], tc["recover_frames"]
        self.lost = False
        self.low_run = 0
        self.good_run = 0

    def hold(self) -> tuple[str, bool]:
        """Motion is sound but the outline cannot be re-fitted (the flake's
        appearance changed, e.g. under the stamp): keep the rigid shape as
        LOW without counting towards LOST."""
        return ("LOST" if self.lost else "LOW"), False

    def step(self, conf: float) -> tuple[str, bool]:
        """Returns (status, accept refined mask and update reference)."""
        good = conf >= self.thr
        if not self.lost:
            if good:
                self.low_run = 0
                return "OK", True
            self.low_run += 1
            if self.low_run > self.lost_after:
                self.lost, self.good_run = True, 0
                return "LOST", False
            return "LOW", False
        if good:
            self.good_run += 1
            if self.good_run >= self.recover:
                self.lost, self.low_run = False, 0
                return "OK", True
            return "LOST", False
        self.good_run = 0
        return "LOST", False


@dataclass
class Step:
    """Everything one tracked frame produced."""
    mask: np.ndarray            # reported mask, processing scale
    status: str                 # OK / LOW / LOST
    confidence: float
    parts: dict
    refine_status: str          # init / refined / skipped / off / failed
    angle_deg: float            # initial orientation + accumulated rotation
    predicted: np.ndarray | None = None
    refined: np.ndarray | None = None
    prev_mask: np.ndarray | None = None
    motion: motion.MotionResult | None = None
    scene: motion.SceneStep | None = None
    coast: str = ""
    held: bool = False          # LOW because the rigid shape is being held (see FlakeTracker.step)


class FlakeTracker:
    """One flake, frame by frame: start(proc, mask) on the selection frame,
    then step(proc) on every following frame. Used by run() (files) and by
    the live window, so both track identically."""

    def __init__(self, cfg: dict, inv_scale: Scales, refiner: str | None = None):
        self.cfg = cfg
        self.inv = inv_scale
        self.refiner: Refiner = make_refiner(refiner or cfg["refine"]["method"], cfg)
        self.motion: MotionTracker | None = None

    def start(self, proc: np.ndarray, mask: np.ndarray, trusted: bool = False) -> Step:
        """trusted=True: `mask` is exact (drawn by hand), so it is the
        reference shape from this frame on instead of after settling."""
        self.motion = MotionTracker(proc, mask, self.cfg)
        self.refiner.init(proc, mask)
        self.states = StatusMachine(self.cfg)
        self.ref_area = float(masks.area(mask))
        # The reference shape for the rigid-shape check is the outline after
        # it has settled, not the raw click: the click's flood fill can be
        # 15% off and the first refinements correct it (recording2 at
        # (1700, 900): 11128 -> ~9650 px within a few frames).
        self.frames, self.anchored = 0, trusted
        self.angle0 = masks.orientation_deg(mask, self.inv)
        return Step(mask, "OK", 1.0, {"iou": 1.0, "area": 1.0, "motion": 1.0, "anchor": 1.0}, "init", self.angle0)

    def step(self, proc: np.ndarray) -> Step:
        tc = self.cfg["track"]
        prev_mask = self.motion.mask
        predicted, res, sc, coast = self.motion.predict(proc)
        refined, rinfo = self.refiner.update(proc, predicted)
        rstat = rinfo["status"]
        selection = self.motion.selection_now() if self.anchored else None
        conf, parts = confidence(predicted, refined, rstat, self.ref_area, res, self.cfg, selection)
        # Hold the rigid shape when only the outline fit failed: the substrate
        # motion is known (the shape is carried by it) and what is still
        # visible of the flake lies inside the selection (part of it changed
        # colour, e.g. under the stamp). A flake that left (picked up) or a
        # fit that grabbed something else fails this: LOW -> LOST as before.
        holding = False
        if selection is not None and parts["anchor"] == 0.0 and rstat == "refined":
            missing, outside = shape_check(refined, selection, tc["anchor_tol_px"])
            holding = outside <= tc["hold_max_outside"] and missing <= tc["hold_max_missing"]
        if holding:
            status, accept = self.states.hold()
            mask = selection
        else:
            status, accept = self.states.step(conf)
            mask = refined if accept else predicted
        # Only an image-fitted mask becomes the new anchor (see MotionTracker),
        # or, when holding, the selection itself: it is re-derived from the
        # untouched selection mask each frame, so it does not accumulate
        # raster drift, and it stops the flake's own ECC (which follows the
        # fringes here) from walking the next prediction away.
        self.motion.commit(mask, rebase=holding or (accept and rstat == "refined"))
        if accept:
            self.ref_area += tc["area_ema"] * (masks.area(mask) - self.ref_area)
        self.frames += 1
        if not self.anchored and self.frames >= tc["anchor_settle_frames"] and accept:
            self.motion.reanchor(mask, proc)
            self.anchored = True
        return Step(mask, status, conf, parts, rstat, self.angle0 + self.motion.rotation_deg,
                    predicted, refined, prev_mask, res, sc, coast, held=holding)


def frame_ranges(statuses: list[str], wanted: str) -> list[list[int]]:
    """Inclusive [start, end] frame ranges where status == wanted."""
    out: list[list[int]] = []
    for i, s in enumerate(statuses):
        if s != wanted:
            continue
        if out and out[-1][1] == i - 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def frame_row(index: int, fps: float, mask: np.ndarray, sxy: Scales, confidence: float, status: str,
              angle_deg: float | None = None) -> dict:
    """CSV row in full-res coordinates (mask is at processing scale).

    `angle_deg` overrides the moment-based orientation (the tracker passes
    the initial orientation plus accumulated rotation, which unlike the
    moment axis does not wrap at +/-90 or jump on near-round flakes).
    """
    row: dict[str, Any] = {"frame": index, "time_s": round(index / fps, 4),
                           "confidence": round(confidence, 3), "status": status}
    if status == "LOST" or not mask.any():
        return row
    ix, iy = 1.0 / sxy[0], 1.0 / sxy[1]
    cx, cy = masks.centroid(mask)
    bx, by, bw, bh = masks.bbox(mask)
    row.update({
        "cx": round((cx + 0.5) * ix - 0.5, 2),
        "cy": round((cy + 0.5) * iy - 0.5, 2),
        "area_px": round(masks.area(mask) * ix * iy, 1),
        "angle_deg": round(angle_deg if angle_deg is not None else masks.orientation_deg(mask, (ix, iy)), 2),
        "bbox_x": round(bx * ix), "bbox_y": round(by * iy),
        "bbox_w": round(bw * ix), "bbox_h": round(bh * iy),
    })
    return row


def write_debug(out: Path, proc: np.ndarray, mask: np.ndarray, info: dict, cfg: dict) -> None:
    d = out / "debug"
    d.mkdir(exist_ok=True)
    c = contrast_image(proc, cfg["contrast"]["blur_sigma"], cfg["contrast"]["downsample"])
    cv2.imwrite(str(d / "frame0_contrast_u8.png"), contrast_to_u8(c, cfg["contrast"]["levels_per_percent"]))
    e = edge_image(proc, cfg["edge"]["pre_blur_sigma"], cfg["edge"]["norm_percentile"])
    cv2.imwrite(str(d / "frame0_edges.png"), (e * 255).astype(np.uint8))
    ov = proc.copy()
    cv2.drawContours(ov, [np.asarray(p, np.int32) for p in masks.to_polygons(mask)], -1, (0, 255, 0), 1)
    cv2.imwrite(str(d / "frame0_init.png"), ov)
    cv2.imwrite(str(d / "frame0_init_mask.png"), masks.as_u8(mask))
    with open(d / "init_info.json", "w") as f:
        json.dump(info, f, indent=2)


class TrackDebug:
    """--debug outputs written during the loop.

    debug/motion.csv + motion.mp4: motion step per frame; previous mask blue,
        prediction green.
    debug/refine.mp4: prediction blue, refined green, final status.
    debug/confidence.csv + confidence.png: written by finish().
    """

    COLUMNS = ["frame", "dx", "dy", "dtheta_deg", "corr", "method", "reliable", "coast",
               "scene_dx", "scene_dy", "scene_resp", "refine", "note"]

    def __init__(self, d: Path, fps: float, proc_size: tuple[int, int]):
        d.mkdir(parents=True, exist_ok=True)
        self.d, self.fps = d, fps
        self.motion_video = VideoFileWriter(d / "motion.mp4", fps, proc_size)
        self.refine_video = VideoFileWriter(d / "refine.mp4", fps, proc_size)
        self.f = open(d / "motion.csv", "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(self.COLUMNS)

    def __enter__(self) -> "TrackDebug":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.f.close()
        self.motion_video.__exit__(exc_type, exc, tb)
        self.refine_video.__exit__(exc_type, exc, tb)

    @staticmethod
    def _draw(img, m, colour) -> None:
        cv2.drawContours(img, [np.asarray(p, np.int32) for p in masks.to_polygons(m)], -1, colour, 1)

    @staticmethod
    def _text(img, s) -> None:
        cv2.putText(img, s, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    def write(self, i: int, proc: np.ndarray, prev_mask: np.ndarray, predicted: np.ndarray,
              refined: np.ndarray, res: motion.MotionResult, sc: motion.SceneStep, coast: str,
              refine_status: str, conf: float, status: str) -> None:
        st = res.step
        self.w.writerow([i, round(st[0, 2], 3), round(st[1, 2], 3), round(motion.rotation_deg(st), 4),
                         round(res.corr, 4), res.method, int(res.reliable), coast,
                         round(sc.step[0, 2], 3), round(sc.step[1, 2], 3), round(sc.response, 3),
                         refine_status, res.note])
        img = proc.copy()
        self._draw(img, prev_mask, (255, 0, 0))
        self._draw(img, predicted, (0, 255, 0))
        if res.roi:
            x0, y0, x1, y1 = res.roi
            cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (200, 200, 200), 1)
        self._text(img, f"#{i} {res.method} {res.corr:.2f}" + ("" if res.reliable else " UNRELIABLE"))
        self.motion_video.write(self.motion_video.fit(img))

        img = proc.copy()
        self._draw(img, predicted, (255, 0, 0))
        self._draw(img, refined, (0, 255, 0))
        self._text(img, f"#{i} {status} conf {conf:.2f}")
        self.refine_video.write(self.refine_video.fit(img))

    def finish(self, records: list[dict], ok_threshold: float) -> None:
        cols = ["frame", "status", "confidence", "c_iou", "c_area", "c_motion", "refine", "area_px", "ref_area_px"]
        with open(self.d / "confidence.csv", "w", newline="") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(records)
        plot_confidence(records, ok_threshold, self.d / "confidence.png", self.fps)


STATUS_PLOT_COLOURS = {"OK": "#2e8b3a", "LOW": "#d9a400", "LOST": "#c4362b"}


def plot_confidence(records: list[dict], ok_threshold: float, path: Path, fps: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fr = np.array([r["frame"] for r in records])
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 3, 1]})
    ax = axes[0]
    ax.plot(fr, [r["confidence"] for r in records], color="#1f5fbf", lw=1.4, label="confidence")
    for k, c in (("c_iou", "#7a7a7a"), ("c_area", "#b0b0b0"), ("c_motion", "#d0d0d0")):
        ax.plot(fr, [r[k] for r in records], color=c, lw=0.8, label=k[2:])
    ax.axhline(ok_threshold, color="#333333", lw=0.8, ls="--", label="OK threshold")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("score", fontsize=9)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="lower left")
    ax = axes[1]
    ax.plot(fr, [r["area_px"] or np.nan for r in records], color="#1f5fbf", lw=1.2, label="mask area")
    ax.plot(fr, [r["ref_area_px"] for r in records], color="#777777", lw=1.0, ls="--", label="reference (EMA)")
    ax.set_ylabel("area (full-res px)", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax = axes[2]
    for r in records:
        ax.axvspan(r["frame"] - 0.5, r["frame"] + 0.5, color=STATUS_PLOT_COLOURS[r["status"]], lw=0)
    ax.set_yticks([])
    ax.set_ylabel("status", fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in STATUS_PLOT_COLOURS.values()]
    ax.legend(handles, STATUS_PLOT_COLOURS.keys(), frameon=False, fontsize=8, ncol=3,
              loc="upper left", bbox_to_anchor=(0, -0.6))
    axes[2].set_xlabel("frame", fontsize=9)
    for a in axes:
        a.grid(True, color="#e6e6e6", lw=0.6)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.tick_params(labelsize=8)
    fig.suptitle("Tracking confidence, area and status", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(video: str | Path, out_dir: str | Path, spec: InitSpec, cfg: dict,
        debug: bool = False, max_frames: int | None = None, refiner: str | None = None) -> dict:
    t_start = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    oc, tc = cfg["output"], cfg["track"]

    probe = VideoReader(video)
    full_size = (probe.width, probe.height)
    proc_size = processing_size(probe.width, probe.height, cfg["process"]["max_side"])
    video_size = even_video_size(probe.width, probe.height, oc["video_max_side"])
    # Both downscales of each frame run in the decode thread (see VideoReader).
    reader = VideoReader(video, tc["prefetch_frames"],
                         derive=lambda f: (resize(f, proc_size), resize(f, video_size)))
    sxy = axis_scales(full_size, proc_size)
    inv = (1.0 / sxy[0], 1.0 / sxy[1])
    full_px_per_proc_px = inv[0] * inv[1]
    ft = FlakeTracker(cfg, inv, refiner)

    counts = {"OK": 0, "LOW": 0, "LOST": 0}
    methods = {"ecc": 0, "phase": 0, "none": 0}
    refine_counts = {"refined": 0, "skipped": 0, "off": 0, "failed": 0}
    coasts = {"scene": 0, "velocity": 0, "stopped": 0}
    unreliable = 0
    records: list[dict] = []
    info: dict = {}
    n = 0
    t_init = 0.0
    # ExitStack: whatever was opened gets closed, in reverse order, even if a
    # later constructor or a close() raises. The overlay writer goes first so
    # its (slow) transcode runs last.
    with ExitStack() as stack:
        writer = stack.enter_context(OverlayWriter(out / oc["video_name"], reader.fps, full_size, cfg))
        csv_w = stack.enter_context(CsvWriter(out / oc["csv_name"]))
        jsonl_w = stack.enter_context(MasksJsonlWriter(out / oc["masks_name"], oc["polygon_decimals"]))
        dbg = stack.enter_context(TrackDebug(out / "debug", reader.fps, proc_size)) if debug else None
        for i, (proc, small) in reader:
            if max_frames is not None and i >= max_frames:
                break
            if ft.motion is None:
                t0 = time.perf_counter()
                mask, info = initial_mask(proc, (reader.height, reader.width), sxy, spec, cfg)
                t_init = time.perf_counter() - t0
                if debug:
                    write_debug(out, proc, mask, info, cfg)
                if not mask.any():
                    raise InitError(info.get("failure", "empty initial mask"))
                st = ft.start(proc, mask)
            else:
                st = ft.step(proc)
                methods[st.motion.method] += 1
                refine_counts[st.refine_status] += 1
                unreliable += not st.motion.reliable
                if st.coast:
                    coasts[st.coast] += 1
                if dbg:
                    dbg.write(i, proc, st.prev_mask, st.predicted, st.refined, st.motion, st.scene, st.coast,
                              st.refine_status, st.confidence, st.status)
            mask, status, conf, parts, rstat = st.mask, st.status, st.confidence, st.parts, st.refine_status
            counts[status] += 1
            records.append({"frame": i, "status": status, "confidence": round(conf, 4),
                            "c_iou": round(parts["iou"], 4), "c_area": round(parts["area"], 4),
                            "c_motion": round(parts["motion"], 4), "refine": rstat,
                            "area_px": round(masks.area(mask) * full_px_per_proc_px, 1),
                            "ref_area_px": round(ft.ref_area * full_px_per_proc_px, 1)})
            # LOST frames carry no outline anywhere: not in the video, not in masks.jsonl.
            polys = [] if status == "LOST" else masks.to_polygons(mask, inv)
            writer.write(small, polys, status, i)
            csv_w.write(frame_row(i, reader.fps, mask, sxy, conf, status, st.angle_deg))
            jsonl_w.write(i, status, polys)
            n += 1
        t_loop_end = time.perf_counter()
        if dbg and records:
            dbg.finish(records, tc["ok_threshold"])
    t_end = time.perf_counter()

    statuses = [r["status"] for r in records]
    summary = {
        "video": str(video),
        "frames": n,
        "fps": round(n / (t_end - t_start), 2),                 # end to end, incl. transcode
        "fps_loop": round(n / (t_loop_end - t_start), 2),       # excl. finalising (transcode, debug)
        "seconds_total": round(t_end - t_start, 2),
        "seconds_init": round(t_init, 3),
        # Finalising = closing outputs: overlay transcode, debug plot/videos.
        "seconds_finalize": round(t_end - t_loop_end, 2),
        "refiner": ft.refiner.name,
        "counts": counts,
        "low_ranges": frame_ranges(statuses, "LOW"),
        "lost_ranges": frame_ranges(statuses, "LOST"),
        "motion_methods": methods,          # per frame after frame 0
        "motion_unreliable": unreliable,
        "coasted": coasts,                  # frames moved without a reliable flake step
        "refine_status": refine_counts,
        "size": list(full_size),
        "processing_size": list(proc_size),
        "processing_scale_xy": [round(sxy[0], 6), round(sxy[1], 6)],
        "video_size": list(writer.size),
        "video_fps": reader.fps,
        "encoder": writer.encoder,
        "init": {"spec": spec.__dict__, **info},
        "outputs": {k: str(out / oc[k + "_name"]) for k in ("video", "csv", "masks")},
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"{n} frames in {summary['seconds_total']} s -> {summary['fps']} fps end to end "
          f"({summary['fps_loop']} fps before finalising). OK {counts['OK']} LOW {counts['LOW']} "
          f"LOST {counts['LOST']}. Output: {out}")
    return summary
