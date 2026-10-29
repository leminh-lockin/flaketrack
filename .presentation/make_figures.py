"""Make the presentation figures from runs/presentation/ (no tracker code changed).

    PYTHONPATH=. python presentation/make_figures.py

Every outline is read from the run's masks.jsonl, except debug_overlay.png and
failure.png, which need the per-frame prediction: those replay FlakeTracker
(the same code the CLI runs) up to the chosen frame and check that the replay
reproduces the run's confidence for that frame.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from flaketrack import masks
from flaketrack.config import load_config
from flaketrack.preprocess import axis_scales, processing_size, resize
from flaketrack.track import FlakeTracker, InitSpec, initial_mask
from flaketrack.video_io import VideoReader

RUNS = Path("runs/presentation")
OUT = Path("presentation")
GREEN, BLUE, RED, MAGENTA, WHITE, BLACK = (0, 255, 0), (255, 128, 0), (0, 0, 255), (255, 0, 255), (255, 255, 255), (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def frame_at(video: str, i: int) -> np.ndarray:
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, f = cap.read()
    cap.release()
    assert ok, (video, i)
    return f


def jsonl(run: Path) -> list[dict]:
    return [json.loads(l) for l in (run / "masks.jsonl").read_text().splitlines()]


def rows(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path)))


def draw_polys(img, polys, colour, thick, scale=1.0, offset=(0, 0)):
    for p in polys:
        pts = (np.asarray(p, np.float64) - offset + 0.5) * scale - 0.5
        cv2.polylines(img, [np.round(pts).astype(np.int32)], True, colour, thick, cv2.LINE_AA)


def label(img, text, org, scale=1.2, colour=WHITE, thick=2):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 6, y - th - 8), (x + tw + 6, y + base + 4), BLACK, -1)
    cv2.putText(img, text, (x, y), FONT, scale, colour, thick, cv2.LINE_AA)


def header(width, lines, scale=1.3, line_h=48):
    h = 20 + line_h * len(lines)
    img = np.full((h, width, 3), 30, np.uint8)
    for k, (t, c) in enumerate(lines):
        cv2.putText(img, t, (16, 12 + line_h * (k + 1) - 12), FONT, scale, c, 2, cv2.LINE_AA)
    return img


def mask_polys(mask, inv):
    return masks.to_polygons(mask, inv)


def replay(video: str, point, stop: int):
    """Run FlakeTracker exactly as track.run() does, up to frame `stop`."""
    cfg = load_config(None)
    probe = VideoReader(video)
    full = (probe.width, probe.height)
    proc_size = processing_size(*full, cfg["process"]["max_side"])
    sxy = axis_scales(full, proc_size)
    inv = (1 / sxy[0], 1 / sxy[1])
    ft = FlakeTracker(cfg, inv)
    for i, proc in VideoReader(video, 4, derive=lambda f: resize(f, proc_size)):
        if i == 0:
            mask, _ = initial_mask(proc, (probe.height, probe.width), sxy, InitSpec("point", point), cfg)
            st = ft.start(proc, mask)
        else:
            st = ft.step(proc)
        if i == stop:
            return st, inv


def crop_zoom(img, cx, cy, half, k):
    h, w = img.shape[:2]
    x0, y0 = int(max(0, min(w - 2 * half, cx - half))), int(max(0, min(h - 2 * half, cy - half)))
    c = img[y0:y0 + 2 * half, x0:x0 + 2 * half]
    return cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST), (x0, y0)


# ------------------------------------------------------------------ figures

def frame0_selection():
    run, video, click = RUNS / "recording2", "data/raw/recording2.avi", (1320, 720)
    img = frame_at(video, 0)
    rec = jsonl(run)[0]
    draw_polys(img, rec["polygons"], GREEN, 4)
    x, y = click
    cv2.drawMarker(img, (x, y), RED, cv2.MARKER_CROSS, 40, 3, cv2.LINE_AA)
    area = rows(run / "track.csv")[0]["area_px"]
    label(img, f"recording2, frame 0: click ({x}, {y}) -> selected flake, {area} px", (20, 50))
    cv2.imwrite(str(OUT / "frame0_selection.png"), img)


def tracking_good():
    run, video = RUNS / "recording2", "data/raw/recording2.avi"
    recs, csvr = jsonl(run), rows(run / "track.csv")
    x0, y0, w, h = 700, 450, 1200, 900   # same full-res window in all three panels
    panels = []
    for i in (0, 120, 210):
        img = frame_at(video, i)[y0:y0 + h, x0:x0 + w].copy()
        draw_polys(img, recs[i]["polygons"], GREEN, 3, offset=(x0, y0))
        r = csvr[i]
        label(img, f"frame {i}  t={float(r['time_s']):.1f} s  {r['status']}  conf {float(r['confidence']):.2f}",
              (16, 46), 1.0)
        label(img, f"centroid ({float(r['cx']):.0f}, {float(r['cy']):.0f})", (16, 92), 1.0)
        panels.append(img)
    gap = np.full((h, 12, 3), 30, np.uint8)
    body = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
    top = header(body.shape[1], [("recording2: the stage moves, the outline follows the flake "
                                  f"(same {w}x{h} px window of the full-res frame, x {x0}-{x0 + w}, y {y0}-{y0 + h})",
                                  WHITE)])
    cv2.imwrite(str(OUT / "tracking_good.png"), np.vstack([top, body]))


def debug_overlay(frame=173):
    run, video, point = RUNS / "recording2_debug", "data/raw/recording2.avi", (1320, 720)
    st, inv = replay(video, point, frame)
    logged = rows(run / "debug" / "confidence.csv")[frame]
    assert abs(st.confidence - float(logged["confidence"])) < 0.01, (st.confidence, logged)
    img = frame_at(video, frame)
    cx, cy = (float(v) for v in (rows(run / "track.csv")[frame]["cx"], rows(run / "track.csv")[frame]["cy"]))
    k, half = 4, 110
    zoom, off = crop_zoom(img, cx, cy, half, k)
    draw_polys(zoom, mask_polys(st.predicted, inv), BLUE, 2, k, off)
    draw_polys(zoom, mask_polys(st.refined, inv), GREEN, 2, k, off)
    p = {k_: float(logged["c_" + k_]) for k_ in ("iou", "area", "motion")}
    conf = float(logged["confidence"])
    top = header(zoom.shape[1], [
        (f"recording2 frame {frame}, {st.status}: debug ({k}x zoom)", WHITE),
        ("blue = predicted (motion only)", BLUE), ("green = refined (GrabCut)", GREEN),
        (f"IoU {p['iou']:.3f} x area {p['area']:.3f} x motion {p['motion']:.3f} = conf {conf:.3f}", WHITE),
    ], scale=1.1, line_h=44)
    cv2.imwrite(str(OUT / "debug_overlay.png"), np.vstack([top, zoom]))
    return {"frame": frame, "logged_conf": logged["confidence"], "replay_conf": round(st.confidence, 4)}


def failure(frame=268):
    run, video, point = RUNS / "recording2_edge_debug", "data/raw/recording2.avi", (2660, 740)
    st, inv = replay(video, point, frame)
    logged = rows(run / "debug" / "confidence.csv")[frame]
    # GrabCut is slightly random, so the replay can differ from the run in the
    # third decimal; captions quote the run's own log, not the replay.
    assert abs(st.confidence - float(logged["confidence"])) < 0.01, (st.confidence, logged)
    assert st.status == "LOST" and logged["status"] == "LOST"
    img = frame_at(video, frame)
    pred, ref = mask_polys(st.predicted, inv), mask_polys(st.refined, inv)
    m = masks.centroid(st.refined)
    cx, cy = (m[0] + 0.5) * inv[0] - 0.5, (m[1] + 0.5) * inv[1] - 0.5
    k, half = 4, 110
    zoom, off = crop_zoom(img, cx, cy, half, k)
    draw_polys(zoom, pred, BLUE, 2, k, off)
    draw_polys(zoom, ref, GREEN, 2, k, off)
    # Full frame: what the user sees (LOST, no outline) plus where the flake is.
    full = img.copy()
    cv2.rectangle(full, (off[0], off[1]), (off[0] + 2 * half, off[1] + 2 * half), WHITE, 3)
    label(full, f"frame {frame}: LOST (no outline in the output)", (20, 60), 1.6, RED, 3)
    zoom = cv2.copyMakeBorder(zoom, 0, full.shape[0] - zoom.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    body = np.hstack([full, np.full((full.shape[0], 12, 3), 30, np.uint8), zoom])
    p = {k_: float(logged["c_" + k_]) for k_ in ("iou", "area", "motion")}
    top = header(body.shape[1], [
        ("Failure, recording2, flake clicked at (2660, 740) on the right edge. "
         "It leaves the field of view at frames 45-58, comes back, but stays LOST to the end (frames 67-477).", WHITE),
        ("Cause: while it slid out, the half-visible flake was still scored OK (frames 45-51, area falling) and became the anchor. "
         "Back in view, the prediction (blue) is that half shape;", WHITE),
        (f"the refined outline (green) fits the whole flake, IoU {p['iou']:.2f} x area {p['area']:.2f} x motion "
         f"{p['motion']:.2f} = conf {float(logged['confidence']):.3f} < 0.6, so it never gets 3 good frames to recover. "
         "(right: 4x zoom)", WHITE),
    ], scale=1.2, line_h=46)
    cv2.imwrite(str(OUT / "failure.png"), np.vstack([top, body]))
    return {"frame": frame, "logged_conf": logged["confidence"], "replay_conf": round(st.confidence, 4)}


def synthetic(frame=269):
    run = RUNS / "synthetic"
    img = frame_at("runs/synth/video.mp4", frame)
    gt = cv2.imread(f"runs/synth/gt_masks/{frame:06d}.png", cv2.IMREAD_GRAYSCALE) > 0
    pred = masks.from_polygons(jsonl(run)[frame]["polygons"], gt.shape)
    iou = masks.iou(gt, pred)
    cx, cy = masks.centroid(gt)
    k, half = 6, 60
    zoom, off = crop_zoom(img, cx, cy, half, k)
    draw_polys(zoom, masks.to_polygons(gt), MAGENTA, 2, k, off)
    draw_polys(zoom, jsonl(run)[frame]["polygons"], GREEN, 2, k, off)
    full = img.copy()
    draw_polys(full, masks.to_polygons(gt), MAGENTA, 1)
    draw_polys(full, jsonl(run)[frame]["polygons"], GREEN, 1)
    full = cv2.copyMakeBorder(full, 0, zoom.shape[0] - full.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    body = np.hstack([full, np.full((zoom.shape[0], 12, 3), 30, np.uint8), zoom])
    top = header(body.shape[1], [
        (f"synthetic frame {frame} (after the colour change at 180), worst frame of 300: IoU {iou:.3f}", WHITE),
        ("magenta = ground truth", MAGENTA), ("green = tracker output (masks.jsonl)", GREEN),
        (f"left: full 640x480 frame; right: {k}x zoom, nearest neighbour", WHITE),
    ], scale=0.9, line_h=38)
    cv2.imwrite(str(OUT / "synthetic.png"), np.vstack([top, body]))
    return {"frame": frame, "iou": round(iou, 4)}


def confidence_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = RUNS / "recording2_debug"
    r = rows(run / "debug" / "confidence.csv")
    fps = json.load(open(run / "summary.json"))["video_fps"]
    t = np.array([int(x["frame"]) for x in r]) / fps
    conf = np.array([float(x["confidence"]) for x in r])
    area = np.array([float(x["area_px"]) for x in r])
    ref = np.array([float(x["ref_area_px"]) for x in r])
    ink, muted, series = "#222222", "#6b6b6b", "#2a6fdb"
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, dpi=200)
    a1.plot(t, conf, color=series, lw=1.6)
    a1.axhline(0.6, color=muted, lw=1, ls="--")
    a1.text(t[-1], 0.61, "OK threshold 0.6", color=muted, ha="right", va="bottom", fontsize=10)
    a1.set_ylim(0, 1.02)
    a1.set_ylabel("confidence", color=ink)
    a1.set_title(f"recording2, flake at (1320, 720): confidence (min {conf[1:].min():.3f}), all {len(r)} frames OK",
                 loc="left", fontsize=12, color=ink)
    a2.plot(t, area, color=series, lw=1.6)
    a2.plot(t, ref, color=muted, lw=1.2, ls="--")
    a2.text(t[-1], ref[-1] - 250, "dashed: reference area (moving average)", color=muted, ha="right", va="top", fontsize=10)
    a2.set_ylim(0, area.max() * 1.15)
    a2.set_ylabel("outline area (full-res px)", color=ink)
    a2.set_xlabel("time (s)", color=ink)
    a2.set_title(f"area: {area.min():.0f}-{area.max():.0f} px (frame 0: {area[0]:.0f})", loc="left",
                 fontsize=12, color=ink)
    for a in (a1, a2):
        a.grid(True, color="#e6e6e6", lw=0.6)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "confidence_plot.png")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    frame0_selection()
    tracking_good()
    confidence_plot()
    print("debug_overlay", debug_overlay())
    print("failure", failure())
    print("synthetic", synthetic())
    for p in sorted(OUT.glob("*.png")):
        print(p, cv2.imread(str(p)).shape)


if __name__ == "__main__":
    main()
