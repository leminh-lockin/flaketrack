#!/usr/bin/env python3
"""Run any registered tracker over a video segment, without ground truth.

This is the label-free part of the evaluation harness (tools/evaluate.py
is not written yet). It measures speed and produces something to look at;
it does NOT measure accuracy. When evaluate.py exists it should absorb
this: same JSON fields, plus the labelled metrics.

  python tools/run_tracker.py --tracker stamp \
      --video "Stamp Videos/260911161447.mp4" --name smoke_contact
  python tools/run_tracker.py --tracker stamp --video V.mp4 \
      --start 205 --end 260 --name onset_174341

Writes into --out (default data/results/<tracker>/):
  <tracker>_<name>.json          meta, timing, one record per processed frame
  <tracker>_<name>_overlay.mp4   overlay video (h264)
  <tracker>_<name>_curves.png    confidence and any numeric info fields vs time

Timing: `update_ms` is the tracker call alone; `e2e_ms` adds decode of
every frame consumed (including skipped ones when --frame-step > 1).
Reported as median and the slow tail (95th percentile of time = 5th
percentile of fps), because a tracker that stalls during contact is
useless even if its mean is fine.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.trackers import get_tracker  # noqa: E402
from src.trackers.base import TrackResult  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tracker", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--name", help="clip name for output files (default: video stem)")
    ap.add_argument("--start", type=float, default=0.0, help="start time, s")
    ap.add_argument("--end", type=float, default=None, help="end time, s")
    ap.add_argument("--frame-step", type=int, default=1,
                    help="process every Nth frame (5 fps budget at 30 fps = 6)")
    ap.add_argument("--init-point", type=int, nargs=2, metavar=("X", "Y"),
                    help="full-res click on the first frame; omit for trackers that self-initialise")
    ap.add_argument("--out", default=None)
    ap.add_argument("--overlay-width", type=int, default=1024)
    ap.add_argument("--no-overlay", action="store_true")
    return ap.parse_args()


class Overlay:
    def __init__(self, path: Path, w: int, h: int, fps: float):
        self.w, self.h = w, h
        self.proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
             "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)

    def write(self, img: np.ndarray):
        self.proc.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


def draw(frame: np.ndarray, res: TrackResult | None, w: int, idx: int, t: float,
         tracker: str) -> np.ndarray:
    H, W = frame.shape[:2]
    s = w / W
    img = cv2.resize(frame, (w, int(round(H * s)) // 2 * 2), interpolation=cv2.INTER_AREA)
    lines = [f"{tracker}  frame {idx}  t={t:7.2f}s"]
    if res is None:
        cv2.putText(img, "NO RELIABLE CONTACT MEASUREMENT", (10, img.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    else:
        info = res.info or {}
        poly = info.get("boundary")
        if poly:
            pts = (np.asarray(poly, np.float32) * s).astype(np.int32)
            cv2.polylines(img, [pts], True, (0, 255, 0), 2)
        elif res.mask is not None:
            m = cv2.resize(res.mask.astype(np.uint8), (img.shape[1], img.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, (0, 255, 0), 2)
        else:
            x, y, bw, bh = res.bbox
            cv2.rectangle(img, (int(x * s), int(y * s)), (int((x + bw) * s), int((y + bh) * s)),
                          (0, 255, 0), 2)
        e = info.get("ellipse")
        if e:
            cv2.ellipse(img, ((e["cx"] * s, e["cy"] * s), (e["axis_a"] * s, e["axis_b"] * s),
                              e["angle_deg"]), (0, 0, 255), 1)
        cx, cy = res.center
        cv2.drawMarker(img, (int(cx * s), int(cy * s)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
        lines.append(f"conf {res.confidence:.2f}")
        if "contact_area_px" in info:
            lines.append(f"area {info['contact_area_px'] / 1e6:.3f} Mpx")
        v = info.get("front_velocity_px_per_s")
        if v is not None:
            lines.append(f"front v {v:+7.1f} px/s")
    for k, line in enumerate(lines):
        y = 28 + 26 * k
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


def record(res: TrackResult | None) -> dict | None:
    if res is None:
        return None
    return {"bbox": [int(v) for v in res.bbox],
            "center": [round(float(v), 2) for v in res.center],
            "confidence": round(float(res.confidence), 4),
            "info": res.info or {}}


def plot_curves(path: Path, frames: list[dict], title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k in ("contact_area_px", "front_velocity_px_per_s")
            if any(f["result"] and f["result"]["info"].get(k) is not None for f in frames)]
    fig, axes = plt.subplots(1 + len(keys), 1, figsize=(11, 2.3 * (1 + len(keys))), sharex=True)
    axes = np.atleast_1d(axes)
    t = [f["time_s"] for f in frames]
    conf = [f["result"]["confidence"] if f["result"] else np.nan for f in frames]
    axes[0].plot(t, conf, lw=0.8)
    axes[0].set_ylabel("confidence")
    axes[0].set_ylim(-0.05, 1.05)
    for ax, k in zip(axes[1:], keys):
        y = [f["result"]["info"].get(k) if f["result"] else None for f in frames]
        ax.plot(t, [np.nan if v is None else v for v in y], lw=0.8)
        ax.set_ylabel(k.replace("_", " "), fontsize=8)
        ax.axhline(0, color="k", lw=0.4)
    axes[-1].set_xlabel("time in video (s)")
    axes[0].set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    a = parse_args()
    video = Path(a.video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)          # never assume 30: one video is 15 fps
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(round(a.start * fps))
    f1 = n_total if a.end is None else min(n_total, int(round(a.end * fps)))
    name = a.name or video.stem
    out = Path(a.out or Path("data/results") / a.tracker)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.tracker}_{name}"

    tracker = get_tracker(a.tracker, fps=fps, frame_step=a.frame_step)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    overlay = None
    frames: list[dict] = []
    upd_ms: list[float] = []
    e2e_ms: list[float] = []
    idx = f0
    t_e2e = time.perf_counter()
    while idx < f1:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        if idx == f0:
            tracker.init(frame, tuple(a.init_point) if a.init_point else None)
            res = getattr(tracker, "init_result", None)
        else:
            res = tracker.update(frame)
        t1 = time.perf_counter()
        upd_ms.append((t1 - t0) * 1e3)
        e2e_ms.append((t1 - t_e2e) * 1e3)
        frames.append({"frame": idx, "time_s": round(idx / fps, 4), "result": record(res),
                       "status": getattr(tracker, "status", "unknown"),
                       "diagnostics": getattr(tracker, "diagnostics", {}).copy()})
        if not a.no_overlay:
            img = draw(frame, res, a.overlay_width, idx, idx / fps, a.tracker)
            if overlay is None:
                overlay = Overlay(out / f"{stem}_overlay.mp4", img.shape[1], img.shape[0],
                                  fps / a.frame_step)
            overlay.write(img)
        t_e2e = time.perf_counter()
        # skip to the next processed frame; grab() decodes but skips colour conversion
        for _ in range(a.frame_step - 1):
            idx += 1
            if idx >= f1 or not cap.grab():
                idx = f1
                break
        idx += 1
    cap.release()
    if overlay:
        overlay.close()

    def pct(xs, q):
        return round(float(np.percentile(xs, q)), 2) if xs else None

    present = [f for f in frames if f["result"] is not None]
    summary = {
        "tracker": a.tracker, "video": str(video.resolve()), "name": name,
        "fps_video": fps, "frame_step": a.frame_step,
        "frames": [f0, frames[-1]["frame"] if frames else f0], "n_processed": len(frames),
        "init_point": a.init_point,
        "frac_with_result": round(len(present) / max(1, len(frames)), 4),
        "timing": {
            "update_ms_median": pct(upd_ms, 50), "update_ms_p95": pct(upd_ms, 95),
            "e2e_ms_median": pct(e2e_ms, 50), "e2e_ms_p95": pct(e2e_ms, 95),
            "fps_tracker_median": round(1e3 / pct(upd_ms, 50), 1) if upd_ms else None,
            "fps_tracker_p5": round(1e3 / pct(upd_ms, 95), 1) if upd_ms else None,
            "fps_e2e_median": round(1e3 / pct(e2e_ms, 50), 1) if e2e_ms else None,
            "fps_e2e_p5": round(1e3 / pct(e2e_ms, 95), 1) if e2e_ms else None,
            "note": "e2e = decode of every consumed frame + tracker; overlay drawing/encoding excluded",
        },
        "ground_truth": None,
        "per_frame": frames,
    }
    params = getattr(tracker, "p", None)
    if params is not None and hasattr(params, "__dataclass_fields__"):
        from dataclasses import asdict
        summary["params"] = asdict(params)
    (out / f"{stem}.json").write_text(json.dumps(summary))
    plot_curves(out / f"{stem}_curves.png", frames, f"{stem}  ({video.name})")
    t = summary["timing"]
    print(f"{stem}: {len(frames)} frames, result on {summary['frac_with_result']:.1%}; "
          f"tracker {t['fps_tracker_median']} fps (p5 {t['fps_tracker_p5']}), "
          f"e2e {t['fps_e2e_median']} fps (p5 {t['fps_e2e_p5']})")
    print(f"  -> {out / stem}.json" + ("" if a.no_overlay else ", _overlay.mp4") + ", _curves.png")


if __name__ == "__main__":
    main()
