#!/usr/bin/env python3
"""Post-hoc contact report for a whole recording.

Runs the stamp tracker over a video and writes a contact-area-versus-time
curve, with first detection, peak area and last detection marked.
Long sessions contain several pickups; each becomes its own event.

  python tools/contact_report.py --video "Stamp Videos/260831183105-004.mp4"

Outputs in --out (default data/results/stamp/report/):
  <name>_area.csv     frame, time_s, present, contact_area_px,
                      front_velocity_px_per_s, confidence, event
  <name>_events.csv   one row per contact event
  <name>_report.json  the same events plus run metadata
  <name>_report.png   area (and front velocity) vs time, events marked

Definitions (all from the tracker's own output, not ground truth):
  event      run of frames with a contact region, dropouts <= --gap-s
             bridged, shorter than --sustain-s discarded
  onset      first frame of the event. If that is the first frame
             analysed, onset_in_recording = False: contact began earlier.
  observation_end  last supported detection; NOT evidence of physical lift-off.
  lift_off   unknown (null): this detector cannot confirm physical separation.
  peak       maximum of the area curve after a 5-sample running median,
             so a single bad frame cannot become the peak.
Areas are visible-region pixels at full resolution: when the contact region
is larger than the illuminated field, the area is the visible part only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.trackers import get_tracker  # noqa: E402
from src.trackers.stamp import segment_events  # noqa: E402


def run(video: Path, frame_step: int | None, start_s: float, end_s: float | None):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = frame_step or max(1, int(round(fps / 10)))       # ~10 Hz by default
    f0 = int(round(start_s * fps))
    f1 = n if end_s is None else min(n, int(round(end_s * fps)))
    tracker = get_tracker("stamp", fps=fps, frame_step=step)
    if f0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    rows = []
    idx, t0, next_report = f0, time.perf_counter(), 0.1
    while idx < f1:
        ok, frame = cap.read()
        if not ok:
            break
        if idx == f0:
            tracker.init(frame, None)
            res = tracker.init_result
        else:
            res = tracker.update(frame)
        info = res.info if res else {}
        rows.append({"frame": idx, "time_s": round(idx / fps, 3), "present": res is not None,
                     "contact_area_px": info.get("contact_area_px"),
                     "front_velocity_px_per_s": info.get("front_velocity_px_per_s"),
                     "confidence": None if res is None else round(res.confidence, 3),
                     "status": tracker.status,
                     "reason": tracker.diagnostics.get("reason"),
                     "velocity_reference": info.get("velocity_reference"),
                     "substrate_velocity_px_per_s": info.get("substrate_velocity_px_per_s")})
        for _ in range(step - 1):
            idx += 1
            if idx >= f1 or not cap.grab():
                idx = f1
                break
        idx += 1
        done = (idx - f0) / max(1, f1 - f0)
        if done >= next_report:
            print(f"  {done:4.0%}  t={idx / fps:7.1f}s  ({time.perf_counter() - t0:5.0f}s elapsed)",
                  flush=True)
            next_report += 0.1
    cap.release()
    return rows, fps, step, time.perf_counter() - t0


def running_median(x: np.ndarray, k: int = 5) -> np.ndarray:
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, k), axis=1)


def find_events(rows, fps, sustain_s, gap_s):
    frames = [r["frame"] for r in rows]
    present = [r["present"] for r in rows]
    eps = segment_events(frames, present, fps, sustain_s, gap_s)
    area = np.array([r["contact_area_px"] if r["present"] else np.nan for r in rows], float)
    pos = {f: i for i, f in enumerate(frames)}
    events = []
    for k, (s, e) in enumerate(eps, 1):
        i0, i1 = pos[s], pos[e]
        seg = area[i0:i1 + 1]
        known = np.flatnonzero(np.isfinite(seg))
        filled = np.interp(np.arange(len(seg)), known, seg[known])  # peak smoothing only; CSV remains missing
        sm = running_median(filled)
        ip = int(np.argmax(sm))
        events.append({
            "event": k,
            "onset_frame": s, "onset_s": round(s / fps, 2),
            "onset_in_recording": i0 > 0,
            "peak_frame": frames[i0 + ip], "peak_s": round(frames[i0 + ip] / fps, 2),
            "peak_area_px": round(float(sm[ip]), 0),
            "observation_end_frame": e, "observation_end_s": round(e / fps, 2),
            "lift_off_frame": None, "lift_off_s": None,
            "lift_off_in_recording": False,
            "end_reason": "tracking_interval_ended_not_confirmed_lift_off",
            "duration_s": round((e - s) / fps, 2),
            "frac_frames_with_contact": round(float(np.mean(~np.isnan(seg))), 3),
        })
        for r in rows[i0:i1 + 1]:
            r["event"] = k
    return events


def plot(path, rows, events, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array([r["time_s"] for r in rows])
    a = np.array([r["contact_area_px"] if r["present"] else np.nan for r in rows], float) / 1e6
    v = np.array([r["front_velocity_px_per_s"] if r["present"] and
                  r["front_velocity_px_per_s"] is not None else np.nan for r in rows], float)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(13, 5.5), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    ax.plot(t, a, lw=0.8, color="tab:blue")
    for e in events:
        ax.axvspan(e["onset_s"], e["observation_end_s"], color="tab:green", alpha=0.08)
        ax.plot(e["onset_s"], 0, marker="^", color="tab:green", ms=9, clip_on=False)
        ax.plot(e["peak_s"], e["peak_area_px"] / 1e6, "o", color="tab:red", ms=6)
        ax.plot(e["observation_end_s"], 0, marker="x", color="k", ms=9, mew=2, clip_on=False)
        lbl = f"#{e['event']}"
        if not e["onset_in_recording"]:
            lbl += " (in contact at start)"
        if not e["lift_off_in_recording"]:
            lbl += " (in contact at end)"
        ax.annotate(lbl, (e["peak_s"], e["peak_area_px"] / 1e6), textcoords="offset points",
                    xytext=(4, 6), fontsize=8)
    ax.set_ylabel("visible contact area (Mpx)")
    ax.set_ylim(bottom=0)
    ax.set_title(f"{title}   ^ first detection   o peak   x last detection", fontsize=9)
    bx.plot(t, v, lw=0.6, color="tab:purple")
    bx.axhline(0, color="k", lw=0.4)
    bx.set_ylabel("front velocity (px/s)")
    bx.set_xlabel("time in recording (s)")
    if np.isfinite(v).any():
        lim = np.nanpercentile(np.abs(v), 99) * 1.2 + 1
        bx.set_ylim(-lim, lim)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", required=True)
    ap.add_argument("--name")
    ap.add_argument("--frame-step", type=int, default=None, help="default: ~10 Hz")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--sustain-s", type=float, default=1.0)
    ap.add_argument("--gap-s", type=float, default=0.5)
    ap.add_argument("--out", default="data/results/stamp/report")
    a = ap.parse_args()
    video = Path(a.video)
    name = a.name or video.stem
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, fps, step, secs = run(video, a.frame_step, a.start, a.end)
    events = find_events(rows, fps, a.sustain_s, a.gap_s)

    with open(out / f"{name}_area.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["frame", "time_s", "present", "contact_area_px",
                                           "front_velocity_px_per_s", "confidence", "status", "reason", "velocity_reference",
                                           "substrate_velocity_px_per_s", "event"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "present": int(r["present"]), "event": r.get("event", "")})
    with open(out / f"{name}_events.csv", "w", newline="") as fh:
        if events:
            w = csv.DictWriter(fh, fieldnames=list(events[0]))
            w.writeheader()
            w.writerows(events)
    meta = {"video": str(video.resolve()), "fps": fps, "frame_step": step,
            "frames_analysed": len(rows), "seconds_to_run": round(secs, 1),
            "sustain_s": a.sustain_s, "gap_s": a.gap_s, "events": events}
    (out / f"{name}_report.json").write_text(json.dumps(meta, indent=1))
    plot(out / f"{name}_report.png", rows, events, f"{name}  ({video.name})")

    print(f"{name}: {len(rows)} frames analysed (every {step}) in {secs:.0f}s; "
          f"{len(events)} contact event(s)")
    for e in events:
        on = f"{e['onset_s']}s" + ("" if e["onset_in_recording"] else " (already in contact)")
        off = f"{e['observation_end_s']}s" + ("" if e["lift_off_in_recording"] else " (end unconfirmed)")
        print(f"  #{e['event']}: onset {on}, peak {e['peak_area_px'] / 1e6:.2f} Mpx at "
              f"{e['peak_s']}s, last detection {off}")
    print(f"  -> {out}/{name}_report.png, _area.csv, _events.csv, _report.json")


if __name__ == "__main__":
    main()
