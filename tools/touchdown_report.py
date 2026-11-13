#!/usr/bin/env python3
"""Touchdown / lift-off times and contact area for a zoomed-out (Stacking App) video.

  python tools/touchdown_report.py "Touchdown videos/touchdown_better.mp4"
  python tools/touchdown_report.py VIDEO --mode stamp      # close-up videos

Uses the same detector and the same hold-time hysteresis as the live window
(ContactOverlay), so the times printed are the ones its banner shows.
Areas are in the video's own pixels (screen pixels for screen recordings).
Optional --out writes the per-sample readings as CSV.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flaketrack.contact_overlay import ContactOverlay  # noqa: E402


def report(video: str, mode: str = "touchdown", sample_hz: float = 10.0, hold_s: float = 0.5):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps / sample_hz))
    ov = ContactOverlay(fps, 1.0, threaded=False, hold_s=hold_s, mode=mode)
    ov.set_enabled(True)
    rows = []
    for i in range(n):
        if i % step:
            if not cap.grab():
                break
            continue
        ok, f = cap.read()
        if not ok:
            break
        ov.submit(i, f)
        res = ov.latest[1] if ov.latest else None
        info = res.info if res is not None else {}
        rows.append({"frame": i, "t_s": round(i / fps, 3), "status": ov.status, "state": ov.contact_state,
                     "area_px": round(info.get("contact_area_px", 0.0)),
                     "front_velocity_px_per_s": info.get("front_velocity_px_per_s")})
    cap.release()
    return fps, rows, ov.events


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video")
    ap.add_argument("--mode", choices=["touchdown", "stamp"], default="touchdown")
    ap.add_argument("--hold", type=float, default=0.5, help="seconds of agreement before a state change")
    ap.add_argument("--out", help="CSV of per-sample readings")
    a = ap.parse_args()
    fps, rows, events = report(a.video, a.mode, hold_s=a.hold)
    print(f"{Path(a.video).name}  ({a.mode} mode, {len(rows)} samples)")
    if not events:
        print("  no touchdown detected")
    names = {"start": "touchdown", "present": "already touched down", "stop": "lift-off"}
    for kind, idx in events:
        print(f"  {names[kind]:22s} {idx / fps:7.2f} s  (frame {idx})")
    if rows:
        peak = max(rows, key=lambda r: r["area_px"])
        if peak["area_px"]:
            print(f"  {'peak contact area':22s} {peak['area_px']:,} px at {peak['t_s']:.2f} s")
    if a.out:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"  -> {a.out}")


if __name__ == "__main__":
    main()
