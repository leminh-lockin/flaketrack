#!/usr/bin/env python3
"""Feed a clip to the live stamp stream at wall-clock rate, as a camera would,
and report throughput, dropped frames and latency; optionally fire a stage
trigger and report its latency.

  python tools/simulate_live.py --video V.mp4 --start 205 --end 260
  python tools/simulate_live.py --video V.mp4 --area-above 1.5e6      # trigger

Readout: processing_fps must be >= 5 (the project budget). Dropped frames
are expected and fine. The stream deliberately skips frames instead of
queueing them, so latency stays bounded.

Trigger thresholds have no defaults: the condition is the lab's decision
(open question for An). Any value passed here is for exercising the code
path and measuring latency, not a recommendation.

Latency = (signal time) - (time the triggering frame became available at
the source). It includes mailbox wait, tracker processing and the check.
It does not include camera exposure/readout/transfer before the frame
reaches the PC (hardware; measure on the rig), or the velocity estimator's
own smoothing lag (see StampStream docstring).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.trackers.stamp import SimulatedLiveSource, StampStream, TriggerCondition  # noqa: E402

BUDGET_FPS = 5.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", required=True)
    ap.add_argument("--name")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed vs real time")
    ap.add_argument("--area-above", type=float, help="trigger: contact area > this (full-res px)")
    ap.add_argument("--velocity-below", type=float,
                    help="trigger: front velocity < this (full-res px/s)")
    ap.add_argument("--hold", type=int, default=1, help="trigger: readings in a row")
    ap.add_argument("--rearm-s", type=float, default=2.0,
                    help="trigger: condition must be false this long before it can fire again")
    ap.add_argument("--out", default="data/results/stamp/live")
    a = ap.parse_args()

    trig = None
    if a.area_above is not None or a.velocity_below is not None:
        trig = TriggerCondition(area_above_px=a.area_above,
                                velocity_below_px_per_s=a.velocity_below, hold=a.hold,
                                rearm_s=a.rearm_s)
    src = SimulatedLiveSource(a.video, start_s=a.start, end_s=a.end, speed=a.speed)

    def on_trigger(ev):
        print(f"  TRIGGER at frame {ev.frame_idx} (t={ev.frame_idx / src.fps:.2f}s): "
              f"area {ev.reading.contact_area_px}, v {ev.reading.front_velocity_px_per_s}; "
              f"latency {ev.latency_s * 1e3:.1f} ms", flush=True)

    stream = StampStream(src, trigger=trig, on_trigger=on_trigger)
    rows = []
    for r in stream.readings():
        rows.append({"frame": r.frame_idx, "t_video_s": round(r.frame_idx / src.fps, 3),
                     "latency_ms": round(r.latency_s * 1e3, 1), "present": r.present,
                     "status": r.status, "velocity_reference": r.velocity_reference,
                     "contact_area_px": r.contact_area_px,
                     "front_velocity_px_per_s": r.front_velocity_px_per_s,
                     "dropped_before": r.dropped_before})
    st = stream.stats.summary()
    st["source_max_late_ms"] = round(src.max_late_s * 1e3, 1)
    st["budget_fps"] = BUDGET_FPS
    st["meets_budget"] = st["processing_fps"] >= BUDGET_FPS
    st["trigger"] = None if trig is None else {
        "area_above_px": trig.area_above_px,
        "velocity_below_px_per_s": trig.velocity_below_px_per_s, "hold": trig.hold,
        "rearm_s": trig.rearm_s,
        "events": [{"frame": e.frame_idx, "t_video_s": round(e.frame_idx / src.fps, 3),
                    "latency_ms": round(e.latency_s * 1e3, 1)} for e in stream.stats.triggers]}

    name = a.name or Path(a.video).stem
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_live.json").write_text(json.dumps({"video": a.video, "fps": src.fps,
                                                       "start_s": a.start, "end_s": a.end,
                                                       "speed": a.speed, "stats": st,
                                                       "readings": rows}))
    print(f"{name}: {st['source_frames']} source frames in {st['wall_s']} s; processed "
          f"{st['processed']} ({st['processing_fps']} fps, budget {BUDGET_FPS}: "
          f"{'OK' if st['meets_budget'] else 'FAIL'}), dropped {st['dropped']} "
          f"({st['dropped_frac']:.0%})")
    print(f"  latency frame->reading: median {st['latency_ms_median']} ms, "
          f"p95 {st['latency_ms_p95']} ms, max {st['latency_ms_max']} ms; "
          f"source decode late by up to {st['source_max_late_ms']} ms")
    if trig is not None:
        print(f"  triggers: {st['n_triggers']}, latency ms {st['trigger_latency_ms']}")
    print(f"  -> {out / name}_live.json")


if __name__ == "__main__":
    main()
