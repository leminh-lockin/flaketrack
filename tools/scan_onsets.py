#!/usr/bin/env python3
"""Run scan_contact / detect_contact_onset over whole videos and write the
contact episodes, for checking against hand-noted contact times.

  python tools/scan_onsets.py VIDEO [VIDEO ...] [--out data/results/stamp/onsets]

One JSON per video (episodes in frames and seconds, plus the per-sample
score curve) and a PNG of the score curve with episodes shaded.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.trackers.stamp import StampParams, scan_contact  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default="data/results/stamp/onsets")
    ap.add_argument("--sample-hz", type=float, default=10.0)
    ap.add_argument("--sustain-s", type=float, default=1.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = StampParams()
    for v in a.videos:
        t0 = time.perf_counter()
        scan = scan_contact(v, sample_hz=a.sample_hz, sustain_s=a.sustain_s, params=p)
        fps = scan.fps
        eps = [{"start_frame": s, "end_frame": e,
                "start_s": round(s / fps, 2), "end_s": round(e / fps, 2)} for s, e in scan.episodes]
        rec = {"video": str(Path(v).resolve()), "fps": fps, "sample_step": scan.frame_step,
               "onset_frame": eps[0]["start_frame"] if eps else None,
               "onset_s": eps[0]["start_s"] if eps else None,
               "episodes": eps,
               "frames": scan.frames, "scores": scan.scores,
               "scan_seconds": round(time.perf_counter() - t0, 1)}
        stem = Path(v).stem
        (out / f"{stem}.json").write_text(json.dumps(rec))
        _plot(out / f"{stem}.png", rec, stem)
        print(f"{stem}: onset {rec['onset_s']} s; episodes "
              + ", ".join(f"{e['start_s']}-{e['end_s']} s" for e in eps)
              + f"  ({rec['scan_seconds']} s to scan)", flush=True)


def _plot(path, rec, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = [f / rec["fps"] for f in rec["frames"]]
    fig, ax = plt.subplots(figsize=(11, 2.4))
    ax.plot(t, rec["scores"], lw=0.7)
    for e in rec["episodes"]:
        ax.axvspan(e["start_s"], e["end_s"], color="g", alpha=0.15)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("tracker confidence")
    ax.set_title(f"{title}: contact episodes (green)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
