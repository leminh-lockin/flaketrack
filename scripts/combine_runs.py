"""Draw the outlines of several runs on the same video (one flake per run).

    python scripts/combine_runs.py --video data/raw/recording2.avi \
        --runs runs/multi/A_yellow runs/multi/B_darkblue ... --out runs/multi/all_flakes.mp4

The tracker follows one flake per run; to follow several, run it once per
flake and combine the outputs here. LOST frames of a run draw nothing for
that flake (its legend entry turns red).

Also prints how constant the pairwise centroid distances stayed: flakes
sitting on the same substrate keep their separations while the stage
moves, so a jump there exposes a tracker that slipped onto another flake.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from flaketrack.video_io import VideoFileWriter, VideoReader, even_video_size

COLOURS = [(0, 255, 0), (255, 140, 0), (0, 215, 255), (255, 0, 255), (60, 60, 255), (255, 255, 0),
           (180, 255, 180), (255, 180, 180)]


def load(run: Path) -> list[dict]:
    return [json.loads(l) for l in (run / "masks.jsonl").read_text().splitlines()]


def distance_check(runs: list[Path]) -> None:
    pos = {}
    for r in runs:
        rows = list(csv.DictReader(open(r / "track.csv")))
        pos[r.name] = np.array([[float(x["cx"] or "nan"), float(x["cy"] or "nan")] for x in rows])
    sds = []
    for a, b in itertools.combinations(pos, 2):
        d = np.linalg.norm(pos[a] - pos[b], axis=1)
        sds.append((float(np.nanstd(d)), float(np.nanmax(d) - np.nanmin(d)), a, b))
    sds.sort(reverse=True)
    print(f"pairwise centroid distances, {len(sds)} pairs: median std "
          f"{np.median([s[0] for s in sds]):.2f} px; worst pair {sds[0][2]}-{sds[0][3]} "
          f"std {sds[0][0]:.2f} px, range {sds[0][1]:.1f} px (full-res)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-side", type=int, default=1920)
    args = ap.parse_args()

    recs = [load(r) for r in args.runs]
    reader = VideoReader(args.video)
    size = even_video_size(reader.width, reader.height, args.max_side)
    sx, sy = size[0] / reader.width, size[1] / reader.height
    with VideoFileWriter(args.out, reader.fps, size) as vw:
        for i, frame in reader:
            img = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            for k, (run, rec) in enumerate(zip(args.runs, recs)):
                colour = COLOURS[k % len(COLOURS)]
                r = rec[i] if i < len(rec) else {"status": "LOST", "polygons": []}
                for p in r["polygons"]:
                    pts = np.round((np.asarray(p) + 0.5) * (sx, sy) - 0.5).astype(np.int32)
                    cv2.polylines(img, [pts], True, colour, 2, cv2.LINE_AA)
                label = f"{run.name}: {r['status']}"
                y = 30 + 26 * k
                cv2.rectangle(img, (6, y - 19), (20 + 11 * len(label), y + 7), (0, 0, 0), -1)
                cv2.putText(img, label, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            colour if r["status"] != "LOST" else (0, 0, 255), 1, cv2.LINE_AA)
            cv2.putText(img, f"#{i}", (size[0] - 90, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            vw.write(img)
    print("wrote", args.out)
    distance_check(args.runs)


if __name__ == "__main__":
    main()
