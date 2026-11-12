#!/usr/bin/env python3
"""Synthetic geometry checks and short real-video probes without manual labels.

Synthetic IoU is not real-video accuracy. Video timings exclude decoding.
All generated files go to --out; inputs are read-only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.trackers import get_tracker
from src.trackers.stamp_geometry import mask_iou
from tests.test_stamp import contact_frame, H, W


def synthetic_cases():
    yy, xx = np.mgrid[:H, :W]
    results = []
    cases = [('clean', 0, 1, 0), ('blur', 2, 1, 0),
             ('dim', 0, 0.65, 0), ('translated', 0, 1, 70)]
    for name, blur, gain, shift in cases:
        overlaps, timings = [], []
        for radius in [160, 220, 280, 320]:
            frame = contact_frame(radius, cx=760 + shift, seed=radius)
            if blur:
                frame = cv2.GaussianBlur(frame, (0, 0), blur)
            frame = np.clip(frame.astype(float) * gain, 0, 255).astype(np.uint8)
            tracker = get_tracker('stamp')
            start = time.perf_counter()
            tracker.init(frame, None)
            timings.append(time.perf_counter() - start)
            if tracker.init_result is not None:
                truth = (xx - 760 - shift)**2 + (yy - 500)**2 < radius**2
                overlaps.append(mask_iou(tracker.init_result.mask.astype(bool), truth))
        results.append({'case': name, 'mean_iou': float(np.mean(overlaps)) if overlaps else None,
                        'missing': 4 - len(overlaps), 'frames': 4, 'fps': 4 / sum(timings)})
    return results


def probe(video: Path, output: Path):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f'cannot open {video}')
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0 or count <= 0:
            raise ValueError(f'invalid video metadata: {video}')
        # Explicit probe location, not per-clip detector parameters.
        first = min(round((205 if video.stem == '260911174341' else 0) * fps), count - 1)
        tracker = get_tracker('stamp', fps=fps)
        statuses, reasons, timings = Counter(), Counter(), []
        for j, index in enumerate(range(first, min(count, first + round(fps * 2)),
                                        max(1, round(fps / 5)))):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise IOError(f'cannot decode {video} at frame {index}')
            start = time.perf_counter()
            if j == 0:
                tracker.init(frame, None)
                result = tracker.init_result
            else:
                result = tracker.step(frame, index - first)
            timings.append(time.perf_counter() - start)
            statuses[tracker.status] += 1
            reasons[tracker.diagnostics.get('reason')] += 1
            if video.stem == '260911161447' and j == 0 and result is not None:
                cv2.polylines(frame, [np.asarray(result.info['boundary'], np.int32)],
                              True, (0, 255, 0), 3)
                cv2.imwrite(str(output / 'native-overlay.jpg'), cv2.resize(frame, (1152, 768)))
        return {'video': video.name, 'start_s': first / fps, 'frames': len(timings),
                'accepted': statuses['contact'], 'statuses': dict(statuses),
                'reasons': dict(reasons), 'tracker_fps': len(timings) / sum(timings)}
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--videos', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    videos = [v for v in sorted(args.videos.glob('*.mp4')) if v.stem != '260831183057']
    if not videos:
        parser.error('no usable MP4 files in --videos')
    args.out.mkdir(parents=True, exist_ok=True)
    report = {'synthetic': synthetic_cases(), 'videos': []}
    for video in videos:
        result = probe(video, args.out)
        report['videos'].append(result)
        print(json.dumps(result), flush=True)
    (args.out / 'validation.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report['synthetic'], indent=2))


if __name__ == '__main__':
    main()
