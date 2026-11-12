#!/usr/bin/env python3
"""Offline forward/backward stamp audit. No labels, training, or accuracy claims.

Example: python tools/check_stamp_consistency.py --video clip.mp4 --end 20 --out runs/audit.json
Only one decoded frame is retained; reverse seeking trades disk I/O for bounded RAM.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.trackers import get_tracker
from src.trackers.stamp_geometry import mask_iou


def polygon_mask(record, shape):
    m = np.zeros(shape, np.uint8)
    if record is not None:
        cv2.fillPoly(m, [np.asarray(record['boundary'], np.int32)], 1)
    return m.astype(bool)


def reconcile(forward, backward, shape, minimum_iou=0.8):
    """Agreement is a necessary acceptance check, never a proof of correctness."""
    if forward is None or backward is None:
        return None, None
    iou = mask_iou(polygon_mask(forward, shape), polygon_mask(backward, shape))
    return (forward if iou >= minimum_iou else None), iou


def audit(video, start_s=0.0, end_s=None, frame_step=3, minimum_iou=0.8):
    if frame_step < 1 or start_s < 0 or (end_s is not None and end_s <= start_s):
        raise ValueError('invalid frame range or step')
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f'cannot open {video}')
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError('video has no valid fps')
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        first = round(start_s * fps)
        end = count if end_s is None else min(count, round(end_s * fps))
        indices = list(range(first, end, frame_step))
        if not indices:
            raise ValueError('empty video range')
        shape = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        passes = []
        t0 = time.perf_counter()
        for order in (indices, indices[::-1]):
            tracker = get_tracker('stamp', fps=fps)
            records = {}
            for j, idx in enumerate(order):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok:
                    raise IOError(f'cannot decode frame {idx}')
                if j == 0:
                    tracker.init(frame, None)
                    result = tracker.init_result
                else:
                    result = tracker.step(frame, abs(idx-order[0]))
                records[idx] = {'result': result.info if result else None,
                                'status': tracker.status, 'diagnostics': tracker.diagnostics.copy()}
            passes.append(records)
        rows = []
        for idx in indices:
            f, b = (p[idx] for p in passes)
            accepted, iou = reconcile(f['result'], b['result'], shape, minimum_iou)
            status = 'contact' if accepted is not None else 'uncertain'
            if f['status'] == b['status'] == 'no_contact_observed':
                status = 'no_contact_observed'
            rows.append({'frame': idx, 'time_s': idx/fps, 'status': status,
                         'forward_backward_iou': iou, 'result': accepted,
                         'forward': f, 'backward': b})
        agreements = [r['forward_backward_iou'] for r in rows if r['forward_backward_iou'] is not None]
        return {'video': str(Path(video).resolve()), 'fps': fps, 'frame_step': frame_step,
                'note': 'Consistency is not measured accuracy. Reverse-pass velocities have reverse-time sign; accepted results use forward time.',
                'summary': {'frames': len(rows), 'accepted': sum(r['status']=='contact' for r in rows),
                            'uncertain': sum(r['status']=='uncertain' for r in rows),
                            'mean_agreement_iou': float(np.mean(agreements)) if agreements else None,
                            'wall_s': time.perf_counter()-t0}, 'per_frame': rows}
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True)
    parser.add_argument('--start', type=float, default=0)
    parser.add_argument('--end', type=float)
    parser.add_argument('--frame-step', type=int, default=3)
    parser.add_argument('--minimum-iou', type=float, default=0.8)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if not 0 <= args.minimum_iou <= 1:
        parser.error('--minimum-iou must be in [0, 1]')
    report = audit(args.video, args.start, args.end, args.frame_step, args.minimum_iou)
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
