#!/usr/bin/env python3
"""Make side-by-side stamp demos from unchanged source videos.

Left: raw image. Right: accepted native contour, or explicit missing/uncertain
status. Samples at approximately 10 Hz and preserves source playback speed.
No stale contours, interpolated masks, or parameter overrides are used.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.trackers import get_tracker

CLIPS = [
    ('01_clear_contact', 'Clear contact', '260911161447.mp4', 0, 12),
    ('02_contact_appearing', 'Contact appearing and expanding', '260911174341.mp4', 214, 238),
    ('03_retreat', 'Contact retreat', 'Bottom_stack_middle_hBN_pickup.mp4', 80, 106),
    ('04_ambiguous', 'Ambiguous contact: abstention example', 'Bottom_stack_TMD_2_pickup.mp4', 0, 12),
]


def label(image, text, position, colour=(235, 235, 235), scale=0.65):
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def render(frame, result, status, reason, title, seconds, rate):
    width, height, top, bottom = 960, 640, 68, 100
    panel = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    canvas = np.full((top + height + bottom, width * 2, 3), 20, np.uint8)
    canvas[top:top+height, :width] = panel
    canvas[top:top+height, width:] = panel
    label(canvas, title, (20, 27), scale=0.8)
    label(canvas, 'RAW VIDEO', (20, 55))
    label(canvas, 'TRACKER OUTPUT | green = accepted contact boundary', (width+20, 55))
    if result is not None:
        polygon = np.asarray(result.info['boundary'], np.float32)
        polygon *= [width / frame.shape[1], height / frame.shape[0]]
        polygon += [width, top]
        cv2.polylines(canvas, [np.round(polygon).astype(np.int32)], True, (40, 255, 70), 2, cv2.LINE_AA)
    colour = (40, 255, 70) if status == 'contact' else (0, 200, 255)
    display_status = {'contact': 'CONTACT BOUNDARY ACCEPTED',
                      'uncertain': 'UNCERTAIN - measurement withheld',
                      'no_contact_observed': 'NO CONTACT BOUNDARY DETECTED'}[status]
    label(canvas, f'Source time: {seconds:.2f} s | {rate:g} fps sampling | original playback speed',
          (20, top+height+28))
    label(canvas, 'No trained model or manual annotations. This preview does not establish accuracy.',
          (20, top+height+58), scale=0.55)
    label(canvas, display_status, (width+20, top+height+28), colour)
    if result is not None:
        area = result.info['contact_area_px'] / 1e6
        label(canvas, f'Visible contact area: {area:.3f} million pixels', (width+20, top+height+58))
        velocity = result.info.get('substrate_velocity_px_per_s')
        text = 'Substrate-relative velocity unavailable' if velocity is None else f'Substrate-relative front velocity: {velocity:+.1f} px/s'
        label(canvas, text, (width+20, top+height+84), scale=0.55)
    else:
        label(canvas, reason.replace('_', ' '), (width+20, top+height+58), colour)
    return canvas


def make_clip(root, out, spec):
    name, title, filename, start, end = spec
    source = root / filename
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise IOError(f'cannot open {source}')
    encoder = None
    rows = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        step = max(1, round(fps/10))
        rate = fps/step
        first, stop = round(start*fps), min(round(end*fps), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        tracker = get_tracker('stamp', fps=fps)
        target = out / f'{name}.mp4'
        encoder = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-n',
            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '1920x808', '-r', str(rate), '-i', '-',
            '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(target)], stdin=subprocess.PIPE)
        for idx in range(first, stop):
            if (idx-first) % step:
                if not cap.grab():
                    raise IOError(f'decode failed at {idx}')
                continue
            ok, frame = cap.read()
            if not ok:
                raise IOError(f'decode failed at {idx}')
            if idx == first:
                tracker.init(frame, None)
                result = tracker.init_result
            else:
                result = tracker.step(frame, idx-first)
            reason = tracker.diagnostics.get('reason', '')
            rendered = render(frame, result, tracker.status, reason, title, idx/fps, rate)
            encoder.stdin.write(rendered.tobytes())
            rows.append({'frame': idx, 'source_time_s': idx/fps, 'status': tracker.status,
                         'diagnostics': tracker.diagnostics.copy(), 'result': result.info if result else None})
            if len(rows) == 1 or idx >= first + (stop-first)//2 and not (out / f'{name}.jpg').exists():
                cv2.imwrite(str(out / f'{name}.jpg'), rendered)
            if len(rows) % 50 == 0:
                print(f'{name}: {idx/fps:.1f}/{end}s', flush=True)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f'ffmpeg failed for {name}')
        meta = {'title': title, 'source': str(source.resolve()), 'start_s': start, 'end_s': end,
                'sampling_fps': rate, 'frames': len(rows),
                'statuses': dict(Counter(r['status'] for r in rows)), 'per_frame': rows}
        (out / f'{name}.json').write_text(json.dumps(meta, indent=2, allow_nan=False))
        print(f'{name}: complete; {meta["statuses"]}', flush=True)
        return target
    finally:
        cap.release()
        if encoder is not None and encoder.poll() is None:
            encoder.stdin.close()
            encoder.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--videos', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new output directory')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    outputs = [make_clip(args.videos, args.out, clip) for clip in CLIPS]
    # Controlled filenames; concat paths are relative to the manifest.
    manifest = args.out / 'concat.txt'
    manifest.write_text(''.join(f"file '{p.name}'\n" for p in outputs))
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-n', '-f', 'concat',
                    '-safe', '1', '-i', str(manifest), '-c', 'copy', '-movflags', '+faststart',
                    str(args.out / '00_all_demos.mp4')], check=True)
    (args.out / 'README.md').write_text(
        '# Stamp visual review\n\nLeft: raw video. Right: accepted native contour in green. '
        'Uncertain frames have no contour. Source playback speed is preserved with approximately 10 Hz sampling. '
        'No manual labels or per-clip detector tuning.\n\n' +
        '\n'.join(f'- [{title}]({name}.mp4): `{filename}`, {start}–{end} s.'
                  for name, title, filename, start, end in CLIPS) +
        '\n\n`00_all_demos.mp4` combines all four. JSON files contain per-frame diagnostics. '
        'Detection coverage is not measured accuracy.\n')


if __name__ == '__main__':
    main()
