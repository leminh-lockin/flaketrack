"""Contact sheet of selected video frames with GT mask outlines.

Each tile: the full frame with the outline, and below it a 3x zoom around the
target without and with the outline (synthetic flakes are faint by design, so
the bare zoom is the honest view of what the tracker sees).

    python scripts/contact_sheet.py --video runs/synth/video.mp4 \
        --masks runs/synth/gt_masks --frames 0 90 179 180 270 --out runs/synth/sheet.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

ZOOM_HALF = 55   # crop half-size around the GT centroid, px
ZOOM = 3


def read_frames(video: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    frames, i = {}, 0
    while len(frames) < len(wanted):
        ok, f = cap.read()
        if not ok:
            break
        if i in wanted:
            frames[i] = f
        i += 1
    cap.release()
    return frames


def outline(img: np.ndarray, mask: np.ndarray, scale: int = 1) -> np.ndarray:
    m = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) if scale > 1 else mask
    contours, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = img.copy()
    cv2.drawContours(out, contours, -1, (0, 255, 0), 1)
    return out


def tile(frame: np.ndarray, mask: np.ndarray, idx: int) -> np.ndarray:
    h, w = frame.shape[:2]
    top = outline(frame, mask)
    cv2.putText(top, f"frame {idx}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(top, f"frame {idx}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    ys, xs = np.nonzero(mask)
    cx, cy = (int(xs.mean()), int(ys.mean())) if xs.size else (w // 2, h // 2)
    x0, y0 = np.clip(cx - ZOOM_HALF, 0, w - 2 * ZOOM_HALF), np.clip(cy - ZOOM_HALF, 0, h - 2 * ZOOM_HALF)
    sl = (slice(y0, y0 + 2 * ZOOM_HALF), slice(x0, x0 + 2 * ZOOM_HALF))
    crop = cv2.resize(frame[sl], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    zoom = np.hstack([crop, outline(crop, mask[sl], ZOOM)])
    zoom = cv2.resize(zoom, (w, int(zoom.shape[0] * w / zoom.shape[1])), interpolation=cv2.INTER_AREA)
    return np.vstack([top, zoom])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--masks", type=Path, required=True)
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cols", type=int, default=3)
    args = ap.parse_args()

    frames = read_frames(args.video, set(args.frames))
    tiles = [tile(frames[i], cv2.imread(str(args.masks / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE), i)
             for i in args.frames]
    blank = np.full_like(tiles[0], 255)
    tiles += [blank] * (-len(tiles) % args.cols)
    rows = [np.hstack(tiles[r:r + args.cols]) for r in range(0, len(tiles), args.cols)]
    cv2.imwrite(str(args.out), np.vstack(rows))
    print(args.out)


if __name__ == "__main__":
    main()
