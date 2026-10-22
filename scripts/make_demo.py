"""Build runs/demo.mp4 (three runs in sequence, < 60 s) and the README images
in docs/img/ from existing run outputs.

    python scripts/make_demo.py

Each segment shows the tracker's own overlay video (outline + status) with
a zoomed panel around the flake, since on real clips the flake is ~2% of
the frame width.
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from flaketrack.video_io import VideoFileWriter

W, H = 1280, 720
CAPTION = 56
ZOOM = 400
FPS = 30

SEGMENTS = [
    # run dir, full-res width, frames to show, title, subtitle
    ("runs/final/synthetic", 640, None, "1  Synthetic clip (exact ground truth)",
     "faint flake, near distractor, stage drift; colour flips at frame 180 (stamp contact)"),
    ("runs/final/recording2", 2736, None, "2  Real clip: recording2, 30 fps",
     "repeated frames and stage moves of up to 34 px/frame; the outline stays on the flake"),
    ("runs/final/recording2_edge", 2736, 330, "3  Failure: flake leaves the frame",
     "LOST correctly while out of view; re-enters lower right ~frame 200 but never recovers"),
]


def read_rows(run: Path) -> list[dict]:
    return list(csv.DictReader(open(run / "track.csv")))


def text(img, s, org, scale=0.7, colour=(255, 255, 255), thick=1) -> None:
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def title_card(title: str, subtitle: str) -> np.ndarray:
    img = np.full((H, W, 3), 24, np.uint8)
    text(img, title, (80, H // 2 - 20), 1.2, thick=2)
    text(img, subtitle, (80, H // 2 + 30), 0.7, (200, 200, 200))
    return img


def compose(frame: np.ndarray, centre: tuple[float, float] | None, title: str, status: str) -> np.ndarray:
    canvas = np.full((H, W, 3), 24, np.uint8)
    main_w = W - ZOOM - 30
    s = min(main_w / frame.shape[1], (H - CAPTION - 20) / frame.shape[0])
    main = cv2.resize(frame, (round(frame.shape[1] * s), round(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
    y0 = CAPTION + (H - CAPTION - main.shape[0]) // 2
    canvas[y0:y0 + main.shape[0], 10:10 + main.shape[1]] = main
    if centre is not None:
        half = max(60, frame.shape[1] // 12)
        cx, cy = (int(round(v)) for v in centre)
        x0 = int(np.clip(cx - half, 0, frame.shape[1] - 2 * half))
        yy0 = int(np.clip(cy - half, 0, frame.shape[0] - 2 * half))
        crop = cv2.resize(frame[yy0:yy0 + 2 * half, x0:x0 + 2 * half], (ZOOM, ZOOM), interpolation=cv2.INTER_LINEAR)
        zy = CAPTION + (H - CAPTION - ZOOM) // 2
        canvas[zy:zy + ZOOM, W - ZOOM - 10:W - 10] = crop
        cv2.rectangle(canvas, (10 + int(x0 * s), y0 + int(yy0 * s)),
                      (10 + int((x0 + 2 * half) * s), y0 + int((yy0 + 2 * half) * s)), (200, 200, 200), 1)
        text(canvas, "zoom", (W - ZOOM - 10, zy - 8), 0.55, (200, 200, 200))
    text(canvas, title, (12, 36), 0.85, thick=2)
    colour = {"OK": (0, 255, 0), "LOW": (0, 255, 255), "LOST": (0, 0, 255)}[status]
    text(canvas, status, (W - 110, 36), 0.9, colour, 2)
    return canvas


def segment_frames(run: Path, full_w: int, limit: int | None):
    """Yield (overlay frame, zoom centre in overlay px, status) per frame."""
    rows = read_rows(run)
    cap = cv2.VideoCapture(str(run / "tracked.mp4"))
    last = None
    for i, r in enumerate(rows[:limit] if limit else rows):
        ok, f = cap.read()
        if not ok:
            break
        k = f.shape[1] / full_w
        if r["cx"]:
            last = (float(r["cx"]) * k, float(r["cy"]) * k)
        yield f, last, r["status"]
    cap.release()


def grab(run: Path, frame: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(run / "tracked.mp4"))
    for _ in range(frame):
        cap.grab()
    ok, f = cap.read()
    cap.release()
    return f


def readme_images(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    run = Path("runs/final/recording2")
    rows = read_rows(run)
    f = grab(run, 250)
    k = f.shape[1] / 2736
    r = rows[250]
    img = compose(f, (float(r["cx"]) * k, float(r["cy"]) * k), "recording2, frame 250 (mid stage move)", r["status"])
    cv2.imwrite(str(out / "screenshot_recording2.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])

    edge = Path("runs/final/recording2_edge")
    rows = read_rows(edge)
    tiles = []
    for i in (0, 55):
        f = grab(edge, i)
        k = f.shape[1] / 2736
        r = rows[i] if rows[i]["cx"] else rows[51]  # frame 55 is LOW: zoom on the last OK position
        tiles.append(compose(f, (float(r["cx"]) * k, float(r["cy"]) * k), f"edge flake, frame {i}", rows[i]["status"]))
    # Frame 261: the flake is back in view but the track stays LOST. The
    # debug video (processing scale) shows why: the prediction (blue) is the
    # sliver that was left of the flake as it slid out of frame, and the
    # refined mask (green) agrees with that sliver, not the whole flake.
    # (805, 480) is the flake's position there, read off that debug frame.
    dbg = Path("runs/final/recording2_edge_debug/debug/refine.mp4")
    cap = cv2.VideoCapture(str(dbg))
    for _ in range(260):
        cap.grab()
    _, d = cap.read()
    cap.release()
    t = compose(d, (805, 480), "frame 261 (debug): back in view, still LOST", rows[261]["status"])
    text(t, "blue = prediction, green = refined", (W - ZOOM - 10, H - 40), 0.55, (200, 200, 200))
    tiles.append(t)
    small = [cv2.resize(t, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for t in tiles]
    cv2.imwrite(str(out / "failure_edge.jpg"), np.hstack(small), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> None:
    readme_images(Path("docs/img"))
    with VideoFileWriter("runs/demo.mp4", FPS, (W, H)) as vw:
        n = 0
        for run, full_w, limit, title, sub in SEGMENTS:
            card = title_card(title, sub)
            for _ in range(int(1.5 * FPS)):
                vw.write(card)
                n += 1
            for f, centre, status in segment_frames(Path(run), full_w, limit):
                vw.write(compose(f, centre, title, status))
                n += 1
    print(f"runs/demo.mp4: {n} frames = {n / FPS:.1f} s; images in docs/img/")


if __name__ == "__main__":
    main()
