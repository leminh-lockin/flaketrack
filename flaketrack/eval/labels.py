"""Hand labels for real clips: export tracker drafts, fix them by hand.

    python -m flaketrack.eval.labels export --run runs/<run> --video <clip> --every 10 --out labels/<clip>/
    python -m flaketrack.eval.labels edit labels/<clip>/

export writes frame_<n>.png (full-res video frame) and mask_<n>.png (the
tracker's outline from masks.jsonl, 0/255) for every N-th frame. These are
drafts only. edit is the only thing that writes gt_<n>.png: ground truth
must come from a person, never from the tracker being evaluated.

Editor: left-drag paint, right-drag erase, [ / ] brush size, n / p next /
previous frame, s save, h hide/show overlay, Esc or q quit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .. import masks
from ..video_io import VideoReader

MAX_W, MAX_H = 1400, 900


def name(kind: str, frame: int) -> str:
    return f"{kind}_{frame:06d}.png"


def labelled_frames(d: str | Path, kind: str) -> list[int]:
    return sorted(int(p.stem.split("_")[1]) for p in Path(d).glob(f"{kind}_*.png"))


# ---------------------------------------------------------------- export

def export(run: str | Path, video: str | Path, every: int, out: str | Path) -> list[int]:
    run, out = Path(run), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    polys = {}
    for line in (run / "masks.jsonl").read_text().splitlines():
        rec = json.loads(line)
        polys[rec["frame"]] = (rec["status"], rec["polygons"])
    reader = VideoReader(video)
    shape = (reader.height, reader.width)
    written = []
    for i, frame in reader:
        if i % every or i not in polys:
            continue
        cv2.imwrite(str(out / name("frame", i)), frame)
        status, p = polys[i]
        draft = masks.from_polygons(p, shape)  # LOST -> empty draft
        cv2.imwrite(str(out / name("mask", i)), masks.as_u8(draft))
        written.append(i)
    meta = {"video": str(video), "run": str(run), "every": every, "frames": written,
            "size": [reader.width, reader.height],
            "note": "mask_*.png are tracker drafts; gt_*.png are written only by the editor"}
    with open(out / "export.json", "w") as f:
        json.dump(meta, f, indent=2)
    return written


# ---------------------------------------------------------------- editor state

class Editor:
    """Label editing state, driven by method calls (testable without a window).

    Painting happens on the full-resolution mask; display coordinates are
    mapped through the display scale, so the brush is in display pixels.
    """

    def __init__(self, d: str | Path):
        self.d = Path(d)
        self.frames = labelled_frames(self.d, "frame")
        if not self.frames:
            raise FileNotFoundError(f"no frame_*.png in {self.d} (run export first)")
        self.brush = 8
        self.show = True
        self.load(0)

    def load(self, idx: int) -> None:
        self.idx = int(np.clip(idx, 0, len(self.frames) - 1))
        f = self.frames[self.idx]
        self.image = cv2.imread(str(self.d / name("frame", f)), cv2.IMREAD_COLOR)
        H, W = self.image.shape[:2]
        self.scale = min(1.0, MAX_W / W, MAX_H / H)
        self.display = cv2.resize(self.image, (round(W * self.scale), round(H * self.scale)),
                                  interpolation=cv2.INTER_AREA)
        gt = self.d / name("gt", f)
        src = gt if gt.exists() else self.d / name("mask", f)
        m = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        self.mask = m > 0 if m is not None else np.zeros((H, W), bool)
        self.source = "gt" if gt.exists() else "draft"
        self.dirty = False
        self.last: tuple[float, float] | None = None

    @property
    def frame(self) -> int:
        return self.frames[self.idx]

    def stroke(self, xd: float, yd: float, paint: bool, start: bool = False) -> None:
        """Paint (or erase) from the previous stroke point to (xd, yd)."""
        p = (xd / self.scale, yd / self.scale)
        q = p if start or self.last is None else self.last
        r = max(1, round(self.brush / self.scale))
        m = self.mask.astype(np.uint8)
        cv2.line(m, tuple(map(round, q)), tuple(map(round, p)), 1 if paint else 0, 2 * r + 1)
        cv2.circle(m, tuple(map(round, p)), r, 1 if paint else 0, -1)
        self.mask = m > 0
        self.last = p
        self.dirty = True

    def end_stroke(self) -> None:
        self.last = None

    def set_brush(self, delta: int) -> None:
        self.brush = int(np.clip(self.brush + delta, 1, 100))

    def save(self) -> Path:
        path = self.d / name("gt", self.frame)
        cv2.imwrite(str(path), masks.as_u8(self.mask))
        self.source, self.dirty = "gt", False
        return path

    def render(self, cursor: tuple[int, int] | None = None) -> np.ndarray:
        img = self.display.copy()
        if self.show:
            # uint8 area-downscale: ~10x faster than masks.scale_mask's float
            # path on 20-megapixel frames, which matters at every mouse move.
            dm = cv2.resize(masks.as_u8(self.mask), (img.shape[1], img.shape[0]),
                            interpolation=cv2.INTER_AREA) > 127
            tint = img.copy()
            tint[dm] = (255, 0, 255)
            img = cv2.addWeighted(tint, 0.35, img, 0.65, 0)
            for p in masks.to_polygons(dm):
                cv2.polylines(img, [np.round(np.asarray(p)).astype(np.int32)], True, (255, 0, 255), 1, cv2.LINE_AA)
        if cursor is not None:
            cv2.circle(img, cursor, self.brush, (255, 255, 255), 1, cv2.LINE_AA)
        state = "UNSAVED - press s" if self.dirty else ("saved gt" if self.source == "gt" else "draft (not gt yet)")
        lines = [f"frame {self.frame} ({self.idx + 1}/{len(self.frames)})   brush {self.brush}px   {state}",
                 "L-drag paint  R-drag erase  [ ] brush  n/p next/prev  s save  h overlay  Esc quit"]
        for i, t in enumerate(lines):
            y = 22 + 22 * i
            (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(img, (4, y - th - 5), (12 + tw, y + 5), (0, 0, 0), -1)
            colour = (0, 200, 255) if self.dirty and i == 0 else (255, 255, 255)
            cv2.putText(img, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
        return img


def edit(d: str | Path) -> None:
    ed = Editor(d)
    win = "flaketrack labels"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cursor: list = [None]

    def on_mouse(event, x, y, flags, param):
        cursor[0] = (x, y)
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            ed.stroke(x, y, paint=event == cv2.EVENT_LBUTTONDOWN, start=True)
        elif event == cv2.EVENT_MOUSEMOVE and flags & (cv2.EVENT_FLAG_LBUTTON | cv2.EVENT_FLAG_RBUTTON):
            ed.stroke(x, y, paint=bool(flags & cv2.EVENT_FLAG_LBUTTON))
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            ed.end_stroke()

    cv2.setMouseCallback(win, on_mouse)
    try:
        while True:
            cv2.imshow(win, ed.render(cursor[0]))
            k = cv2.waitKey(20) & 0xFF
            if k in (27, ord("q")):
                break
            if k == ord("s"):
                print("saved", ed.save())
            elif k == ord("n"):
                ed.load(ed.idx + 1)
            elif k == ord("p"):
                ed.load(ed.idx - 1)
            elif k == ord("["):
                ed.set_brush(-2)
            elif k == ord("]"):
                ed.set_brush(+2)
            elif k == ord("h"):
                ed.show = not ed.show
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cv2.destroyWindow(win)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="write frames + tracker drafts")
    e.add_argument("--run", required=True)
    e.add_argument("--video", required=True)
    e.add_argument("--every", type=int, default=10)
    e.add_argument("--out", required=True)
    ed = sub.add_parser("edit", help="fix drafts by hand; writes gt_<frame>.png")
    ed.add_argument("dir")
    args = ap.parse_args(argv)
    if args.cmd == "export":
        frames = export(args.run, args.video, args.every, args.out)
        print(f"exported {len(frames)} frames to {args.out} (drafts only; label with: "
              f"python -m flaketrack.eval.labels edit {args.out})")
    else:
        edit(args.dir)


if __name__ == "__main__":
    main()
