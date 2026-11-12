"""Frame reading, overlay video writing, CSV and masks.jsonl output."""

from __future__ import annotations

import csv
import json
import queue
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .preprocess import ensure_bgr_u8

CSV_COLUMNS = ["frame", "time_s", "cx", "cy", "area_px", "angle_deg",
               "bbox_x", "bbox_y", "bbox_w", "bbox_h", "confidence", "status"]

STATUS_COLOURS = {"OK": (0, 255, 0), "LOW": (0, 255, 255), "LOST": (0, 0, 255)}  # BGR


class VideoReader:
    """Iterates (index, BGR frame). Decoding runs in a background thread:
    MJPG decode of 5440x3648 frames takes ~35 ms, which would otherwise add
    directly to per-frame processing time.

    `derive(frame)`, if given, also runs in that thread and its result is
    yielded instead of the frame: the per-frame downscales of a 5440x3648
    frame cost ~30 ms and overlap with tracking there (OpenCV releases the GIL).
    """

    def __init__(self, path: str | Path, prefetch: int = 4, derive=None, start_frame: int = 0):
        self.path = Path(path)
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video {self.path}")
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        self.fps_known = fps > 0
        self.fps = fps if fps > 0 else 30.0
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # header value; may be wrong
        cap.release()
        self.prefetch = max(1, prefetch)
        self.derive = derive
        # Yielded indices stay source-frame numbers when starting mid-video.
        self.start_frame = max(0, int(start_frame))

    def __iter__(self) -> Iterator[tuple[int, object]]:
        q: queue.Queue = queue.Queue(maxsize=self.prefetch)
        stop = threading.Event()

        def worker() -> None:
            cap = cv2.VideoCapture(str(self.path))
            if self.start_frame:
                cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
            try:
                while not stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frame = ensure_bgr_u8(frame)
                    q.put(self.derive(frame) if self.derive else frame)
            except Exception as e:  # surface in the consumer, not as a silent early end
                q.put(e)
            finally:
                cap.release()
                q.put(None)

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        i = self.start_frame
        try:
            while (item := q.get()) is not None:
                if isinstance(item, Exception):
                    raise item
                yield i, item
                i += 1
        finally:
            # Consumer stopped early (e.g. --max-frames): unblock and end the worker.
            stop.set()
            while t.is_alive():
                try:
                    q.get(timeout=0.1)
                except queue.Empty:
                    pass


def even_video_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Output (w, h): longest side <= max_side (0 = no limit), both even.

    yuv420p H.264 needs even sizes and mp4v silently truncates odd ones, so
    the size is chosen even up front; nothing is dropped later by a codec.
    """
    s = min(1.0, max_side / max(width, height)) if max_side else 1.0
    w = max(2, int(round(width * s)) // 2 * 2)
    h = max(2, int(round(height * s)) // 2 * 2)
    return w, h


class VideoFileWriter:
    """Plain video file: even size, mp4v while writing, H.264 on close.

    OpenCV writes mp4v; on close, if ffmpeg exists (and `transcode` is set),
    the file is re-encoded to H.264 yuv420p with faststart so it plays in
    browsers and on Windows. As a context manager, an exception removes the
    partial file instead of finishing it.
    """

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int],
                 max_side: int = 0, transcode: bool = True, crf: int = 20):
        self.path = Path(path)
        self.transcode, self.crf = transcode, crf
        self.encoder: str | None = None
        w, h = size
        self.size = even_video_size(w, h, max_side)
        # Per-axis: rounding to even sizes makes sx and sy differ slightly.
        self.scale = (self.size[0] / w, self.size[1] / h)
        self.tmp = self.path.with_name(self.path.stem + ".mp4v.mp4")
        self.writer = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, self.size)
        if not self.writer.isOpened():
            self.writer.release()
            raise RuntimeError(f"cannot open video writer for {self.tmp}")

    def __enter__(self) -> "VideoFileWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()

    def fit(self, frame: np.ndarray) -> np.ndarray:
        """BGR uint8 copy of `frame` at the output size."""
        frame = ensure_bgr_u8(frame)
        if (frame.shape[1], frame.shape[0]) != self.size:
            return cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        return frame.copy()

    def write(self, frame: np.ndarray) -> None:
        """`frame` must already be at self.size (use fit())."""
        self.writer.write(frame)

    def close(self) -> str:
        """Finish the file; returns (and stores) the encoder of the final video."""
        self.writer.release()
        self.encoder = "mp4v"
        if self.transcode and shutil.which("ffmpeg"):
            cmd = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(self.tmp),
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", str(self.crf),
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)]
            # stdin=DEVNULL: ffmpeg otherwise reads the parent's stdin and
            # swallows the rest of a shell loop's input.
            if subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode == 0:
                self.tmp.unlink()
                self.encoder = "h264"
                return self.encoder
        self.tmp.replace(self.path)
        return self.encoder

    def abort(self) -> None:
        self.writer.release()
        self.tmp.unlink(missing_ok=True)


class OverlayWriter(VideoFileWriter):
    """Writes frames with the outline, frame number and status drawn on."""

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int], cfg: dict):
        oc = cfg["output"]
        # Encoding 5440x3648 frames costs ~200 ms each (mp4v + transcode), far
        # over the 5 fps budget, so the overlay video may be smaller than the
        # input. CSV / masks.jsonl stay in full-res coordinates regardless.
        super().__init__(path, fps, size, oc["video_max_side"], oc["transcode_h264"], oc["crf"])
        longest = max(self.size)
        self.thickness = max(1, round(oc["line_px_per_1000"] * longest / 1000))
        self.font_scale = max(0.5, longest / 1400)
        self.font_thick = max(1, round(longest / 700))

    def write(self, frame: np.ndarray, polygons: list, status: str, index: int) -> None:
        """`polygons` are full resolution; `frame` is full resolution or
        already at self.size (then it is not resized again)."""
        out = self.fit(frame)
        colour = STATUS_COLOURS[status]
        if polygons:
            sxy = np.array(self.scale)
            pts = [np.round((np.asarray(p) + 0.5) * sxy - 0.5).astype(np.int32) for p in polygons]
            cv2.polylines(out, pts, True, colour, self.thickness, cv2.LINE_AA)
        self._label(out, f"#{index}  {status}", colour, (0, 0))
        if status == "LOST":
            self._label(out, "LOST", colour, None, scale=3.0)
        super().write(out)

    def _label(self, img, text, colour, corner, scale: float = 1.0) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs, th = self.font_scale * scale, max(1, round(self.font_thick * scale))
        (tw, tht), base = cv2.getTextSize(text, font, fs, th)
        pad = max(4, tht // 3)
        if corner is None:  # centred near the top
            x0, y0 = (img.shape[1] - tw) // 2 - pad, tht
        else:
            x0, y0 = corner
        cv2.rectangle(img, (x0, y0), (x0 + tw + 2 * pad, y0 + tht + base + 2 * pad), (0, 0, 0), -1)
        cv2.putText(img, text, (x0 + pad, y0 + pad + tht), font, fs, colour, th, cv2.LINE_AA)


class CsvWriter:
    def __init__(self, path: str | Path):
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(CSV_COLUMNS)

    def __enter__(self) -> "CsvWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def write(self, row: dict) -> None:
        self.w.writerow(["" if row.get(c) is None else row[c] for c in CSV_COLUMNS])

    def close(self) -> None:
        self.f.close()


class MasksJsonlWriter:
    def __init__(self, path: str | Path, decimals: int = 1):
        self.f = open(path, "w")
        self.decimals = decimals

    def __enter__(self) -> "MasksJsonlWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def write(self, index: int, status: str, polygons: list) -> None:
        d = self.decimals
        polys = [[[round(x, d), round(y, d)] for x, y in p] for p in polygons]
        self.f.write(json.dumps({"frame": index, "status": status, "polygons": polys}) + "\n")

    def close(self) -> None:
        self.f.close()
