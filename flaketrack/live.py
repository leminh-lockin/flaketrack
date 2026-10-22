"""Live window: play a video (or a camera), click a flake, watch it tracked.

    python -m flaketrack live --video data/raw/recording2.avi [--out runs/live]
    python -m flaketrack live --camera 0 [--out runs/live]

Left click   select / switch to the flake under the cursor (on the frame shown)
Right click  stop tracking
Space        pause / resume (you can click while paused)
Esc or q     quit

Tracking is the same FlakeTracker that the batch command uses. A video file
is processed frame by frame, paced to its own fps when tracking is faster
than that. A camera always gives its newest frame, so the view never lags;
frames the tracker cannot keep up with are skipped.

LiveSession holds all state and is driven by plain calls (testable without a
window); run_live() only wires it to OpenCV's window and a frame source.
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from . import init_mask, masks
from .init_mask import InitError
from .preprocess import axis_scales, ensure_bgr_u8, processing_size, resize
from .track import FlakeTracker, Step, frame_row
from .video_io import CsvWriter, MasksJsonlWriter, STATUS_COLOURS, VideoReader

MAX_W, MAX_H = 1400, 900
HELP = "click: track flake   right-click: stop   space: pause   Esc: quit"


class LiveSession:
    """State of the live window. Coordinates passed in are display pixels."""

    def __init__(self, full_size: tuple[int, int], fps: float, cfg: dict, refiner: str | None = None):
        self.cfg = cfg
        self.full_size = full_size
        self.fps = fps
        W, H = full_size
        self.d = min(1.0, MAX_W / W, MAX_H / H)                      # full -> display
        self.disp_size = (max(1, round(W * self.d)), max(1, round(H * self.d)))
        self.proc_size = processing_size(W, H, cfg["process"]["max_side"])
        self.sxy = axis_scales(full_size, self.proc_size)            # full -> proc
        self.inv = (1.0 / self.sxy[0], 1.0 / self.sxy[1])
        self.refiner = refiner
        self.tracker: FlakeTracker | None = None
        self.step: Step | None = None
        self.message = ""
        self.paused = False
        self.index = -1
        self.proc: np.ndarray | None = None
        self.disp: np.ndarray | None = None
        self.loop_fps = 0.0
        self.selections: list[dict] = []
        self.sink = None   # optional (csv, jsonl) writers

    # ------------------------------------------------------------ frames
    def prepare(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        frame = ensure_bgr_u8(frame)
        return resize(frame, self.proc_size), resize(frame, self.disp_size)

    def feed(self, index: int, proc: np.ndarray, disp: np.ndarray) -> Step | None:
        """Show a new frame; track it if a flake is selected."""
        self.index, self.proc, self.disp = index, proc, disp
        self.step = self.tracker.step(proc) if self.tracker is not None else None
        self._record()
        return self.step

    # ------------------------------------------------------------ events
    def click(self, xd: float, yd: float) -> bool:
        """Select the flake under (xd, yd) on the frame currently shown."""
        if self.proc is None:
            return False
        x, y = xd / self.d, yd / self.d
        p = ((x + 0.5) * self.sxy[0] - 0.5, (y + 0.5) * self.sxy[1] - 0.5)
        try:
            mask, info = init_mask.from_point(self.proc, p, self.cfg)
        except InitError as e:
            self.message = str(e)
            return False
        if not mask.any():
            self.message = info.get("failure", "nothing found there")
            return False
        self.tracker = FlakeTracker(self.cfg, self.inv, self.refiner)
        self.step = self.tracker.start(self.proc, mask)
        area = masks.area(mask) * self.inv[0] * self.inv[1]
        self.selections.append({"frame": self.index, "point": [round(x, 1), round(y, 1)],
                                "area_px": round(area, 1)})
        self.message = f"tracking flake selected at frame {self.index} ({area:.0f} px)"
        self._record()
        return True

    def stop(self) -> None:
        self.tracker, self.step = None, None
        self.message = "stopped; click a flake to track"

    # ------------------------------------------------------------ output
    def _record(self) -> None:
        if self.sink is None or self.step is None:
            return
        csv_w, jsonl_w = self.sink
        st = self.step
        polys = [] if st.status == "LOST" else masks.to_polygons(st.mask, self.inv)
        csv_w.write(frame_row(self.index, self.fps, st.mask, self.sxy, st.confidence, st.status, st.angle_deg))
        jsonl_w.write(self.index, st.status, polys)

    # ------------------------------------------------------------ drawing
    def render(self) -> np.ndarray:
        img = self.disp.copy()
        st = self.step
        if st is not None:
            colour = STATUS_COLOURS[st.status]
            if st.status != "LOST":
                scale = (self.inv[0] * self.d, self.inv[1] * self.d)   # proc -> display
                for p in masks.to_polygons(st.mask, scale):
                    cv2.polylines(img, [np.round(np.asarray(p)).astype(np.int32)], True, colour, 2, cv2.LINE_AA)
            else:
                (tw, th), _ = cv2.getTextSize("LOST", cv2.FONT_HERSHEY_SIMPLEX, 2.0, 4)
                x0 = (img.shape[1] - tw) // 2
                cv2.rectangle(img, (x0 - 10, 60), (x0 + tw + 10, 70 + th + 10), (0, 0, 0), -1)
                cv2.putText(img, "LOST", (x0, 70 + th), cv2.FONT_HERSHEY_SIMPLEX, 2.0, colour, 4, cv2.LINE_AA)
        status = st.status if st is not None else "no flake selected"
        conf = f"  conf {st.confidence:.2f}" if st is not None else ""
        lines = [f"frame {self.index}   {status}{conf}   {self.loop_fps:.1f} fps" + ("   PAUSED" if self.paused else ""),
                 HELP]
        if self.message:
            lines.append(self.message)
        for i, t in enumerate(lines):
            y = 22 + 22 * i
            (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(img, (4, y - th - 5), (12 + tw, y + 5), (0, 0, 0), -1)
            colour = STATUS_COLOURS.get(st.status, (255, 255, 255)) if (st is not None and i == 0) else (255, 255, 255)
            cv2.putText(img, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
        return img


# ---------------------------------------------------------------- sources

class CameraSource:
    """Newest-frame camera reader: a thread grabs continuously and keeps only
    the latest frame, so processing never falls behind the live image."""

    def __init__(self, index: int):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {index} (vendor SDK cameras need an adapter)")
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError(f"camera {index} returned no frame")
        self.size = (frame.shape[1], frame.shape[0])
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 else 30.0
        self.latest, self.count = frame, 0
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._grab, daemon=True)
        self.thread.start()

    def _grab(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.latest, self.count = frame, self.count + 1

    def read(self) -> tuple[int, np.ndarray]:
        with self.lock:
            return self.count, self.latest

    def close(self) -> None:
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()


# ---------------------------------------------------------------- window

def run_live(cfg: dict, video: str | None = None, camera: int | None = None,
             out: str | None = None, refiner: str | None = None) -> dict:
    """Open the live window; returns a small summary (also saved with --out)."""
    with ExitStack() as stack:
        if camera is not None:
            src = CameraSource(camera)
            stack.callback(src.close)
            sess = LiveSession(src.size, src.fps, cfg, refiner)
            frames = None
        else:
            probe = VideoReader(video)
            sess = LiveSession((probe.width, probe.height), probe.fps, cfg, refiner)
            # Downscaling runs in the decode thread (see VideoReader).
            frames = iter(VideoReader(video, cfg["track"]["prefetch_frames"], derive=sess.prepare))
        fps = sess.fps
        if out:
            o = Path(out)
            o.mkdir(parents=True, exist_ok=True)
            oc = cfg["output"]
            sess.sink = (stack.enter_context(CsvWriter(o / oc["csv_name"])),
                         stack.enter_context(MasksJsonlWriter(o / oc["masks_name"], oc["polygon_decimals"])))

        win = "flaketrack live"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        stack.callback(cv2.destroyWindow, win)
        clicks: list = []

        def on_mouse(event, x, y, flags, param):
            if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
                clicks.append((event, x, y))

        cv2.setMouseCallback(win, on_mouse)
        period = 1.0 / fps
        last_t = time.perf_counter()
        ended = False
        while True:
            t0 = time.perf_counter()
            if not sess.paused and not ended:
                if frames is not None:
                    try:
                        i, (proc, disp) = next(frames)
                    except StopIteration:
                        ended, sess.paused = True, True
                        sess.message = "end of video"
                    else:
                        sess.feed(i, proc, disp)
                else:
                    i, frame = src.read()
                    proc, disp = sess.prepare(frame)
                    sess.feed(i, proc, disp)
                now = time.perf_counter()
                sess.loop_fps = 0.9 * sess.loop_fps + 0.1 / max(now - last_t, 1e-6) if sess.loop_fps else 1 / max(now - last_t, 1e-6)
                last_t = now
            while clicks:
                ev, x, y = clicks.pop(0)
                if ev == cv2.EVENT_LBUTTONDOWN:
                    sess.click(x, y)
                else:
                    sess.stop()
            if sess.disp is not None:
                cv2.imshow(win, sess.render())
            # Pace a file to its own fps (real time) when tracking is faster.
            wait = max(1, int(1000 * (period - (time.perf_counter() - t0)))) if frames is not None and not sess.paused else 15
            k = cv2.waitKey(wait) & 0xFF
            if k in (27, ord("q")):
                break
            if k == ord(" ") and not ended:
                sess.paused = not sess.paused
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if sess.paused:
                last_t = time.perf_counter()

        summary = {"source": f"camera {camera}" if camera is not None else str(video),
                   "frames_seen": sess.index + 1, "selections": sess.selections}
        if out:
            with open(Path(out) / "live_summary.json", "w") as f:
                json.dump(summary, f, indent=2)
        return summary
