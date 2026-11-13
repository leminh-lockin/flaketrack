"""Live window: play a video (or a camera), click a flake, watch it tracked.

    python -m flaketrack live --video data/raw/recording2.avi [--out runs/live]
    python -m flaketrack live --camera 0 [--out runs/live]
    python -m flaketrack live --video V.mp4 --contact-mode touchdown   # zoomed-out Stacking App view

Left click   select / switch to the flake under the cursor (on the frame shown)
Shift+click  add the clicked region to the tracked flake (other side of the stamp edge)
p            draw the outline by hand: click its corners, Enter to finish,
             Backspace to undo, Esc or p to cancel (pauses while drawing)
Right click  stop tracking
Space        pause / resume (you can click while paused)
c            show / hide the stamp contact front (cyan; on by default)
o            contact line around the tracked flake / across it
h            show / hide the list of keys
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

from . import hud, init_mask, masks
from .contact_overlay import ContactOverlay
from .init_mask import InitError
from .preprocess import axis_scales, ensure_bgr_u8, processing_size, resize
from .track import FlakeTracker, Step, frame_row
from .video_io import CsvWriter, MasksJsonlWriter, STATUS_COLOURS, VideoReader

MAX_W, MAX_H = 1400, 900
HELP_ROWS = [("Click", "track a flake"), ("Shift+click", "add another part"), ("P", "draw outline by corners"),
             ("Right-click", "stop tracking"), ("Space", "pause / play"), ("C", "contact overlay on / off"),
             ("O", "contact line over flake"), ("H", "hide this help"), ("Esc", "quit")]
POLY_HELP = "Drawing outline: click corners, Enter = done, Backspace = undo, Esc = cancel"
MESSAGE_S = 4.0     # how long a message stays on screen (video time)
POLY_COLOUR = (255, 0, 255)


# Largest gap shift+click will bridge, processing px (960 px wide frame). The
# stamp's fringe band beside the contact edge is ~40 px wide there; parts
# further apart are almost certainly two different flakes (a 260911161447
# session joined a flake 230 px away into one 200k px outline).
JOIN_MAX_GAP_PX = 50
FRINGE_BAND_DISP_PX = 60     # clicks this close outside the contact edge land in the fringes


def part_gap(current: np.ndarray, part: np.ndarray) -> float:
    """Shortest distance between two masks, px (0 if they touch/overlap)."""
    if (current & part).any():
        return 0.0
    dist = cv2.distanceTransform((~current).astype(np.uint8), cv2.DIST_L2, 3)
    return float(dist[part].min())


def join_parts(current: np.ndarray, part: np.ndarray) -> tuple[np.ndarray, str]:
    """Union of two selections; disjoint parts are joined by their convex hull."""
    union = current | part
    n, _ = cv2.connectedComponents(union.astype(np.uint8), connectivity=8)
    if n <= 2:
        return union, ""
    pts = cv2.findNonZero(union.astype(np.uint8))
    hull = np.zeros(union.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    return union | hull.astype(bool), " (joined across the gap)"


class LiveSession:
    """State of the live window. Coordinates passed in are display pixels."""

    def __init__(self, full_size: tuple[int, int], fps: float, cfg: dict, refiner: str | None = None,
                 contact_threaded: bool = True, contact_on: bool = False, contact_over_flake: bool = False,
                 contact_mode: str = "stamp"):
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
        self.poly: list[tuple[float, float]] | None = None   # outline being drawn (display px)
        self.show_help = False
        self._msg_seen, self._msg_index = "", 0
        self._paused_before_poly = False
        self.sink = None   # optional (csv, jsonl) writers
        # Stamp contact front, off until toggled; runs beside the flake tracker.
        self.contact = ContactOverlay(fps, 1.0 / self.d, threaded=contact_threaded, mode=contact_mode)
        self.contact.over_flake = contact_over_flake
        if contact_on:
            self.contact.set_enabled(True)

    # ------------------------------------------------------------ frames
    def prepare(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        frame = ensure_bgr_u8(frame)
        return resize(frame, self.proc_size), resize(frame, self.disp_size)

    def feed(self, index: int, proc: np.ndarray, disp: np.ndarray) -> Step | None:
        """Show a new frame; track it if a flake is selected."""
        self.index, self.proc, self.disp = index, proc, disp
        self.contact.submit(index, disp)
        self.step = self.tracker.step(proc) if self.tracker is not None else None
        self._record()
        return self.step

    # ------------------------------------------------------------ events
    def click(self, xd: float, yd: float, add: bool = False) -> bool:
        """Select the flake under (xd, yd) on the frame currently shown.

        add=True (shift+click) adds the clicked region to the flake being
        tracked: a flake straddling the stamp's contact edge has a different
        colour on each side and fringes across the middle, so one click only
        finds one side. If the parts do not touch, they are joined by their
        convex hull (bridging the fringe band; exact for convex flakes).
        A part more than JOIN_MAX_GAP_PX away is refused: a different flake.
        """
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
        joined = None
        if add:
            if self.step is None or self.step.status == "LOST" or not self.step.mask.any():
                self.message = "Shift+click adds to a tracked flake: click the flake first"
                return False
            gap = part_gap(self.step.mask, mask)
            if gap > JOIN_MAX_GAP_PX:
                self.message = (f"Not added: {gap * self.inv[0]:.0f} px away, probably a different flake")
                return False
            mask, joined = join_parts(self.step.mask, mask)
        self.tracker = FlakeTracker(self.cfg, self.inv, self.refiner)
        self.step = self.tracker.start(self.proc, mask)
        area = masks.area(mask) * self.inv[0] * self.inv[1]
        self.selections.append({"frame": self.index, "point": [round(x, 1), round(y, 1)],
                                "area_px": round(area, 1)})
        self.message = (f"Part added{joined}, flake now {area:,.0f} px" if joined is not None
                        else f"Flake selected, {area:,.0f} px")
        if self._in_fringe_band(xd, yd):
            self.message += " - in the fringes: if the outline is wrong, press P and click the corners"
        self._record()
        return True

    def _in_fringe_band(self, xd: float, yd: float) -> bool:
        """Is (xd, yd) just outside the contact outline, among the fringes?"""
        latest = self.contact.latest if self.contact.enabled else None
        if not latest or latest[1] is None:
            return False
        poly = (latest[1].info or {}).get("boundary")
        if not poly:
            return False
        # Against the convex hull: a flake inside the contact cuts a notch
        # into the outline, and a click on it is not a click in the fringes.
        hull = cv2.convexHull(np.asarray(poly, np.float32).reshape(-1, 1, 2))
        d = cv2.pointPolygonTest(hull, (float(xd), float(yd)), True)
        return -FRINGE_BAND_DISP_PX < d < 0

    # ------------------------------------------------------------ drawn outline
    def start_outline(self) -> None:
        """Polygon mode: the flake's corners are clicked by hand. Under the
        stamp a click-based selection follows colour and stops at (or runs
        along) the fringes; a drawn outline does not depend on colour at all,
        and is trusted as the flake's exact shape from the first frame."""
        self.poly = []
        self._paused_before_poly = self.paused
        self.paused = True
        self.message = POLY_HELP

    def cancel_outline(self) -> None:
        self.poly = None
        self.paused = self._paused_before_poly
        self.message = "Outline cancelled"

    def undo_point(self) -> None:
        if self.poly:
            self.poly.pop()

    def finish_outline(self) -> bool:
        if self.poly is None or self.proc is None:
            return False
        if len(self.poly) < 3:
            self.message = "outline needs at least 3 corners  |  " + POLY_HELP
            return False
        pts = np.array([((x / self.d + 0.5) * self.sxy[0] - 0.5, (y / self.d + 0.5) * self.sxy[1] - 0.5)
                        for x, y in self.poly], np.float32)
        m = np.zeros(self.proc.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
        mask = m.astype(bool)
        if masks.area(mask) < 4:
            self.message = "outline too small  |  " + POLY_HELP
            return False
        self.tracker = FlakeTracker(self.cfg, self.inv, self.refiner)
        self.step = self.tracker.start(self.proc, mask, trusted=True)
        area = masks.area(mask) * self.inv[0] * self.inv[1]
        self.selections.append({"frame": self.index, "outline": [[round(x / self.d, 1), round(y / self.d, 1)]
                                                                  for x, y in self.poly],
                                "area_px": round(area, 1)})
        self.poly = None
        self.paused = self._paused_before_poly
        self.message = f"Outline set, {area:,.0f} px (Space to play)"
        self._record()
        return True

    def toggle_contact_over_flake(self) -> bool:
        """Contact line around the tracked flake (as measured) or across it."""
        on = self.contact.over_flake = not self.contact.over_flake
        self.message = "Contact line across the flake" if on else "Contact line around the flake"
        return on

    def stop(self) -> None:
        self.tracker, self.step = None, None
        self.message = "Tracking stopped"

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
        flake_polys = []
        if st is not None:
            colour = STATUS_COLOURS[st.status]
            if st.status != "LOST":
                scale = (self.inv[0] * self.d, self.inv[1] * self.d)   # proc -> display
                flake_polys = masks.to_polygons(st.mask, scale)
                for p in flake_polys:
                    cv2.polylines(img, [np.round(np.asarray(p)).astype(np.int32)], True, colour, 2, cv2.LINE_AA)
        contact_line = self.contact.draw(img, self.index, cover=flake_polys)   # on top of the flake
        if self.poly is not None:
            pts = np.round(np.asarray(self.poly, np.float32)).astype(np.int32)
            if len(pts) > 1:
                cv2.polylines(img, [pts], False, POLY_COLOUR, 2, cv2.LINE_AA)
            for q in pts:
                cv2.circle(img, (int(q[0]), int(q[1])), 4, POLY_COLOUR, -1, cv2.LINE_AA)
        # --- text: one panel top left, help bottom right, message bottom left
        if st is None:
            flake, fcol = "none selected (click a flake)", hud.LABEL
        elif st.held:
            # Not a failure: the stamp changes how the flake looks, so the
            # outline is the selected shape moved with the substrate.
            flake, fcol = "holding shape", STATUS_COLOURS["LOW"]
        else:
            flake = st.status if st.status == "LOST" else f"{st.status}   conf {st.confidence:.2f}"
            fcol = STATUS_COLOURS[st.status]
        rows = [("Flake", flake, fcol)]
        if contact_line:
            v = contact_line.split(":", 1)[1].strip().replace("  front ", "   edge ")
            rows.append(("Contact", v, hud.VALUE))
        t = self.index / self.fps if self.fps else 0.0
        rows.append(("Time", f"{t:.1f} s   frame {self.index}   {self.loop_fps:.0f} fps"
                     + ("   PAUSED" if self.paused else ""), hud.LABEL))
        hud.panel(img, 10, 10, rows)
        H, W = img.shape[:2]
        if self.show_help:
            hud.panel(img, W - 10, H - 10, [(k, v, hud.VALUE) for k, v in HELP_ROWS], anchor="br")
        else:
            hud.panel(img, W - 10, H - 10, [("", "H  help", hud.LABEL)], anchor="br")
        if self.message != self._msg_seen:
            self._msg_seen, self._msg_index = self.message, self.index
        msg = POLY_HELP if self.poly is not None else self.message
        if msg and (self.poly is not None or self.index - self._msg_index <= MESSAGE_S * self.fps):
            hud.panel(img, 10, H - 10, [("", msg, hud.VALUE)], anchor="bl")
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
             out: str | None = None, refiner: str | None = None,
             contact: bool = True, start_s: float = 0.0, contact_over_flake: bool = False,
             contact_mode: str = "stamp") -> dict:
    """Open the live window; returns a small summary (also saved with --out)."""
    with ExitStack() as stack:
        if camera is not None:
            src = CameraSource(camera)
            stack.callback(src.close)
            sess = LiveSession(src.size, src.fps, cfg, refiner, contact_on=contact,
                               contact_over_flake=contact_over_flake, contact_mode=contact_mode)
            stack.callback(sess.contact.close)
            frames = None
        else:
            probe = VideoReader(video)
            if start_s and probe.frame_count > 0 and start_s * probe.fps >= probe.frame_count:
                raise SystemExit(f"--start {start_s:g} s is past the end of {Path(video).name} "
                                 f"({probe.frame_count / probe.fps:.1f} s long)")
            sess = LiveSession((probe.width, probe.height), probe.fps, cfg, refiner, contact_on=contact,
                               contact_over_flake=contact_over_flake, contact_mode=contact_mode)
            stack.callback(sess.contact.close)
            # Downscaling runs in the decode thread (see VideoReader).
            frames = iter(VideoReader(video, cfg["track"]["prefetch_frames"], derive=sess.prepare,
                                      start_frame=round(start_s * probe.fps)))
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
                clicks.append((event, x, y, bool(flags & cv2.EVENT_FLAG_SHIFTKEY)))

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
                ev, x, y, shift = clicks.pop(0)
                if sess.poly is not None:
                    if ev == cv2.EVENT_LBUTTONDOWN:
                        sess.poly.append((float(x), float(y)))
                    else:
                        sess.finish_outline()          # right-click also finishes
                elif ev == cv2.EVENT_LBUTTONDOWN:
                    sess.click(x, y, add=shift)
                else:
                    sess.stop()
            if sess.disp is not None:
                cv2.imshow(win, sess.render())
            # Pace a file to its own fps (real time) when tracking is faster.
            wait = max(1, int(1000 * (period - (time.perf_counter() - t0)))) if frames is not None and not sess.paused else 15
            k = cv2.waitKey(wait) & 0xFF
            if sess.poly is not None:                  # outline mode owns the keys
                if k in (13, 10):
                    sess.finish_outline()
                elif k in (8, 127):
                    sess.undo_point()
                elif k in (27, ord("p")):
                    sess.cancel_outline()
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
                continue
            if k in (27, ord("q")):
                break
            if k == ord("p") and sess.proc is not None:
                sess.start_outline()
            if k == ord("h"):
                sess.show_help = not sess.show_help
            if k == ord(" ") and not ended:
                sess.paused = not sess.paused
            if k == ord("c"):
                on = sess.contact.toggle()
                sess.message = "Contact overlay on" if on else "Contact overlay off"
            if k == ord("o"):
                sess.toggle_contact_over_flake()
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
