"""Stamp contact front on the live view (on by default; toggle with "c").

Besides the outline, a status box shows CONTACT / NO CONTACT, and a banner
announces when contact starts or stops being detected. The state needs
`hold_s` of consistent evidence to change, and "uncertain" readings never
change it, so a flickering outline does not make the banner flicker.
"Contact no longer detected" is deliberately not called lift-off: losing
the outline (off-field, ambiguous front) is not proof the stamp lifted.

Runs the stamp tracker (src/trackers/stamp.py) on the newest display frame
in its own thread, so flake tracking never waits for it. A single-slot
mailbox holds the next frame; if the overlay is slower than the video it
skips frames instead of falling behind, and the HUD shows how old the
drawn contour is.

The display frame is used as input: for our 3072x2048 videos it is about
1350 px wide, already larger than the stamp tracker's 768 px processing
width, so nothing is lost. Areas and velocities are converted back to
full-resolution pixels for the HUD.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np

CONTACT_COLOUR = (255, 255, 0)      # cyan: distinct from the OK/LOW/LOST flake colours
NONE_COLOUR = (160, 160, 160)
BANNER_S = 3.0                       # how long a start/stop banner stays up
BRIDGE_PX = 15                       # display px: widest seam closed between flake and contact edge


def bridge_over(poly, cover, shape: tuple[int, int]) -> tuple[np.ndarray, int]:
    """Contact outline drawn across the tracked flake instead of around it.

    The stamp tracker finds the flake's own edge, so the contact outline
    makes a notch around a flake that sits on the front. Fill the part of
    the flake inside the contact's convex hull and close the thin seam
    between them, near the flake only, so the rest of the outline is
    untouched. The morphology runs in a box around the flake (a whole-frame
    pass cost ~11 ms per displayed frame).

    Returns (outline in display px, display px added). The outline is the
    original and 0 is added if the flake does not touch the contact.
    """
    H, W = shape
    pts = np.asarray(poly, np.int32).reshape(-1, 2)
    flake_pts = [np.round(np.asarray(c, np.float64)).astype(np.int32).reshape(-1, 2) for c in cover]
    flake_pts = [c for c in flake_pts if len(c) >= 3]
    if len(pts) < 3 or not flake_pts:
        return pts, 0
    allf = np.concatenate(flake_pts)
    m = 2 * BRIDGE_PX + 1
    x0, y0 = np.maximum(allf.min(0) - m, 0)
    x1, y1 = np.minimum(allf.max(0) + m + 1, [W, H])
    if x1 <= x0 or y1 <= y0:
        return pts, 0
    off = np.array([x0, y0], np.int32)
    shape_roi = (int(y1 - y0), int(x1 - x0))

    def fill(polys):
        mask = np.zeros(shape_roi, np.uint8)
        cv2.fillPoly(mask, [p - off for p in polys], 255)
        return mask

    contact, flake = fill([pts]), fill(flake_pts)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (m, m))
    near = cv2.dilate(flake, k)
    if not cv2.countNonZero(near & contact):
        return pts, 0
    hull = fill([cv2.convexHull(pts).reshape(-1, 2)])
    merged = cv2.morphologyEx(contact | (flake & hull), cv2.MORPH_CLOSE, k)
    added = merged & near & hull & ~contact
    n_added = cv2.countNonZero(added)
    if not n_added:
        return pts, 0
    full = np.zeros((H, W), np.uint8)
    cv2.fillPoly(full, [pts], 255)
    full[y0:y1, x0:x1] |= added
    cs, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return pts, 0
    return max(cs, key=cv2.contourArea).reshape(-1, 2), n_added


class ContactOverlay:
    def __init__(self, fps: float, disp_to_full: float, threaded: bool = True, hold_s: float = 1.0,
                 unclear_after_s: float = 3.0, mode: str = "stamp"):
        # "stamp": ring-based contact front (src/trackers/stamp.py), close-up view.
        # "touchdown": brightness-based, zoomed-out Stacking App view of the
        # whole dome (src/trackers/touchdown.py), where rings are not resolved.
        if mode not in ("stamp", "touchdown"):
            raise ValueError(f"unknown contact mode {mode!r}")
        self.mode = mode
        self.fps = fps
        self.k = disp_to_full                # display px -> full-res px
        self.threaded = threaded
        self.enabled = False
        self.over_flake = False              # draw the line across the tracked flake ("o")
        self.latest: tuple[int, object] | None = None   # (frame index, TrackResult | None)
        self.processed = self.skipped = 0
        self._tracker = None
        self._first: int | None = None
        self._cond = threading.Condition()
        self._slot: tuple[int, np.ndarray] | None = None
        self._thread: threading.Thread | None = None
        self._closing = False
        self.error = None
        self.status = "no_contact_observed"
        self._gen = 0                        # bumped on every toggle; stale work is discarded
        self.hold_s = hold_s
        self.unclear_after_s = unclear_after_s
        self._reset_state()

    def _reset_state(self) -> None:
        self.contact_state = "unknown"       # unknown / contact / none / unclear
        # ("start" | "present" | "stop", source frame index). "present" = contact
        # was already there when tracking began, so its true start is unknown.
        self.events: list[tuple[str, int]] = []
        self._present_since: int | None = None
        self._absent_since: int | None = None
        self._uncertain_since: int | None = None
        self._was_contact = False

    def _update_state(self, index: int, present: bool, uncertain: bool) -> None:
        """Hysteresis on the readings; called with the lock held.

        A state change needs hold_s of consistent readings. Brief "uncertain"
        readings leave the state alone; uncertainty lasting unclear_after_s
        turns it into "unclear" rather than pretending to know.
        """
        hold = self.hold_s * self.fps
        if uncertain:
            self._present_since = self._absent_since = None
            if self._uncertain_since is None:
                self._uncertain_since = index
            if self.contact_state != "unclear" and \
                    index - self._uncertain_since >= self.unclear_after_s * self.fps:
                self.contact_state = "unclear"
            return
        self._uncertain_since = None
        if present:
            self._absent_since = None
            if self._present_since is None:
                self._present_since = index
            if self.contact_state != "contact" and index - self._present_since >= hold:
                # From "unknown" we never saw it absent: it was already there.
                kind = "present" if self.contact_state == "unknown" else "start"
                if not (self.contact_state == "unclear" and self._was_contact):
                    self.events.append((kind, self._present_since))
                self.contact_state = "contact"
                self._was_contact = True
        else:
            self._present_since = None
            if self._absent_since is None:
                self._absent_since = index
            if self.contact_state != "none" and index - self._absent_since >= hold:
                if self._was_contact:
                    self.events.append(("stop", self._absent_since))
                self.contact_state = "none"
                self._was_contact = False

    # ------------------------------------------------------------ control
    def toggle(self) -> bool:
        self.set_enabled(not self.enabled)
        return self.enabled

    def set_enabled(self, on: bool) -> None:
        with self._cond:
            self.enabled = on
            self.error = None
            self._gen += 1
            # Off means off: forget the contact so re-enabling re-acquires it
            # rather than gating against a region from minutes ago.
            self._tracker, self._first, self._slot, self.latest = None, None, None, None
            self._reset_state()
        if on and self.threaded and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="contact-overlay", daemon=True)
            self._thread.start()

    def close(self) -> None:
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2)

    # ------------------------------------------------------------ frames
    def submit(self, index: int, disp: np.ndarray) -> None:
        if not self.enabled:
            return
        if not self.threaded:
            self._process(index, disp)
            return
        with self._cond:
            if self._slot is not None:
                self.skipped += 1
            self._slot = (index, disp)
            self._cond.notify_all()

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._slot is None and not self._closing:
                    self._cond.wait()
                if self._closing:
                    return
                index, disp = self._slot
                self._slot = None
            try:
                self._process(index, disp)
            except Exception as exc:
                with self._cond:
                    self.error = f"{type(exc).__name__}: {exc}"
                    self.latest = None
                    self._tracker, self._first = None, None

    def _process(self, index: int, disp: np.ndarray) -> None:
        from src.trackers import get_tracker   # lazy: only when the overlay is used

        with self._cond:
            gen, tr, first = self._gen, self._tracker, self._first
        if tr is None:
            tr = get_tracker(self.mode, fps=self.fps)
            tr.init(disp, None)
            res, first = tr.init_result, index
        else:
            res = tr.step(disp, index - first)
        with self._cond:
            if not self.enabled or gen != self._gen:   # toggled meanwhile: discard
                return
            self._tracker, self._first = tr, first
            self.latest = (index, res)
            self.status = tr.status
            self._update_state(index, res is not None, tr.status == "uncertain")
            self.error = None
            self.processed += 1

    # ------------------------------------------------------------ drawing
    def _draw_status(self, img: np.ndarray, current_index: int) -> None:
        """Status chip (top right) and a start/stop notice (bottom centre)."""
        from . import hud
        W = img.shape[1]
        if self.contact_state == "contact":
            txt, col = "Contact", CONTACT_COLOUR
        elif self.contact_state == "none":
            txt, col = "No contact", NONE_COLOUR
        elif self.contact_state == "unclear":
            txt, col = "Contact unclear", (0, 200, 255)
        else:
            txt, col = "Checking contact", NONE_COLOUR
        hud.chip(img, W - 10, 10, txt, col, anchor="tr")
        if not self.events:
            return
        kind, at = self.events[-1]
        if current_index - at > BANNER_S * self.fps + self.hold_s * self.fps:
            return
        t = at / self.fps
        if self.mode == "touchdown":
            # The bright patch shrinking away is what lift-off looks like in
            # this view, so here (unlike the ring tracker) it is named so.
            msg = {"start": f"Touchdown at {t:.1f} s",
                   "present": f"Already touched down (seen from {t:.1f} s)",
                   "stop": f"Lift-off at {t:.1f} s"}[kind]
        else:
            msg = {"start": f"Contact started at {t:.1f} s",
                   "present": f"Contact already present (seen from {t:.1f} s)",
                   "stop": f"Contact no longer detected at {t:.1f} s"}[kind]
        hud.banner(img, msg, (0, 165, 255) if kind == "stop" else CONTACT_COLOUR)

    def draw(self, img: np.ndarray, current_index: int, cover=None) -> str | None:
        """Draw the latest contour on the display image; return a HUD line.

        cover: the tracked flake's outline(s) in display px; with over_flake
        on, the contact line runs across it (bridge_over) and the area
        includes the bridged part ("incl. flake"). The velocity and anything
        saved to disk are the tracker's own.
        """
        if not self.enabled:
            return None
        self._draw_status(img, current_index)
        if self.error is not None:
            return "contact: processing error"
        latest = self.latest
        if latest is None:
            return "contact: starting..."
        index, res = latest
        age = current_index - index
        stale = f"  ({age} frames old)" if age > max(1, self.fps * 0.5) else ""
        if stale:
            return "contact: stale measurement" + stale
        if res is None:
            return ("contact: uncertain" if self.status == "uncertain" else "contact: none detected")
        info = res.info or {}
        poly = info.get("boundary")
        added = 0
        if poly:
            pts = np.asarray(poly, np.int32)
            if self.over_flake and cover:
                pts, added = bridge_over(pts, cover, img.shape[:2])
            cv2.polylines(img, [pts], True, CONTACT_COLOUR, 2, cv2.LINE_AA)
        # The fitted ellipse (info["ellipse"]) is not drawn: it is fitted to
        # the ring-facing arc only, for the velocity estimate, and often
        # does not match the visible region, which reads as a second outline.
        # With the line across the flake, the area includes the bridged part
        # so the number matches what is drawn (display px -> full res).
        area = (info.get("contact_area_px", 0.0) + added) * self.k * self.k
        v = info.get("front_velocity_px_per_s")
        vs = f"  front {v * self.k:+.0f} px/s" if v is not None else ""
        incl = " incl. flake" if added else ""
        return f"contact: {area / 1e6:.2f} Mpx{incl}{vs}{stale}"
