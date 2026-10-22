"""Click window for picking the flake on frame 0 (--gui).

Thin by design: segmentation lives in init_mask.py. Selection holds the
state and is driven by plain method calls, so it can be tested without a
window; select() only wires it to an OpenCV window.

Controls: left click = point; [ / ] = lower / raise flood-fill tolerance;
b then drag = box; r = reset; Enter / Space = accept; Esc = quit.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import init_mask, masks
from .init_mask import InitError
from .preprocess import axis_scales, processing_size, resize

MAX_W, MAX_H = 1400, 900
HELP = "click: flake   [ ]: tolerance   b+drag: box   r: reset   Enter/Space: accept   Esc: quit"


class Selection:
    """Selection state. All coordinates given to it are display pixels."""

    def __init__(self, frame0: np.ndarray, cfg: dict):
        self.cfg = cfg
        self.full = frame0
        H, W = frame0.shape[:2]
        self.full_size = (W, H)
        self.d = min(1.0, MAX_W / W, MAX_H / H)                      # full -> display
        self.display = cv2.resize(frame0, (round(W * self.d), round(H * self.d)), interpolation=cv2.INTER_AREA)
        self.proc_size = processing_size(W, H, cfg["process"]["max_side"])
        self.proc = resize(frame0, self.proc_size)
        self.sxy = axis_scales(self.full_size, self.proc_size)       # full -> proc
        self.ladder = list(cfg["init"]["tolerances"])
        self.reset()

    def reset(self) -> None:
        self.mode = "point"            # "point" | "box"
        self.point: tuple[float, float] | None = None   # full-res
        self.box: tuple[float, float, float, float] | None = None
        self.drag_from: tuple[float, float] | None = None
        self.tolerance: int | None = None   # None = automatic ladder
        self.mask: np.ndarray | None = None  # processing scale
        self.info: dict = {}
        self.message = ""

    # ------------------------------------------------------------ coords
    def to_full(self, xd: float, yd: float) -> tuple[float, float]:
        return xd / self.d, yd / self.d

    def full_to_proc(self, x: float, y: float) -> tuple[float, float]:
        return (x + 0.5) * self.sxy[0] - 0.5, (y + 0.5) * self.sxy[1] - 0.5

    # ------------------------------------------------------------ events
    def click(self, xd: float, yd: float) -> None:
        self.mode, self.box = "point", None
        self.point = self.to_full(xd, yd)
        self.tolerance = None
        self._compute()

    def start_box(self) -> None:
        self.mode, self.drag_from = "box", None
        self.message = "box mode: drag a rectangle around the flake"

    def drag(self, xd0: float, yd0: float, xd1: float, yd1: float) -> None:
        (x0, y0), (x1, y1) = self.to_full(xd0, yd0), self.to_full(xd1, yd1)
        self.box = (min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))
        self.point = None
        self._compute()

    def step_tolerance(self, direction: int) -> None:
        """[ / ]: move one rung down / up the tolerance ladder from the current value."""
        if self.mode != "point" or self.point is None:
            self.message = "tolerance applies to a clicked point"
            return
        cur = self.tolerance if self.tolerance is not None else self.info.get("tolerance")
        if cur is None:
            idx = 0 if direction > 0 else len(self.ladder) - 1
        else:
            idx = int(np.argmin([abs(t - cur) for t in self.ladder])) + direction
        self.tolerance = self.ladder[int(np.clip(idx, 0, len(self.ladder) - 1))]
        self._compute()

    def _compute(self) -> None:
        try:
            if self.mode == "point" and self.point is not None:
                self.mask, self.info = init_mask.from_point(self.proc, self.full_to_proc(*self.point),
                                                            self.cfg, self.tolerance)
            elif self.mode == "box" and self.box is not None:
                x, y, w, h = self.box
                sx, sy = self.sxy
                self.mask, self.info = init_mask.from_box(self.proc, (x * sx, y * sy, w * sx, h * sy), self.cfg)
            self.message = self.info.get("failure", "")
        except InitError as e:
            self.mask, self.info, self.message = None, {}, str(e)

    # ------------------------------------------------------------ result
    @property
    def ready(self) -> bool:
        return self.mask is not None and bool(self.mask.any())

    def area_full_px(self) -> float:
        return masks.area(self.mask) / (self.sxy[0] * self.sxy[1]) if self.mask is not None else 0.0

    def save(self, out_dir: str | Path) -> dict:
        """Write OUT_DIR/init.json (+ init_mask.png) and return the record.

        A point with the automatic tolerance reproduces exactly with
        --init-point; a manually chosen tolerance does not (the headless run
        picks its own), so the record then points at the saved mask instead.
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        full_mask = masks.scale_mask(self.mask, (self.full_size[1], self.full_size[0]))
        cv2.imwrite(str(out / "init_mask.png"), masks.as_u8(full_mask))
        rec: dict = {"kind": self.mode, "mask": str(out / "init_mask.png"),
                     "area_px": round(self.area_full_px(), 1)}
        if self.mode == "point":
            x, y = (round(v, 1) for v in self.point)
            rec.update(point=[x, y], tolerance=self.info.get("tolerance"),
                       tolerance_auto=self.tolerance is None)
            rec["args"] = (["--init-point", str(x), str(y)] if self.tolerance is None
                           else ["--init-mask", rec["mask"]])
        else:
            box = [round(v, 1) for v in self.box]
            rec.update(box=box, args=["--init-box", *map(str, box)])
        with open(out / "init.json", "w") as f:
            json.dump(rec, f, indent=2)
        return rec

    # ------------------------------------------------------------ drawing
    def render(self, drag_to: tuple[int, int] | None = None) -> np.ndarray:
        img = self.display.copy()
        if self.ready:
            disp_mask = masks.scale_mask(self.mask, img.shape[:2])
            tint = img.copy()
            tint[disp_mask] = (0, 255, 0)
            img = cv2.addWeighted(tint, 0.25, img, 0.75, 0)
            for p in masks.to_polygons(disp_mask):
                cv2.polylines(img, [np.round(np.asarray(p)).astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
        if self.point is not None:
            c = tuple(int(round(v * self.d)) for v in self.point)
            cv2.drawMarker(img, c, (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
        if self.box is not None:
            x, y, w, h = (v * self.d for v in self.box)
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (255, 128, 0), 2)
        if self.drag_from is not None and drag_to is not None:
            cv2.rectangle(img, tuple(int(v) for v in self.drag_from), drag_to, (255, 128, 0), 1)
        tol = self.info.get("tolerance")
        tol_txt = "-" if tol is None else f"{tol}{' (auto)' if self.tolerance is None else ''}"
        lines = [f"mode: {self.mode}   tolerance: {tol_txt}   area: {self.area_full_px():.0f} px", HELP]
        if self.message:
            lines.append(self.message)
        for i, t in enumerate(lines):
            y = 22 + 22 * i
            (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(img, (4, y - th - 5), (12 + tw, y + 5), (0, 0, 0), -1)
            cv2.putText(img, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return img


def select(frame0: np.ndarray, cfg: dict, out_dir: str | Path) -> dict | None:
    """Open the window; returns the saved init.json record, or None on Esc."""
    sel = Selection(frame0, cfg)
    win = "flaketrack: select flake"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    hover: list = [None]

    def on_mouse(event, x, y, flags, param):
        hover[0] = (x, y)
        if sel.mode == "box":
            if event == cv2.EVENT_LBUTTONDOWN:
                sel.drag_from = (x, y)
            elif event == cv2.EVENT_LBUTTONUP and sel.drag_from is not None:
                x0, y0 = sel.drag_from
                sel.drag_from = None
                if abs(x - x0) > 3 and abs(y - y0) > 3:
                    sel.drag(x0, y0, x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            sel.click(x, y)

    cv2.setMouseCallback(win, on_mouse)
    try:
        while True:
            cv2.imshow(win, sel.render(hover[0] if sel.drag_from else None))
            k = cv2.waitKey(30) & 0xFF
            if k == 27:                                   # Esc
                return None
            if k in (13, 10, 32):                         # Enter / Space
                if sel.ready:
                    return sel.save(out_dir)
                sel.message = "nothing selected yet"
            elif k == ord("["):
                sel.step_tolerance(-1)
            elif k == ord("]"):
                sel.step_tolerance(+1)
            elif k == ord("b"):
                sel.start_box()
            elif k == ord("r"):
                sel.reset()
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:   # window closed
                return None
    finally:
        cv2.destroyWindow(win)
