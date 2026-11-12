"""On-screen panels for the live window: one consistent, quiet style.

Semi-transparent dark panels with a grey label column and a white value
column, small type, and colour only where it carries meaning (flake status,
contact state). OpenCV's Hershey fonts are ASCII-only, so no bullets or
ellipsis characters in any text drawn here.
"""

from __future__ import annotations

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
SCALE = 0.5
THICK = 1
ROW_H = 20
PAD = 10
BG = (32, 28, 24)          # BGR, near-black, slightly warm
ALPHA = 0.62
LABEL = (175, 175, 175)
VALUE = (245, 245, 245)


def text_w(t: str, scale: float = SCALE, thick: int = THICK) -> int:
    return cv2.getTextSize(t, FONT, scale, thick)[0][0]


def _blend_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, colour=BG, alpha=ALPHA) -> None:
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi.astype(np.float32) * (1 - alpha) + np.array(colour, np.float32) * alpha).astype(np.uint8)


def panel(img: np.ndarray, x: int, y: int, rows: list[tuple[str, str, tuple]], anchor: str = "tl") -> tuple[int, int]:
    """rows: (label, value, value colour). Returns the panel's (width, height).
    anchor: tl / tr / bl / br corner placed at (x, y)."""
    lw = max((text_w(r[0]) for r in rows if r[0]), default=0)
    gap = 14 if lw else 0
    vw = max(text_w(r[1]) for r in rows)
    w, h = PAD * 2 + lw + gap + vw, PAD * 2 + ROW_H * len(rows) - 6
    if anchor[1] == "r":
        x -= w
    if anchor[0] == "b":
        y -= h
    _blend_rect(img, x, y, x + w, y + h)
    for i, (label, value, colour) in enumerate(rows):
        base = y + PAD + 10 + ROW_H * i
        if label:
            cv2.putText(img, label, (x + PAD, base), FONT, SCALE, LABEL, THICK, cv2.LINE_AA)
        cv2.putText(img, value, (x + PAD + lw + gap, base), FONT, SCALE, colour, THICK, cv2.LINE_AA)
    return w, h


def chip(img: np.ndarray, x: int, y: int, label: str, colour: tuple, anchor: str = "tr") -> None:
    """A one-line status chip with a coloured dot."""
    w, h = 12 + 10 + 8 + text_w(label) + 12, 28
    if anchor[1] == "r":
        x -= w
    if anchor[0] == "b":
        y -= h
    _blend_rect(img, x, y, x + w, y + h)
    cv2.circle(img, (x + 17, y + h // 2), 5, colour, -1, cv2.LINE_AA)
    cv2.putText(img, label, (x + 30, y + h // 2 + 5), FONT, SCALE, VALUE, THICK, cv2.LINE_AA)


def banner(img: np.ndarray, text: str, colour: tuple) -> None:
    """Bottom-centre notice with a coloured accent bar on the left."""
    H, W = img.shape[:2]
    scale = 0.65
    tw = text_w(text, scale, 1)
    w, h = tw + 2 * 16 + 6, 38
    x, y = (W - w) // 2, H - 24 - h
    _blend_rect(img, x, y, x + w, y + h, alpha=0.75)
    cv2.rectangle(img, (x, y), (x + 5, y + h), colour, -1)
    cv2.putText(img, text, (x + 6 + 16, y + h // 2 + 7), FONT, scale, VALUE, 1, cv2.LINE_AA)
