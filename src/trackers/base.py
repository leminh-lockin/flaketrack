"""The one interface every tracker implements.

Contract:
    init(frame, point)  -> None
    update(frame)       -> TrackResult | None
    name                -> str (property)

update() returning None means "I do not have the target in this frame".
That is a legitimate, expected output - losing lock, or (for the stamp
tracker) there being no contact region at all - and must never be papered
over by re-emitting the last box. Exceptions are for bugs, not for loss.

Frames are full-resolution BGR uint8 arrays as decoded from the video.
All coordinates in a TrackResult are full-resolution pixels (x, y).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class TrackResult:
    bbox: tuple[int, int, int, int]          # x, y, w, h (full-res px)
    center: tuple[float, float]              # x, y (full-res px)
    confidence: float                        # 0..1
    mask: np.ndarray | None = None           # bool/uint8, full-res HxW, optional
    # Tracker-specific per-frame quantities the harness writes to the
    # results JSON verbatim (must be JSON-serialisable). Optional, so
    # trackers that have nothing extra to say are unaffected.
    info: dict[str, Any] = field(default_factory=dict)


class BaseTracker(ABC):
    @abstractmethod
    def init(self, frame: np.ndarray, point: tuple[int, int] | None) -> None:
        """Start tracking. `point` is the operator's click (x, y), full-res.
        Trackers that can self-initialise (e.g. the stamp tracker) accept None."""

    @abstractmethod
    def update(self, frame: np.ndarray) -> TrackResult | None:
        """Process the next frame. None = target not found in this frame."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...
