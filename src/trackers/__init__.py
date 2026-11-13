"""Tracker registry. Scripts get trackers only through get_tracker(name)."""
from __future__ import annotations

import inspect
from typing import Any, Callable

from .base import BaseTracker, TrackResult

_REGISTRY: dict[str, Callable[..., BaseTracker]] = {}


def register(name: str):
    def deco(factory: Callable[..., BaseTracker]):
        if name in _REGISTRY:
            raise ValueError(f"tracker {name!r} registered twice")
        _REGISTRY[name] = factory
        return factory
    return deco


def get_tracker(name: str, **kwargs: Any) -> BaseTracker:
    """Build a tracker by name. Keyword arguments the tracker's constructor
    does not accept are dropped, so a harness can always pass clip facts
    such as fps and frame_step without knowing which trackers use them."""
    _load_builtin()
    if name not in _REGISTRY:
        raise KeyError(f"unknown tracker {name!r}; known: {sorted(_REGISTRY)}")
    factory = _REGISTRY[name]
    params = inspect.signature(factory).parameters
    if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return factory(**kwargs)


def available() -> list[str]:
    _load_builtin()
    return sorted(_REGISTRY)


def _load_builtin() -> None:
    # Imported lazily so importing the registry never pulls in heavy deps.
    from . import stamp, touchdown  # noqa: F401


__all__ = ["BaseTracker", "TrackResult", "get_tracker", "register", "available"]
