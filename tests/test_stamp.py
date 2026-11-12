"""Stamp contact tracker on synthetic frames built from the actual optics.

A contact disc of radius a is uniform; outside it the air gap grows as
h(r) = (r^2 - a^2) / (2 R) and each colour channel shows two-beam
interference cos(4 pi h / lambda) that washes out with h (finite coherence).
That reproduces the two properties the detector relies on: fringes that
oscillate in colour, and fringe spacing that shrinks away from contact.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.trackers import BaseTracker, available, get_tracker
from src.trackers.stamp import StampParams, best_contact, detect_contact_onset, scan_contact

W, H = 1536, 1024
LAMBDA = np.array([460.0, 530.0, 630.0])  # nm, B G R


def contact_frame(a: float | None, cx: float = 760, cy: float = 500,
                  flake: bool = False, seed: int = 0) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sub = np.array([90.0, 110.0, 190.0])          # substrate (BGR), reddish
    img = np.broadcast_to(sub, (H, W, 3)).copy()
    if a is not None:
        r = np.hypot(xx - cx, yy - cy)
        # first dark fringe ~40 px outside the contact edge at a = 300
        R = (2 * 300 * 40 + 40 ** 2) / (2 * 265.0)
        h = np.clip((r * r - a * a) / (2 * R), 0, None)          # nm-equivalent
        vis = np.exp(-h / 1500.0)                                # coherence wash-out
        for ch in range(3):
            fr = np.cos(4 * np.pi * h / LAMBDA[ch])
            img[..., ch] = sub[ch] + 55 * vis * fr
        contact = np.array([70.0, 170.0, 200.0])                 # yellow in contact
        img[r < a] = contact
    if flake:
        img[150:330, 150:420] = np.array([60.0, 140.0, 80.0])    # sharp uniform flake
    rng = np.random.default_rng(seed)
    img += rng.normal(0, 1.5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_registry_and_contract():
    assert "stamp" in available()
    t = get_tracker("stamp", fps=15.0, frame_step=2, unknown_kwarg=1)  # unknown dropped
    assert isinstance(t, BaseTracker)
    assert t.name == "stamp"
    assert t.fps == 15.0 and t.frame_step == 2


def test_detects_disc_and_ignores_flake():
    c = best_contact(contact_frame(300, flake=True))
    p = StampParams()
    assert c is not None and c.score >= p.acquire_score
    s = W / p.proc_width
    cx, cy = c.centroid[0] * s, c.centroid[1] * s
    assert abs(cx - 760) < 15 and abs(cy - 500) < 15
    area_full = c.area * s * s
    assert area_full == pytest.approx(np.pi * 300 ** 2, rel=0.12)


def test_no_contact_no_detection():
    c = best_contact(contact_frame(None, flake=True))
    assert c is None or c.score < StampParams().acquire_score


def test_tracker_expansion_then_retreat():
    t = get_tracker("stamp", fps=30.0)
    radii = list(np.linspace(220, 320, 16)) + list(np.linspace(320, 200, 25))
    t.init(contact_frame(radii[0]), None)
    assert t.init_result is not None
    res = [t.update(contact_frame(r, seed=i)) for i, r in enumerate(radii[1:], 1)]
    assert all(r is not None for r in res)
    areas = [r.info["contact_area_px"] for r in res]
    assert areas[13] > areas[0]           # grew
    assert areas[-1] < areas[16]          # shrank
    v_grow = res[12].info["front_velocity_px_per_s"]
    v_shrink = res[-1].info["front_velocity_px_per_s"]
    # true front speed: 100 px over 15 frames at 30 fps = 200 px/s, then -150 px/s
    assert v_grow > 80 and v_shrink < -60
    e = res[12].info["ellipse"]
    assert e is not None and abs(e["cx"] - 760) < 20


def test_lost_returns_none():
    t = get_tracker("stamp", fps=30.0)
    t.init(contact_frame(280), None)
    out = [t.update(contact_frame(None, seed=i)) for i in range(20)]
    assert all(r is None for r in out)


def test_click_selects_region():
    t = get_tracker("stamp", fps=30.0)
    t.init(contact_frame(280), (760, 500))
    assert t.init_result is not None
    t2 = get_tracker("stamp", fps=30.0)
    t2.init(contact_frame(280), (60, 60))        # click on bare substrate
    assert t2.init_result is None


def _write_video(path: Path, frames, fps: float):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in frames:
        vw.write(f)
    vw.release()


def test_detect_contact_onset(tmp_path):
    fps = 10.0
    frames = [contact_frame(None, seed=i) for i in range(20)]           # 2 s no contact
    frames += [contact_frame(150 + 8 * i, seed=i) for i in range(25)]   # contact from frame 20
    p = tmp_path / "onset.mp4"
    _write_video(p, frames, fps)
    onset = detect_contact_onset(p, sample_hz=10.0, sustain_s=1.0)
    assert onset is not None and 20 <= onset <= 22
    scan = scan_contact(p, sample_hz=10.0)
    assert len(scan.episodes) == 1 and scan.fps == pytest.approx(fps)


def test_onset_none_when_no_contact(tmp_path):
    p = tmp_path / "none.mp4"
    _write_video(p, [contact_frame(None, flake=True, seed=i) for i in range(15)], 10.0)
    assert detect_contact_onset(p, sample_hz=10.0) is None
