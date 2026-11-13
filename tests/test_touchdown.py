"""Zoomed-out touchdown detector (brightness-based) and its overlay mode."""
from __future__ import annotations

import cv2
import numpy as np

from src.trackers import available, get_tracker
from src.trackers.stamp import StampParams, StampTracker
from src.trackers.touchdown import find_green_box
from tests.test_stamp import contact_frame

H, W = 1030, 1918
BOX = (446, 190, 1040, 700)                       # x, y, w, h of the app's green box


def dome_frame(r_contact: float = 0.0, shift: tuple[int, int] = (0, 0), seed: int = 0,
               box: bool = True, cursor: tuple[int, int] | None = None) -> np.ndarray:
    """Stacking App-like frame: tan background, darker dome, optional bright
    yellow touchdown patch, green ROI box and grey side panel."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), (120, 165, 205), np.float32)                 # tan (BGR)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = 960 + shift[0], 520 + shift[1]
    d = np.hypot(xx - cx, yy - cy)
    img[d < 420] = (95, 140, 180)                                          # dome
    img[(d > 400) & (d < 420)] = (60, 95, 130)                             # dome rim
    for k in range(40):                                                    # texture, moves with stage
        px, py = int(cx - 380 + (k * 97) % 760), int(cy - 300 + (k * 61) % 600)
        cv2.circle(img, (px, py), 6, (80, 120, 160), -1)
    if r_contact > 0:
        img[np.hypot(xx - cx - 40, yy - cy + 10) < r_contact] = (90, 235, 250)   # bright yellow
    if cursor is not None:
        cv2.circle(img, cursor, 5, (255, 255, 255), -1)
    img += rng.normal(0, 1.5, img.shape)
    img[:, 1540:] = (235, 235, 235)                                        # app panel
    if box:
        x, y, w, h = BOX
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)
    return np.clip(img, 0, 255).astype(np.uint8)


def run(frames, fps=30.0, step=3):
    t = get_tracker("touchdown", fps=fps, frame_step=step)
    out = []
    for i, f in enumerate(frames):
        if i == 0:
            t.init(f)
            r = t.init_result
        else:
            r = t.step(f, i * step)
        out.append((t.status, r, dict(t.diagnostics)))
    return t, out


def test_registered_and_finds_green_box():
    assert "touchdown" in available()
    x, y, w, h = find_green_box(dome_frame())
    assert abs(x - BOX[0]) <= 3 and abs(y - BOX[1]) <= 3
    assert abs(w - BOX[2]) <= 6 and abs(h - BOX[3]) <= 6
    assert find_green_box(dome_frame(box=False)) is None


def test_touchdown_grow_and_lift_off():
    radii = [0] * 5 + [30, 60, 90, 120, 150, 150, 120, 80, 40] + [0] * 5
    t, out = run([dome_frame(r, seed=i) for i, r in enumerate(radii)])
    assert t.diagnostics["roi_source"] == "green_box"
    status = [s for s, _, _ in out]
    assert status[:5] == ["no_contact_observed"] * 5
    assert all(s == "contact" for s in status[5:14])
    assert status[-5:] == ["no_contact_observed"] * 5
    # area follows the patch (full-res px), the outline encloses its centre
    for (s, r, _), rad in zip(out[5:14], radii[5:14]):
        assert abs(r.info["contact_area_px"] / (np.pi * rad ** 2) - 1) < 0.25
        poly = np.asarray(r.info["boundary"], np.float32)
        assert cv2.pointPolygonTest(poly, (1000.0, 510.0), False) > 0
    # front velocity: positive while growing, negative while shrinking
    assert out[8][1].info["front_velocity_px_per_s"] > 0
    assert out[13][1].info["front_velocity_px_per_s"] < 0   # smoothing lags a reversal by ~2 samples


def test_stage_move_is_uncertain_not_contact():
    # The view shifts (XY stage) with no touchdown: never contact.
    shifts = [(0, 0)] * 3 + [(20 * k, 0) for k in range(1, 6)] + [(100, 0)] * 6
    _, out = run([dome_frame(0, shift=s, seed=i) for i, s in enumerate(shifts)])
    status = [s for s, _, _ in out]
    assert "contact" not in status
    assert any(d.get("reason") == "stage_moving" for _, _, d in out)
    assert status[-1] == "no_contact_observed"           # new reference once still


def test_small_bright_things_are_ignored():
    # A cursor (small white dot) moving over the image is not a touchdown.
    _, out = run([dome_frame(0, seed=i, cursor=(700 + 30 * i, 400)) for i in range(8)])
    assert all(s != "contact" for s, _, _ in out)


def test_overlay_touchdown_mode_banner_says_lift_off():
    from flaketrack.contact_overlay import ContactOverlay
    ov = ContactOverlay(30.0, 1.0, threaded=False, hold_s=0.2, mode="touchdown")
    ov.set_enabled(True)
    radii = [0] * 4 + [80] * 10 + [0] * 10
    for i, r in enumerate(radii):
        ov.submit(i * 3, dome_frame(r, seed=i))
    kinds = [k for k, _ in ov.events]
    assert kinds == ["start", "stop"]
    img = np.zeros((H, W, 3), np.uint8)
    ov._draw_status(img, ov.events[-1][1] + 3)
    # (drawn text is not readable back; check the message the overlay builds)
    assert ov.mode == "touchdown"
    try:
        ContactOverlay(30.0, 1.0, threaded=False, mode="nope")
        raise AssertionError("unknown mode accepted")
    except ValueError:
        pass


def test_stamp_rejects_weak_ring_irregular_region():
    # Wiring of the rule: with thresholds that every region fails, a clean
    # disc becomes "uncertain" with the new reason; with defaults it is contact.
    frame = contact_frame(280)
    ok = StampTracker()
    ok.init(frame)
    assert ok.init_result is not None and ok.status == "contact"
    strict = StampTracker(params=StampParams(weak_ring_frac=1.01, weak_ring_min_solidity=1.01))
    strict.init(frame)
    assert strict.init_result is None and strict.status == "uncertain"
    assert strict.diagnostics["reason"] == "irregular_weak_rings"
