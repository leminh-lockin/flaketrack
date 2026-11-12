"""Flake tracking while the stamp's contact front sweeps over a static flake,
shift+click selection of a flake straddling the contact edge, and the
contact-region channel fill."""
from __future__ import annotations

import cv2
import numpy as np

from flaketrack import masks, motion
from flaketrack.config import DEFAULTS
from flaketrack.live import join_parts
from flaketrack.track import FlakeTracker

H, W = 360, 480
FLAKE = (slice(140, 220), slice(160, 320))


def _scene(cover_to_x: int | None, flake_present: bool = True, seed: int = 0) -> np.ndarray:
    """Static substrate with corner features; the flake's part left of
    cover_to_x takes the background colour (appearance lost under the stamp)."""
    rng = np.random.default_rng(1)                      # same features every frame
    img = np.full((H, W, 3), (120, 110, 180), np.float32)
    for x, y in rng.integers(10, [W - 10, H - 10], size=(60, 2)):
        if not (130 < y < 230 and 150 < x < 330):
            img[y - 2:y + 3, x - 2:x + 3] = (40, 60, 70)  # small dark particles
    if flake_present:
        img[FLAKE] = (80, 160, 90)
        if cover_to_x is not None:
            img[FLAKE[0], 160:cover_to_x] = (120, 110, 180)
    img += np.random.default_rng(seed).normal(0, 1.5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _truth() -> np.ndarray:
    m = np.zeros((H, W), bool)
    m[FLAKE] = True
    return m


def test_static_flake_keeps_its_shape_while_appearance_is_lost():
    tr = FlakeTracker(DEFAULTS, (1.0, 1.0))
    tr.start(_scene(None), _truth())
    statuses, areas = [], []
    for i, cover in enumerate(range(160, 290, 2)):     # front eats 80% of the flake
        st = tr.step(_scene(cover, seed=i + 1))
        statuses.append(st.status)
        areas.append(masks.area(st.mask))
    assert "LOST" not in statuses
    # Bounded loss: the reference shape locks after anchor_settle_frames
    # (here the front has already eaten ~12% by then), then at most
    # anchor_max_frac more. The old tracker ended with 27% of the flake.
    assert min(areas) > 0.75 * _truth().sum()
    assert masks.iou(st.mask, _truth()) > 0.75


def test_flake_moving_over_static_substrate_is_followed_not_held():
    # e.g. picked up by the stamp: it moves relative to the substrate at full
    # size, so the shape check (area) passes and the outline follows it.
    tr = FlakeTracker(DEFAULTS, (1.0, 1.0))
    tr.start(_scene(None), _truth())
    for i in range(1, 31):
        img = _scene(None, flake_present=False, seed=i)
        img[140:220, 160 + i:320 + i] = (80, 160, 90)
        st = tr.step(img)
    moved = np.roll(_truth(), 30, axis=1)
    assert st.status == "OK" and masks.iou(st.mask, moved) > 0.85


def test_substrate_anchor_follows_a_shift_without_drift():
    a = motion.SubstrateAnchor(cv2.cvtColor(_scene(None), cv2.COLOR_BGR2GRAY), DEFAULTS)
    m = None
    for i in range(1, 21):
        img = _scene(None, seed=i)
        shifted = cv2.warpAffine(img, motion.translation(0.5 * i, -0.25 * i), (W, H),
                                 borderMode=cv2.BORDER_REPLICATE)
        m = a.update(cv2.cvtColor(shifted, cv2.COLOR_BGR2GRAY))
    assert m is not None
    assert abs(m[0, 2] - 10) < 0.5 and abs(m[1, 2] + 5) < 0.5


def test_join_parts_bridges_a_gap_and_keeps_touching_parts_as_union():
    left = np.zeros((100, 100), bool)
    right = np.zeros_like(left)
    left[40:60, 10:40] = True
    right[40:60, 55:90] = True                          # 15 px gap (fringe band)
    joined, note = join_parts(left, right)
    assert note and joined[50, 47] and masks.area(joined) == 20 * 80
    touching = np.zeros_like(left)
    touching[40:60, 40:70] = True
    union, note = join_parts(left, touching)
    assert note == "" and masks.area(union) == 20 * 60


def test_contact_channel_of_bubbles_is_filled():
    from src.trackers.stamp import StampParams, best_contact, fill_channels, to_proc
    from tests.test_stamp import contact_frame
    img = contact_frame(300)
    # a row of tiny dark bubbles running in from the contact edge
    for t in np.linspace(0, 1, 40):
        x, y = int(760 + 300 * t), int(500 - 40 * t)
        cv2.circle(img, (x, y), 3, (40, 60, 60), -1)
    p = StampParams()
    small, _ = to_proc(img, p)
    c = best_contact(img, p)
    filled = fill_channels(c, small, p)
    assert filled.area > c.area
    off = fill_channels(c, small, StampParams(channel_close_px=0))
    assert off is c


def test_shift_click_refuses_a_distant_flake_and_joins_a_near_part():
    from flaketrack.live import LiveSession
    img = np.full((640, 960, 3), (120, 110, 180), np.uint8)
    img[300:360, 200:300] = (80, 160, 90)       # tracked flake
    img[300:360, 320:380] = (60, 190, 200)      # its other side, 20 px away, other colour
    img[300:360, 700:780] = (80, 160, 90)       # a different flake, 400 px away
    sess = LiveSession((960, 640), 30.0, DEFAULTS, contact_threaded=False)
    sess.feed(0, *sess.prepare(img))
    assert sess.click(250, 330)
    assert not sess.click(740, 330, add=True) and "different flake" in sess.message
    assert sess.click(350, 330, add=True) and "joined" in sess.message
    assert masks.area(sess.step.mask) > 0.9 * 60 * 180
    sess.stop()
    assert not sess.click(350, 330, add=True) and "click the flake first" in sess.message


def test_contact_banner_is_drawn_at_the_bottom():
    from flaketrack.contact_overlay import ContactOverlay
    ov = ContactOverlay(fps=10.0, disp_to_full=1.0, threaded=False)
    for i in range(15):
        ov._update_state(i, present=True, uncertain=False)
    img = np.zeros((600, 900, 3), np.uint8)
    ov._draw_status(img, 15)
    assert not img[60:300, 100:800].any()        # nothing over the HUD / top area
    assert img[520:590, 100:800].any()           # banner at bottom centre


def test_drawn_outline_is_tracked_and_trusted_from_the_first_frame():
    from flaketrack.live import LiveSession
    sess = LiveSession((W, H), 30.0, DEFAULTS, contact_threaded=False)
    sess.feed(0, *sess.prepare(_scene(None)))
    sess.start_outline()
    assert sess.paused and sess.poly == []
    assert not sess.finish_outline()                    # < 3 corners: refused, still drawing
    for q in [(160, 140), (320, 140), (320, 220), (160, 220), (999, 999)]:
        sess.poly.append(q)
    sess.undo_point()                                   # drop the stray last point
    assert sess.finish_outline() and sess.poly is None and not sess.paused
    assert sess.tracker.anchored                        # trusted: no settling period
    assert masks.iou(sess.step.mask, _truth()) > 0.95
    statuses, held, areas = [], [], []
    for i, cover in enumerate(range(160, 290, 2)):     # stamp eats its look
        st = sess.tracker.step(_scene(cover, seed=i + 1))
        statuses.append(st.status)
        held.append(st.held)
        areas.append(masks.area(st.mask))
    # re-fits within anchor_max_frac are accepted, larger losses are held
    assert "LOST" not in statuses and any(held)
    assert min(areas) > 0.85 * _truth().sum()           # no settling loss for a drawn shape
    img = sess.render()
    assert img.shape[:2] == (H, W)


def test_outline_cancel_restores_play_state():
    from flaketrack.live import LiveSession
    sess = LiveSession((W, H), 30.0, DEFAULTS, contact_threaded=False)
    sess.feed(0, *sess.prepare(_scene(None)))
    sess.start_outline()
    sess.poly.append((10, 10))
    sess.cancel_outline()
    assert sess.poly is None and not sess.paused and sess.tracker is None


def test_click_on_flake_inside_contact_notch_is_not_a_fringe_click():
    from types import SimpleNamespace
    from flaketrack.live import LiveSession
    sess = LiveSession((W, H), 30.0, DEFAULTS, contact_threaded=False, contact_on=True)
    # contact outline: a 200x200 square with a notch cut in from the left
    poly = [[100, 100], [300, 100], [300, 300], [100, 300], [100, 220], [180, 220], [180, 180], [100, 180]]
    sess.contact.latest = (0, SimpleNamespace(info={"boundary": poly}))
    assert not sess._in_fringe_band(140, 200)          # inside the notch: on a flake in contact
    assert sess._in_fringe_band(70, 200)               # just outside the contact: fringes
    assert not sess._in_fringe_band(200, 200)          # inside the contact
    assert not sess._in_fringe_band(10, 10)            # far away
