"""Contact-front overlay in the live session, driven without a window."""
from __future__ import annotations

import time

import numpy as np

from flaketrack.config import DEFAULTS
from flaketrack.live import LiveSession
from tests.test_stamp import H, W, contact_frame


def test_overlay_toggle_and_area_in_full_res_px():
    sess = LiveSession((W, H), 30.0, DEFAULTS, contact_threaded=False)
    assert not sess.contact.enabled
    f = contact_frame(300)
    sess.feed(0, *sess.prepare(f))
    assert sess.contact.latest is None                    # off: nothing computed
    assert sess.contact.toggle()
    for i, r in enumerate([300, 302, 304, 306], start=1):
        sess.feed(i, *sess.prepare(contact_frame(r, seed=i)))
    idx, res = sess.contact.latest
    assert idx == 4 and res is not None
    area_full = res.info["contact_area_px"] * sess.contact.k ** 2
    assert abs(area_full / (np.pi * 306 ** 2) - 1) < 0.15
    line = sess.contact.draw(sess.render(), sess.index)
    assert line.startswith("contact:") and "Mpx" in line
    assert not sess.contact.toggle()                      # off again: state dropped
    assert sess.contact.latest is None
    sess.feed(5, *sess.prepare(contact_frame(308)))
    assert sess.contact.latest is None
    assert sess.contact.draw(sess.render(), sess.index) is None


def test_overlay_reports_no_contact():
    sess = LiveSession((W, H), 30.0, DEFAULTS, contact_threaded=False)
    sess.contact.toggle()
    sess.feed(0, *sess.prepare(contact_frame(None, flake=True)))
    assert sess.contact.draw(sess.render(), 0) == "contact: none detected"


def test_threaded_overlay_does_not_block_feed():
    sess = LiveSession((W, H), 30.0, DEFAULTS)
    sess.contact.toggle()
    frames = [sess.prepare(contact_frame(280 + i, seed=i)) for i in range(12)]
    t = []
    for i, (proc, disp) in enumerate(frames):
        t0 = time.perf_counter()
        sess.feed(i, proc, disp)
        t.append(time.perf_counter() - t0)
    # feed() only drops the frame in the mailbox (no flake selected here);
    # the ~60 ms contact processing happens on the overlay thread
    assert max(t) < 0.03
    deadline = time.time() + 5
    while sess.contact.latest is None and time.time() < deadline:
        time.sleep(0.02)
    assert sess.contact.latest is not None
    assert sess.contact.processed + sess.contact.skipped <= 12
    sess.contact.close()


# ---------------------------------------------------------------- contact state / banners
from flaketrack.contact_overlay import ContactOverlay  # noqa: E402


def _drive(ov: ContactOverlay, seq):
    """seq: list of 'c' (contact), 'n' (no contact), 'u' (uncertain), one per frame."""
    for i, s in enumerate(seq):
        ov._update_state(i, present=(s == "c"), uncertain=(s == "u"))


def test_state_onset_and_stop_need_sustained_evidence():
    ov = ContactOverlay(fps=10.0, disp_to_full=1.0, threaded=False)
    _drive(ov, "n" * 15 + "c" * 15 + "n" * 15)
    assert ov.events == [("start", 15), ("stop", 30)]
    assert ov.contact_state == "none"


def test_state_contact_at_start_is_already_present_not_started():
    ov = ContactOverlay(fps=10.0, disp_to_full=1.0, threaded=False)
    _drive(ov, "c" * 15)
    assert ov.events == [("present", 0)] and ov.contact_state == "contact"


def test_state_brief_uncertainty_holds_long_uncertainty_is_unclear():
    ov = ContactOverlay(fps=10.0, disp_to_full=1.0, threaded=False)
    _drive(ov, "c" * 15 + "u" * 10 + "c" * 5)       # 1 s of doubt: no change, no new event
    assert ov.contact_state == "contact" and ov.events == [("present", 0)]
    _drive(ov, "u" * 40)                              # 4 s of doubt: say so
    assert ov.contact_state == "unclear"
    assert all(k != "stop" for k, _ in ov.events)     # doubt is never reported as a stop


def test_blips_do_not_make_events():
    ov = ContactOverlay(fps=10.0, disp_to_full=1.0, threaded=False)
    _drive(ov, "n" * 15 + "c" * 5 + "n" * 5 + "c" * 5 + "n" * 15)
    assert ov.events == []


def test_live_session_contact_on_flag_and_banner_draws():
    from tests.test_stamp import contact_frame
    sess = LiveSession((W, H), 10.0, DEFAULTS, contact_threaded=False, contact_on=True)
    assert sess.contact.enabled
    # 1.2 s with no contact (absence must be confirmed), then contact appears
    for i in range(26):
        sess.feed(i, *sess.prepare(contact_frame(None if i < 12 else 268 + i, seed=i)))
    img = sess.render()
    assert sess.contact.contact_state == "contact"
    assert sess.contact.events and sess.contact.events[-1][0] == "start"
    assert img.shape[:2] == (sess.disp_size[1], sess.disp_size[0])


# ---------------------------------------------------------------- line across the flake

def _notched_contact(H=600, W=900):
    """Elliptical contact with a flake on its left edge cut out (as the stamp
    tracker reports it), plus that flake's outline."""
    import cv2
    t = np.linspace(0, 2 * np.pi, 400)
    ell = np.c_[450 + 300 * np.cos(t), 300 + 250 * np.sin(t)].astype(np.int32)
    flake = np.array([[140, 270], [260, 250], [250, 350]], np.int32)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [ell], 255)
    cv2.fillPoly(m, [flake], 0)
    m = cv2.erode(m, np.ones((7, 7), np.uint8))            # seam between flake and contact
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cs, key=cv2.contourArea).reshape(-1, 2), flake, ell, (H, W)


def test_bridge_over_removes_flake_notch():
    import cv2
    from flaketrack.contact_overlay import bridge_over
    poly, flake, ell, shape = _notched_contact()
    out, added = bridge_over(poly, [flake], shape)
    a0, a1 = cv2.contourArea(poly), cv2.contourArea(out.astype(np.int32))
    assert added > 0 and a1 > a0
    # the flake's inner part is now inside the outline
    assert cv2.pointPolygonTest(out.astype(np.float32), (220.0, 290.0), False) > 0
    assert cv2.pointPolygonTest(poly.astype(np.float32), (220.0, 290.0), False) < 0
    # nothing grows beyond the true contact (its convex hull here)
    assert a1 <= cv2.contourArea(ell) * 1.01
    # far from the flake the outline is unchanged
    before, after = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    cv2.fillPoly(before, [poly], 1)
    cv2.fillPoly(after, [out.astype(np.int32)], 1)
    assert np.array_equal(before[:, 320:], after[:, 320:])


def test_bridge_over_ignores_flake_not_touching_contact():
    from flaketrack.contact_overlay import bridge_over
    poly, flake, _, shape = _notched_contact()
    out, added = bridge_over(poly, [flake + [400, 0]], shape)     # inside, away from the edge
    assert added == 0 and np.array_equal(out, poly)
    out, added = bridge_over(poly, [flake - [130, 0]], shape)     # clear outside the contact
    assert added == 0
    assert bridge_over(poly, [], shape)[1] == 0


def test_hud_area_includes_bridged_flake():
    from types import SimpleNamespace
    from flaketrack.contact_overlay import ContactOverlay
    poly, flake, _, (H, W) = _notched_contact()
    ov = ContactOverlay(30.0, 2.0, threaded=False)
    ov.enabled = True
    ov.latest = (10, SimpleNamespace(info={"boundary": poly.tolist(), "contact_area_px": 1e5,
                                           "front_velocity_px_per_s": None}))
    img = np.zeros((H, W, 3), np.uint8)
    plain = ov.draw(img.copy(), 10, cover=[flake])
    assert plain == "contact: 0.40 Mpx"                           # 1e5 * 2^2, off by default
    ov.over_flake = True
    line = ov.draw(img.copy(), 10, cover=[flake])
    assert "incl. flake" in line
    assert float(line.split()[1]) > 0.40


def test_over_flake_option_and_toggle():
    sess = LiveSession((W, H), 30.0, DEFAULTS, contact_threaded=False, contact_over_flake=True)
    assert sess.contact.over_flake
    assert not sess.toggle_contact_over_flake()
    assert sess.message == "Contact line around the flake"
    assert sess.toggle_contact_over_flake()
    assert sess.message == "Contact line across the flake"
    assert not LiveSession((W, H), 30.0, DEFAULTS, contact_threaded=False).contact.over_flake
