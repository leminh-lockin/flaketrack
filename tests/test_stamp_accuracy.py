"""Regression checks with known synthetic geometry, not claims about real footage."""
import threading

import cv2
import numpy as np
import pytest

from src.trackers.stamp import StampParams, StampTracker, StampStream, ContactReading, TriggerCondition
from src.trackers.stamp_geometry import substrate_motion, mask_iou, smooth_path
from tests.test_stamp import contact_frame, H, W
from tools.check_stamp_consistency import reconcile
from tools.contact_report import find_events


def test_native_refinement_improves_known_disc():
    frame = contact_frame(280)
    coarse = StampTracker(params=StampParams(refine_native=False))
    fine = StampTracker()
    coarse.init(frame)
    fine.init(frame)
    yy, xx = np.mgrid[:H, :W]
    truth = (xx-760)**2 + (yy-500)**2 < 280**2
    assert fine.init_result is not None
    assert mask_iou(fine.init_result.mask.astype(bool), truth) > 0.96
    assert mask_iou(fine.init_result.mask.astype(bool), truth) > mask_iou(coarse.init_result.mask.astype(bool), truth)


def test_loss_is_uncertain_and_repeated_indices_rejected():
    tracker = StampTracker()
    tracker.init(contact_frame(280))
    assert tracker.status == 'contact'
    assert tracker.update(np.zeros((H, W, 3), np.uint8)) is None
    assert tracker.status == 'uncertain'
    with pytest.raises(ValueError, match='increase'):
        tracker.step(contact_frame(280), 1)


def test_motion_translation_and_unobservable_field():
    rng = np.random.default_rng(12)
    previous = cv2.GaussianBlur(rng.integers(0, 256, (300, 400), dtype=np.uint8), (5, 5), 1)
    current = cv2.warpAffine(previous, np.float32([[1, 0, 4], [0, 1, -3]]), (400, 300))
    matrix, quality = substrate_motion(previous, current, None, StampParams())
    assert quality['motion_status'] == 'estimated'
    np.testing.assert_allclose(matrix[:, 2], [4, -3], atol=0.3)
    empty = np.zeros_like(previous)
    assert substrate_motion(empty, empty, None, StampParams())[0] is None


def test_dynamic_path_rejects_isolated_strong_fringe():
    cost = np.ones((20, 7))
    cost[:, 3] = 0
    cost[10, 6] = -0.5
    assert np.all(smooth_path(cost, 0.2) == 3)


def test_disagreement_abstains():
    a = {'boundary': [[10, 10], [30, 10], [30, 30], [10, 30]]}
    b = {'boundary': [[50, 50], [70, 50], [70, 70], [50, 70]]}
    assert reconcile(a, b, (100, 100)) == (None, 0.0)
    assert reconcile(a, a, (100, 100))[1] == 1.0
    assert reconcile(a, None, (100, 100)) == (None, None)


def test_capture_exception_propagates_without_hanging():
    class BrokenSource:
        fps = 30
        def read(self):
            raise IOError('camera failed')
    stream = StampStream(BrokenSource())
    errors = []
    def consume():
        try:
            list(stream.readings())
        except RuntimeError as exc:
            errors.append(exc)
    worker = threading.Thread(target=consume, daemon=True)
    worker.start()
    worker.join(3)
    if worker.is_alive():
        stream.stop()
        worker.join(3)
        pytest.fail('capture exception left consumer blocked')
    assert errors and isinstance(errors[0].__cause__, IOError)


def test_uncertain_velocity_never_triggers_stage():
    r = ContactReading(1, 1, 2, True, 100, -20, 0.9, 0,
                       status='contact', velocity_reference='image_unverified')
    condition = TriggerCondition(velocity_below_px_per_s=-10)
    assert not condition.holds(r)
    r.velocity_reference = 'substrate'
    assert condition.holds(r)


def test_report_does_not_invent_lift_off_or_zero_area():
    rows = [{'frame': i, 'present': i != 2, 'contact_area_px': None if i == 2 else 100,
             'status': 'uncertain' if i == 2 else 'contact'} for i in range(8)]
    events = find_events(rows, fps=10, sustain_s=0.3, gap_s=0.3)
    assert len(events) == 1
    assert events[0]['lift_off_s'] is None
    assert events[0]['peak_area_px'] == 100
    assert rows[2]['contact_area_px'] is None


def test_stage_translation_does_not_become_front_expansion():
    frame = contact_frame(280)
    # Persistent substrate fiducials away from the front, with spatial support.
    for x in [100, 300, 1200, 1400]:
        for y in [100, 250, 800, 900]:
            cv2.rectangle(frame, (x, y), (x+9, y+9), (20, 20, 20), -1)
    tracker = StampTracker()
    tracker.init(frame)
    for idx in range(1, 4):
        shifted = cv2.warpAffine(frame, np.float32([[1, 0, idx*8], [0, 1, idx*4]]),
                                 (W, H), borderMode=cv2.BORDER_REFLECT)
        result = tracker.step(shifted, idx)
        assert result is not None
        assert result.info['velocity_reference'] == 'substrate'
    assert abs(result.info['substrate_velocity_px_per_s']) < 15


def test_stale_overlay_does_not_draw_old_contour():
    from flaketrack.contact_overlay import ContactOverlay
    from src.trackers.base import TrackResult
    overlay = ContactOverlay(30, 1, threaded=False)
    overlay.set_enabled(True)
    overlay.latest = (0, TrackResult((100, 300, 200, 100), (200, 350), 1,
                                    info={'boundary': [[100, 300], [300, 300], [300, 400]]}))
    img = np.zeros((480, 640, 3), np.uint8)
    assert 'stale' in overlay.draw(img, 30)
    # The status box (top right) is always drawn; the old contour must not be.
    assert not img[250:450, 50:350].any()


def test_rejected_initial_measurement_preserves_clicked_region():
    params = StampParams(refine_min_support=1.01)  # force the first measurement to abstain
    tracker = StampTracker(params=params)
    tracker.init(contact_frame(280), (760, 500))
    assert tracker.init_result is None
    params.refine_min_support = 0.5
    # A different contact region cannot silently replace the user's unfulfilled click.
    assert tracker.step(contact_frame(150, cx=1150), 30) is None


def test_refinement_reaches_edge_where_rings_are_cut_short():
    """Contact close to the image edge: rings on that side are cut short, so
    that side is not ring-facing. Snapping only the ring arc left it inside
    the true edge (a visible gap); snapping all free boundary closes it."""
    cx, cy, a = W - 320, 500, 280
    frame = contact_frame(a, cx=cx, cy=cy)
    yy, xx = np.mgrid[:H, :W]
    truth = (xx - cx) ** 2 + (yy - cy) ** 2 < a ** 2
    side = xx > cx + 0.7 * a                       # the cut-short side
    errs = {}
    for scope in ("ring", "free"):
        t = StampTracker(params=StampParams(refine_scope=scope))
        t.init(frame)
        assert t.init_result is not None, scope
        m = t.init_result.mask.astype(bool)
        errs[scope] = (m ^ truth)[side].sum()
    assert errs["free"] < 0.5 * errs["ring"]
