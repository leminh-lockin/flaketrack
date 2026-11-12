"""Live stream and trigger: simulated-live sources played at wall-clock rate."""
from __future__ import annotations

import time

import numpy as np
import pytest

from src.trackers.stamp import (SimulatedLiveSource, StampStream, StampTracker,
                                TriggerCondition)
from tests.test_stamp import _write_video, contact_frame

FPS = 30.0


@pytest.fixture(scope="module")
def growing_clip(tmp_path_factory):
    """3 s at 30 fps: contact radius 200 -> 320 px (full res), linear."""
    p = tmp_path_factory.mktemp("live") / "grow.mp4"
    radii = np.linspace(200, 320, 90)
    _write_video(p, [contact_frame(r, seed=i) for i, r in enumerate(radii)], FPS)
    return p, radii


def test_stream_accounts_for_every_frame(growing_clip):
    path, _ = growing_clip
    stream = StampStream(SimulatedLiveSource(path))
    rs = list(stream.readings())
    st = stream.stats
    assert st.source_frames == 90
    assert st.processed + st.dropped == st.source_frames
    idx = [r.frame_idx for r in rs]
    assert idx == sorted(set(idx))                       # in order, no repeats
    assert sum(r.dropped_before for r in rs) + len(rs) - 1 == idx[-1] - idx[0]
    assert all(r.present for r in rs[1:])
    assert max(r.latency_s for r in rs) < 0.5
    print(stream.stats.summary())


def test_slow_processing_drops_frames_instead_of_lagging(growing_clip):
    path, _ = growing_clip
    tracker = StampTracker(fps=FPS)
    real_step = tracker.step

    def slow_step(frame, idx):                           # ~4 fps processor vs 30 fps source
        time.sleep(0.2)
        return real_step(frame, idx)

    tracker.step = slow_step
    stream = StampStream(SimulatedLiveSource(path), tracker=tracker)
    rs = list(stream.readings())
    st = stream.stats
    assert st.dropped > 0.6 * st.source_frames           # most frames skipped...
    lat = np.array([r.latency_s for r in rs[1:]])
    # ...and latency does not grow over the run: no backlog builds up. Medians,
    # not means: with ~9 readings one stray slow frame (GC, a busy core) moved
    # the last-third mean by 0.1 s although nothing was queued; a backlog
    # raises every later reading, which the median still catches.
    third = len(lat) // 3
    assert np.median(lat[-third:]) - np.median(lat[:third]) < 0.1
    # Absolute cap: one 0.2 s sleep plus processing (the beam/native-refinement
    # tracker takes ~0.15-0.3 s per synthetic 1536 px frame) plus a frame wait.
    # The no-backlog property is the first-vs-last-third check above.
    assert lat.max() < 0.2 + 0.6 + 2 / FPS
    # velocity still uses true elapsed time across the skipped frames:
    # radius grows 120 px over 3 s = 40 px/s
    v = [r.front_velocity_px_per_s for r in rs if r.front_velocity_px_per_s is not None]
    assert v and 20 < np.median(v[len(v) // 2:]) < 60


def test_trigger_fires_once_with_measured_latency(growing_clip):
    path, radii = growing_clip
    thr = np.pi * 260 ** 2
    fired = []
    cond = TriggerCondition(area_above_px=thr)
    stream = StampStream(SimulatedLiveSource(path), trigger=cond, on_trigger=fired.append)
    list(stream.readings())
    assert len(fired) == 1                               # edge-triggered, not every frame
    ev = fired[0]
    r_at = radii[ev.frame_idx]
    assert 255 <= r_at <= 275                            # area estimate ~ within a few px of radius
    assert 0 < ev.latency_s < 0.5
    assert ev.reading.contact_area_px > thr


def test_trigger_needs_a_threshold():
    with pytest.raises(ValueError):
        TriggerCondition()
