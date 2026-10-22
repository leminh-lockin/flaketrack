"""Live session logic, driven frame by frame without a window."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from flaketrack import masks
from flaketrack.config import DEFAULTS
from flaketrack.live import LiveSession
from flaketrack.video_io import CsvWriter, MasksJsonlWriter


def frames(synth: Path, n: int):
    cap = cv2.VideoCapture(str(synth / "video.mp4"))
    for i in range(n):
        ok, f = cap.read()
        assert ok
        yield i, f
    cap.release()


def gt(synth: Path, i: int) -> np.ndarray:
    return cv2.imread(str(synth / "gt_masks" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE) > 0


def test_click_track_stop_reselect(synth30: Path, tmp_path: Path) -> None:
    p = json.load(open(synth30 / "init.json"))
    sess = LiveSession((640, 480), 30.0, DEFAULTS)
    csv_w, jsonl_w = CsvWriter(tmp_path / "t.csv"), MasksJsonlWriter(tmp_path / "m.jsonl")
    sess.sink = (csv_w, jsonl_w)
    tracked = []
    for i, f in frames(synth30, 30):
        sess.feed(i, *sess.prepare(f))
        if i == 0:
            assert sess.step is None                      # nothing selected yet
            assert sess.click(p["x"] * sess.d, p["y"] * sess.d)
        elif i == 12:
            sess.stop()
        elif i == 20:
            cx, cy = masks.centroid(gt(synth30, 20))      # select again, mid-stream
            assert sess.click(cx * sess.d, cy * sess.d)
        if sess.step is not None:
            tracked.append(i)
            assert sess.step.status == "OK"
            assert masks.iou(sess.step.mask, gt(synth30, i)) > 0.8, i
        sess.render()
    csv_w.close(), jsonl_w.close()
    assert 0 in tracked and 11 in tracked and 13 not in tracked and 29 in tracked
    assert [s["frame"] for s in sess.selections] == [0, 20]
    # One CSV row per tracked frame: 0-12 (frame 12 was tracked before the
    # stop click) and 20-29; the selection frame is recorded once.
    rows = list(csv.DictReader(open(tmp_path / "t.csv")))
    assert [int(r["frame"]) for r in rows] == list(range(0, 13)) + list(range(20, 30))


def test_click_on_background_keeps_previous_state(synth30: Path) -> None:
    sess = LiveSession((640, 480), 30.0, DEFAULTS)
    flat = np.full((480, 640, 3), 128, np.uint8)
    sess.feed(0, *sess.prepare(flat))
    assert not sess.click(320 * sess.d, 240 * sess.d)
    assert sess.step is None and "leak" in sess.message
    sess.render()
