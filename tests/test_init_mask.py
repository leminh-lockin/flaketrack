import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from flaketrack import init_mask, masks
from flaketrack.config import DEFAULTS
from flaketrack.init_mask import InitError


def frame0(synth: Path) -> np.ndarray:
    # Read from the encoded video, i.e. exactly what the tracker will see.
    cap = cv2.VideoCapture(str(synth / "video.mp4"))
    ok, f = cap.read()
    cap.release()
    assert ok
    return f


def gt0(synth: Path) -> np.ndarray:
    return cv2.imread(str(synth / "gt_masks" / "000000.png"), cv2.IMREAD_GRAYSCALE) > 0


def flat_frame(h=120, w=160, value=128) -> np.ndarray:
    return np.full((h, w, 3), value, np.uint8)


def test_from_point_on_synthetic(synth30: Path) -> None:
    p = json.load(open(synth30 / "init.json"))
    mask, info = init_mask.from_point(frame0(synth30), (p["x"], p["y"]), DEFAULTS)
    score = masks.iou(mask, gt0(synth30))
    assert score >= 0.8, (score, info)
    assert info["tolerance"] is not None and "failure" not in info


def test_from_point_grayscale_frame(synth30: Path) -> None:
    p = json.load(open(synth30 / "init.json"))
    grey = cv2.cvtColor(frame0(synth30), cv2.COLOR_BGR2GRAY)
    mask, info = init_mask.from_point(grey, (p["x"], p["y"]), DEFAULTS)
    assert len(info["seed_colour"]) == 3
    assert mask.shape == grey.shape


def test_from_point_uniform_background_fails_cleanly() -> None:
    # Flat image: the first tolerance floods everything -> leak -> empty mask, no GrabCut crash.
    for pt in [(80, 60), (0, 0), (159, 119)]:
        mask, info = init_mask.from_point(flat_frame(), pt, DEFAULTS)
        assert not mask.any()
        assert info["tolerance"] is None and "leak" in info["failure"]


def test_from_point_outside_frame_raises() -> None:
    with pytest.raises(InitError):
        init_mask.from_point(flat_frame(), (500, 10), DEFAULTS)


def test_grabcut_skipped_without_background_samples() -> None:
    # Mask covering the whole image: no background samples -> skip, not crash.
    img = flat_frame(30, 30)
    refined, why = init_mask._grabcut_refine(img, np.ones((30, 30), bool), DEFAULTS)
    assert refined is None and "too few samples" in why


def test_from_box_on_synthetic(synth30: Path) -> None:
    gt = gt0(synth30)
    x, y, w, h = masks.bbox(gt)
    mask, info = init_mask.from_box(frame0(synth30), (x - 6, y - 6, w + 12, h + 12), DEFAULTS)
    assert masks.iou(mask, gt) >= 0.8


def test_from_box_partly_outside_is_clipped(synth30: Path) -> None:
    f = frame0(synth30)
    H, W = f.shape[:2]
    mask, info = init_mask.from_box(f, (W - 40, H - 30, 100, 100), DEFAULTS)
    x, y, w, h = info["box_proc"]
    assert (x, y, x + w, y + h) == (W - 40, H - 30, W, H)
    assert mask.shape == (H, W)


@pytest.mark.parametrize("box", [(1000, 10, 50, 50), (-80, -80, 50, 50), (10, 10, 0, 20), (10, 10, 1, 1)])
def test_from_box_unusable_raises(box) -> None:
    with pytest.raises(InitError):
        init_mask.from_box(flat_frame(), box, DEFAULTS)


def test_from_box_whole_frame_raises() -> None:
    f = flat_frame()
    with pytest.raises(InitError, match="background"):
        init_mask.from_box(f, (0, 0, 160, 120), DEFAULTS)


def test_clip_box() -> None:
    assert init_mask.clip_box((-5, -5, 20, 20), 100, 50) == (0, 0, 15, 15)
    assert init_mask.clip_box((90, 40, 50, 50), 100, 50) == (90, 40, 10, 10)


def _write(tmp_path: Path, img: np.ndarray, name="m.png") -> Path:
    cv2.imwrite(str(tmp_path / name), img)
    return tmp_path / name


def test_from_file(tmp_path: Path) -> None:
    m = np.zeros((200, 300), np.uint8)
    m[50:100, 60:160] = 255
    mask, info = init_mask.from_file(_write(tmp_path, m), (100, 150), (200, 300))
    assert mask.shape == (100, 150)
    assert masks.bbox(mask) == (30, 25, 50, 25)


@pytest.mark.parametrize("value,dtype", [(1, np.uint8), (1, np.uint16), (40000, np.uint16)])
def test_from_file_nonzero_is_flake(tmp_path: Path, value, dtype) -> None:
    m = np.zeros((200, 300), dtype)
    m[50:100, 60:160] = value
    mask, info = init_mask.from_file(_write(tmp_path, m), (200, 300), (200, 300))
    assert masks.area(mask) == 50 * 100 and "failure" not in info


def test_from_file_colour_and_size_checks(tmp_path: Path) -> None:
    grey_as_rgb = np.zeros((200, 300, 3), np.uint8)
    grey_as_rgb[50:100, 60:160] = 255
    mask, _ = init_mask.from_file(_write(tmp_path, grey_as_rgb), (200, 300), (200, 300))
    assert mask.any()
    red = np.zeros((200, 300, 3), np.uint8)
    red[50:100, 60:160, 2] = 255
    with pytest.raises(InitError, match="channels"):
        init_mask.from_file(_write(tmp_path, red, "red.png"), (200, 300), (200, 300))
    with pytest.raises(InitError, match="video frame"):
        init_mask.from_file(_write(tmp_path, grey_as_rgb, "g.png"), (100, 100), (100, 100))


def test_from_file_empty_flagged(tmp_path: Path) -> None:
    mask, info = init_mask.from_file(_write(tmp_path, np.zeros((20, 30), np.uint8)), (20, 30), (20, 30))
    assert not mask.any() and info["failure"]
