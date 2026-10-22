import cv2
import numpy as np
import pytest

from flaketrack.config import DEFAULTS, deep_merge
from flaketrack.preprocess import axis_scales, ensure_bgr_u8, processing_size
from flaketrack.video_io import OverlayWriter, even_video_size


@pytest.mark.parametrize("img", [
    np.full((7, 9), 200, np.uint8),
    np.full((7, 9, 1), 200, np.uint8),
    np.full((7, 9, 4), 200, np.uint8),
    np.full((7, 9), 51400, np.uint16),
    np.full((7, 9, 3), 200 / 255, np.float32),
])
def test_ensure_bgr_u8(img) -> None:
    out = ensure_bgr_u8(img)
    assert out.dtype == np.uint8 and out.shape == (7, 9, 3)
    assert abs(int(out[0, 0, 0]) - 200) <= 1


def test_ensure_bgr_u8_rejects_ambiguous() -> None:
    with pytest.raises(ValueError):
        ensure_bgr_u8(np.full((4, 4, 3), 3.0, np.float32))
    with pytest.raises(TypeError):
        ensure_bgr_u8(np.zeros((4, 4, 3), np.int32))


def test_processing_size_and_axis_scales() -> None:
    assert processing_size(5440, 3648, 960) == (960, 644)
    sx, sy = axis_scales((5440, 3648), (960, 644))
    assert sx == pytest.approx(960 / 5440) and sy == pytest.approx(644 / 3648)
    assert processing_size(640, 480, 960) == (640, 480)  # never upscales


@pytest.mark.parametrize("w,h,cap,expected", [
    (641, 481, 0, (640, 480)), (640, 480, 1920, (640, 480)),
    (5440, 3648, 1920, (1920, 1288)), (5441, 3649, 1921, (1920, 1288)), (1923, 1285, 1920, (1920, 1282)),
])
def test_even_video_size(w, h, cap, expected) -> None:
    assert even_video_size(w, h, cap) == expected


def test_writer_odd_size_grey_and_16bit(tmp_path) -> None:
    cfg = deep_merge(DEFAULTS, {"output": {"video_max_side": 0}})
    path = tmp_path / "v.mp4"
    with OverlayWriter(path, 10, (161, 121), cfg) as w:
        w.write(np.full((121, 161), 100, np.uint8), [[(10, 10), (60, 10), (60, 60)]], "OK", 0)
        w.write(np.full((121, 161, 3), 30000, np.uint16), [], "LOST", 1)
        w.write(np.full((121, 161, 3), 100, np.uint8), [], "LOW", 2)
    cap = cv2.VideoCapture(str(path))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (160, 120)
    cap.release()


def test_writer_abort_removes_partial(tmp_path) -> None:
    path = tmp_path / "v.mp4"
    with pytest.raises(RuntimeError):
        with OverlayWriter(path, 10, (64, 48), DEFAULTS) as w:
            w.write(np.zeros((48, 64, 3), np.uint8), [], "OK", 0)
            raise RuntimeError("boom")
    assert list(tmp_path.iterdir()) == []
