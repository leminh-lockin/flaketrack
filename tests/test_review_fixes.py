"""End-to-end regressions for the tracking-identity review findings.

Each scenario is a short PNG sequence (OpenCV reads it as a video) built by
shifting one textured scene, so the substrate gives scene motion and the
ground truth is exact.
"""

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from flaketrack import motion
from flaketrack.config import DEFAULTS
from flaketrack.track import InitSpec, confidence, run

H, W = 240, 320


def substrate(seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), (150, 120, 170), np.float32)
    img *= 1 + cv2.GaussianBlur(rng.normal(0, 0.08, (H, W)).astype(np.float32), (0, 0), 2.5)[..., None]
    return img


def add_flake(img: np.ndarray, cx: float, cy: float, contrast=-0.18) -> np.ndarray:
    poly = np.array([[cx - 20, cy - 15], [cx + 18, cy - 18], [cx + 22, cy + 12], [cx - 15, cy + 20]])
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(poly * 16).astype(np.int32)], 1, shift=4)
    out = img.copy()
    out[m > 0] *= 1 + contrast
    return out


def write_seq(d: Path, frames: list[np.ndarray]) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    for i, f in enumerate(frames):
        noisy = f + rng.normal(0, 1.0, f.shape)
        cv2.imwrite(str(d / f"f{i:03d}.png"), np.clip(noisy, 0, 255).astype(np.uint8))
    return d / "f%03d.png"


def shifted(img: np.ndarray, dx: float, dy: float = 0.0) -> np.ndarray:
    return cv2.warpAffine(img, motion.translation(dx, dy), (W, H), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT)


def rows(out: Path) -> list[dict]:
    return list(csv.DictReader(open(out / "track.csv")))


def test_vanished_flake_not_handed_to_identical_neighbour(tmp_path: Path) -> None:
    # Target at x=120, identical neighbour 48 px to the right. The target is
    # removed at frame 4 (e.g. lifted by the stamp); the scene does not move.
    both = add_flake(add_flake(substrate(), 120, 120), 168, 120)
    only_neighbour = add_flake(substrate(), 168, 120)
    seq = write_seq(tmp_path / "seq", [both] * 4 + [only_neighbour] * 26)
    out = tmp_path / "run"
    run(seq, out, InitSpec("point", point=(120, 120)), DEFAULTS, refiner="classical")
    r = rows(out)
    assert r[0]["status"] == "OK"
    for row in r[4:]:
        if row["status"] == "OK":
            assert abs(float(row["cx"]) - 120) < 10, f"frame {row['frame']} jumped to the neighbour"
    assert r[-1]["status"] == "LOST"


def test_subpixel_motion_survives_motion_only_mode(tmp_path: Path) -> None:
    # 0.4 px/frame: re-rastering the prediction every frame would never move it.
    base = add_flake(substrate(), 120, 120)
    seq = write_seq(tmp_path / "seq", [shifted(base, 0.4 * k) for k in range(11)])
    out = tmp_path / "run"
    run(seq, out, InitSpec("point", point=(120, 120)), DEFAULTS, refiner="none")
    r = rows(out)
    assert float(r[-1]["cx"]) - float(r[0]["cx"]) == pytest.approx(4.0, abs=0.6)


def test_flake_leaving_and_reentering_frame_is_reacquired(tmp_path: Path) -> None:
    # The stage pushes the flake off the left edge, holds long enough for the
    # track to go LOST, and brings it back: the off-image prediction must ride
    # on scene motion and recover (LOST -> OK) when the flake returns.
    big = add_flake(substrate(), 60, 120)
    xs = [0] * 3 + [-15 * k for k in range(1, 9)] + [-120] * 14 + [-120 + 15 * k for k in range(1, 9)] + [0] * 8
    seq = write_seq(tmp_path / "seq", [shifted(big, x) for x in xs])
    out = tmp_path / "run"
    run(seq, out, InitSpec("point", point=(60, 120)), DEFAULTS, refiner="classical")
    r = rows(out)
    off = [i for i, x in enumerate(xs) if 60 + x < -25]
    assert all(r[i]["status"] != "OK" for i in off), "OK outline while the flake is out of frame"
    assert any(row["status"] == "LOST" for row in r)
    last = r[-1]
    assert last["status"] == "OK", [row["status"] for row in r]
    assert abs(float(last["cx"]) - 61) < 4 and abs(float(last["cy"]) - 121) < 4


def test_failed_refinement_is_not_agreement() -> None:
    m = np.zeros((50, 50), bool)
    m[10:30, 10:30] = True
    res = motion.MotionResult(motion.IDENTITY, 1.0, "ecc", True, None)
    assert confidence(m, m, "failed", 400.0, res, DEFAULTS)[0] == 0.0
    assert confidence(m, m, "skipped", 400.0, res, DEFAULTS)[0] == pytest.approx(1.0)
    assert confidence(m, m, "off", 400.0, res, DEFAULTS)[0] == pytest.approx(1.0)


@pytest.mark.parametrize("size", [(64, 48), (65, 47), (81, 33)])
def test_coarse_warp_conversion_is_exact(size) -> None:
    w, h = size
    small = (w // 2, h // 2)
    g = cv2.getRotationMatrix2D((20, 15), 7.0, 1.0)
    g[:, 2] += (3.2, -1.7)
    down = motion.resize_transform((w, h), small)
    up = motion.resize_transform(small, (w, h))
    np.testing.assert_allclose(motion.conjugate(motion.conjugate(g, down), up), g, atol=1e-9)
    # A point mapped full -> small -> warped -> full equals the full-res warp.
    p = np.array([10.0, 20.0])
    ps = down[:, :2] @ p + down[:, 2]
    gs = motion.conjugate(g, down)
    back = up[:, :2] @ (gs[:, :2] @ ps + gs[:, 2]) + up[:, 2]
    np.testing.assert_allclose(back, g[:, :2] @ p + g[:, 2], atol=1e-9)
