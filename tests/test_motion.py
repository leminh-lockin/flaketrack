import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from flaketrack import masks, motion
from flaketrack.config import DEFAULTS, deep_merge
from flaketrack.eval.metrics import evaluate
from flaketrack.track import InitSpec, run


def textured(h=200, w=240, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (150, 120, 170), np.float32)
    img *= 1 + cv2.GaussianBlur(rng.normal(0, 0.05, (h, w)).astype(np.float32), (0, 0), 3)[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def scene_with_flake(m: np.ndarray, seed=0) -> tuple[np.ndarray, np.ndarray]:
    """Textured substrate + a dark polygon flake, both moved by `m` (2x3)."""
    h, w = 200, 240
    poly = np.array([[100, 80], [140, 75], [155, 110], [130, 135], [98, 120]], np.float64)
    bg = cv2.warpAffine(textured(h, w, seed), m, (w, h), borderMode=cv2.BORDER_REFLECT)
    p = (poly @ m[:, :2].T + m[:, 2])
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(p * 16).astype(np.int32)], 1, shift=4)
    img = bg.astype(np.float32)
    img[mask > 0] *= 0.8
    return np.clip(img, 0, 255).astype(np.uint8), mask > 0


def rigid(dx: float, dy: float, deg: float, about=(127, 104)) -> np.ndarray:
    r = cv2.getRotationMatrix2D(about, -deg, 1.0)  # OpenCV angle is CCW; ours is y-down atan2
    r[:, 2] += (dx, dy)
    return r


def test_transform_helpers() -> None:
    g = rigid(3, -2, 5)
    o = (40, 30)
    np.testing.assert_allclose(motion.roi_to_global(motion.global_to_roi(g, o), o), g, atol=1e-12)
    np.testing.assert_allclose(motion.compose(g, motion.IDENTITY), g)
    assert motion.rotation_deg(g) == pytest.approx(5, abs=1e-9)
    m = np.zeros((50, 50), bool)
    m[10:20, 10:20] = True
    assert masks.bbox(motion.warp_mask(m, motion.translation(5, 3))) == (15, 13, 10, 10)


@pytest.mark.parametrize("dx,dy,deg", [(0, 0, 0), (4.3, -2.7, 0), (-6, 5, 2.0), (2, 1, -3.0)])
def test_estimate_recovers_rigid_motion(dx, dy, deg) -> None:
    prev, mask = scene_with_flake(motion.IDENTITY)
    g = rigid(dx, dy, deg)
    cur, cur_mask = scene_with_flake(g)
    res = motion.estimate(prev, cur, mask, motion.IDENTITY, DEFAULTS)
    assert res.reliable and res.method == "ecc"
    pred = motion.warp_mask(mask, res.step)
    assert masks.iou(pred, cur_mask) > 0.9
    assert motion.rotation_deg(res.step) == pytest.approx(deg, abs=0.3)


def test_duplicate_frame_with_velocity_guess() -> None:
    # Real clips repeat frames during stage moves; a 7 px velocity guess must
    # not stop ECC finding zero motion.
    prev, mask = scene_with_flake(motion.IDENTITY)
    res = motion.estimate(prev, prev.copy(), mask, motion.translation(0, -7), DEFAULTS)
    assert res.reliable
    assert motion.point_shift(res.step, masks.centroid(mask)) < 0.3


def test_phase_no_odd_size_bias() -> None:
    a = cv2.GaussianBlur(np.random.default_rng(0).random((121, 161)).astype(np.float32), (0, 0), 2)
    resp, t = motion._phase(a, a.copy())
    assert abs(t[0, 2]) < 1e-3 and abs(t[1, 2]) < 1e-3


def test_large_step_is_unreliable() -> None:
    prev, mask = scene_with_flake(motion.IDENTITY)
    cur, _ = scene_with_flake(rigid(12, 0, 0))
    cfg = deep_merge(DEFAULTS, {"motion": {"max_step_frac": 0.1, "max_step_px": 5}})  # limit 5.7 px
    guess = motion.translation(1, 1)
    res = motion.estimate(prev, cur, mask, guess, cfg)
    assert not res.reliable and "step" in res.note
    np.testing.assert_array_equal(res.step, guess)  # caller coasts on the guess


def test_empty_mask_is_unreliable() -> None:
    prev, _ = scene_with_flake(motion.IDENTITY)
    res = motion.estimate(prev, prev, np.zeros(prev.shape[:2], bool), motion.IDENTITY, DEFAULTS)
    assert not res.reliable and res.method == "none"


def test_motion_only_tracking_before_contact(synth300: Path, tmp_path: Path) -> None:
    p = json.load(open(synth300 / "init.json"))
    out = tmp_path / "run"
    run(synth300 / "video.mp4", out, InitSpec("point", point=(p["x"], p["y"])), DEFAULTS,
        debug=True, max_frames=180, refiner="none")
    res = evaluate(out, synth300)
    assert res["before_contact"]["frames"] == 180
    assert res["before_contact"]["mean_iou"] >= 0.85, res
    lines = (out / "debug" / "motion.csv").read_text().splitlines()
    assert len(lines) == 1 + 179
    assert (out / "debug" / "motion.mp4").exists()
