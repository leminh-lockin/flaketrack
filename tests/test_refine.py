import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from flaketrack import masks, motion
from flaketrack.config import DEFAULTS
from flaketrack.eval.metrics import evaluate
from flaketrack.refine import ClassicalRefiner, NoneRefiner, make_refiner
from flaketrack.track import InitSpec, StatusMachine, confidence, frame_ranges, run


# ---------------------------------------------------------------- unit

def flake_scene(contrast: float, seed=0) -> tuple[np.ndarray, np.ndarray]:
    """Noisy substrate with one polygon flake of the given relative contrast."""
    rng = np.random.default_rng(seed)
    h, w = 160, 200
    img = np.full((h, w, 3), (150, 120, 170), np.float32)
    poly = np.array([[80, 50], [125, 45], [140, 85], [110, 115], [75, 95]], np.int32)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [poly], 1)
    img[m > 0] *= 1 + contrast
    img += rng.normal(0, 2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), m > 0


@pytest.mark.parametrize("contrast", [-0.06, +0.08])
def test_classical_refiner_fixes_offset_prediction(contrast) -> None:
    # Both signs: after stamp contact the flake flips from darker to brighter.
    img, truth = flake_scene(contrast)
    predicted = motion.warp_mask(truth, motion.translation(3, -2))
    r = ClassicalRefiner(DEFAULTS)
    r.init(img, truth)
    refined, info = r.update(img, predicted)
    assert info["status"] == "refined"
    assert masks.iou(refined, truth) > masks.iou(predicted, truth)
    assert masks.iou(refined, truth) > 0.9


def test_refiner_every_n_and_none() -> None:
    img, truth = flake_scene(-0.06)
    cfg = {**DEFAULTS, "refine": {**DEFAULTS["refine"], "every": 2}}
    r = ClassicalRefiner(cfg)
    r.init(img, truth)
    _, i1 = r.update(img, truth)
    _, i2 = r.update(img, truth)
    assert (i1["status"], i2["status"]) == ("skipped", "refined")
    m, info = NoneRefiner().update(img, truth)
    assert m is truth and info["status"] == "off"
    with pytest.raises(ValueError):
        make_refiner("sam2", DEFAULTS)


def test_confidence_is_a_product() -> None:
    a = np.zeros((50, 50), bool)
    a[10:30, 10:30] = True
    res = motion.MotionResult(motion.IDENTITY, 0.9, "ecc", True, None)
    c, parts = confidence(a, a, "refined", ref_area=800.0, res=res, cfg=DEFAULTS)  # area 400 vs 800
    assert parts == {"iou": 1.0, "area": 0.5, "motion": 0.9, "anchor": 1.0}
    assert c == pytest.approx(0.45)
    bad = motion.MotionResult(motion.IDENTITY, 0.9, "ecc", False, None)
    assert confidence(a, a, "refined", 400.0, bad, DEFAULTS)[0] == 0.0


def test_confidence_rejects_slow_drift_from_selection_area() -> None:
    # Each frame agrees with the last (iou 1, area vs the drifting EMA 1), but
    # the mask is half the selected flake: a rigid flake cannot do that.
    a = np.zeros((50, 50), bool)
    a[10:30, 10:30] = True
    res = motion.MotionResult(motion.IDENTITY, 0.9, "ecc", True, None)
    sel = np.zeros_like(a)
    sel[10:30, 10:50] = True                                   # selected flake: twice the size
    c, parts = confidence(a, a, "refined", 400.0, res, DEFAULTS, selection=sel)
    assert parts["anchor"] == 0.0 and c == 0.0
    sel[:] = False
    sel[10:30, 10:31] = True                                   # 1 px off: fine
    c, parts = confidence(a, a, "refined", 400.0, res, DEFAULTS, selection=sel)
    assert parts["anchor"] == 1.0 and c == pytest.approx(0.9)


def test_status_machine() -> None:
    sm = StatusMachine(DEFAULTS)  # ok 0.6, lost_after 15, recover 3
    assert sm.step(0.9) == ("OK", True)
    assert sm.step(0.1) == ("LOW", False)
    assert sm.step(0.9) == ("OK", True)                  # LOW recovers immediately
    statuses = [sm.step(0.1)[0] for _ in range(16)]
    assert statuses[:15] == ["LOW"] * 15 and statuses[15] == "LOST"  # 16th bad frame
    # Nothing is accepted while LOST, not even good frames, until the
    # recovery streak completes; a bad frame resets the streak.
    assert sm.step(0.9) == ("LOST", False)
    assert sm.step(0.9) == ("LOST", False)
    assert sm.step(0.1) == ("LOST", False)
    assert [sm.step(0.9) for _ in range(3)] == [("LOST", False), ("LOST", False), ("OK", True)]


def test_frame_ranges() -> None:
    s = ["OK", "LOW", "LOW", "OK", "LOST", "LOST", "LOW"]
    assert frame_ranges(s, "LOW") == [[1, 2], [6, 6]]
    assert frame_ranges(s, "LOST") == [[4, 5]]
    assert frame_ranges(s, "OK") == [[0, 0], [3, 3]]


# ---------------------------------------------------------------- synthetic, full clip

@pytest.fixture(scope="module")
def classical_run(synth300: Path, tmp_path_factory) -> Path:
    p = json.load(open(synth300 / "init.json"))
    out = tmp_path_factory.mktemp("classical")
    run(synth300 / "video.mp4", out, InitSpec("point", point=(p["x"], p["y"])), DEFAULTS,
        debug=True, refiner="classical")
    return out


def test_synthetic_full_clip_accuracy(classical_run: Path, synth300: Path) -> None:
    res = evaluate(classical_run, synth300)
    assert res["all"]["frames"] == 300
    assert res["all"]["mean_iou"] >= 0.85, res
    assert res["after_contact"]["mean_iou"] >= 0.75, res
    assert res["before_contact"]["status"]["LOST"] == 0, res


def test_synthetic_never_jumps_to_distractor(classical_run: Path, synth300: Path) -> None:
    gt = {int(r["frame"]): r for r in csv.DictReader(open(synth300 / "gt.csv"))}
    for r in csv.DictReader(open(classical_run / "track.csv")):
        if r["status"] != "OK":
            continue
        g = gt[int(r["frame"])]
        d = np.hypot(float(r["cx"]) - float(g["cx"]), float(r["cy"]) - float(g["cy"]))
        assert d <= 15, (r["frame"], d)


def test_debug_outputs_and_ranges(classical_run: Path) -> None:
    for name in ["confidence.png", "confidence.csv", "refine.mp4", "motion.mp4", "motion.csv"]:
        assert (classical_run / "debug" / name).exists(), name
    s = json.load(open(classical_run / "summary.json"))
    assert s["refiner"] == "classical"
    assert isinstance(s["low_ranges"], list) and isinstance(s["lost_ranges"], list)
