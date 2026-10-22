"""GUI state logic, driven without opening a window."""
import json
from pathlib import Path

import cv2
import numpy as np

from flaketrack import masks
from flaketrack.config import DEFAULTS
from flaketrack.gui import MAX_H, MAX_W, Selection


def frame0(synth: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(synth / "video.mp4"))
    ok, f = cap.read()
    cap.release()
    return f


def big_frame() -> np.ndarray:
    """2000x1500 frame with one dark flake centred at (1000, 700) full-res."""
    rng = np.random.default_rng(0)
    img = np.full((1500, 2000, 3), (150, 120, 170), np.float32) + rng.normal(0, 2, (1500, 2000, 3))
    cv2.circle(img, (1000, 700), 90, (120, 95, 135), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_display_fits_and_click_uses_full_res_coords(tmp_path: Path) -> None:
    sel = Selection(big_frame(), DEFAULTS)
    h, w = sel.display.shape[:2]
    assert w <= MAX_W and h <= MAX_H
    sel.click(1000 * sel.d, 700 * sel.d)
    assert sel.ready and sel.info["tolerance_auto"]
    assert abs(sel.area_full_px() - np.pi * 90 ** 2) / (np.pi * 90 ** 2) < 0.1
    rec = sel.save(tmp_path)
    assert rec["kind"] == "point" and rec["args"][0] == "--init-point"
    assert abs(rec["point"][0] - 1000) < 2 and abs(rec["point"][1] - 700) < 2
    saved = json.load(open(tmp_path / "init.json"))
    assert saved == rec
    m = cv2.imread(str(tmp_path / "init_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    assert m.shape == (1500, 2000) and m[700, 1000]


def test_tolerance_keys_step_the_ladder_and_point_to_mask(synth30: Path, tmp_path: Path) -> None:
    sel = Selection(frame0(synth30), DEFAULTS)
    p = json.load(open(synth30 / "init.json"))
    sel.click(p["x"] * sel.d, p["y"] * sel.d)
    auto = sel.info["tolerance"]
    sel.step_tolerance(-1)
    ladder = DEFAULTS["init"]["tolerances"]
    assert sel.tolerance == ladder[ladder.index(auto) - 1]
    assert not sel.info["tolerance_auto"]
    rec = sel.save(tmp_path)
    # A manual tolerance is not reproducible with --init-point; the record says so.
    assert rec["args"][0] == "--init-mask" and not rec["tolerance_auto"]


def test_box_mode_and_reset(synth30: Path) -> None:
    sel = Selection(frame0(synth30), DEFAULTS)
    gt = cv2.imread(str(synth30 / "gt_masks" / "000000.png"), cv2.IMREAD_GRAYSCALE) > 0
    x, y, w, h = masks.bbox(gt)
    sel.start_box()
    sel.drag((x - 6) * sel.d, (y - 6) * sel.d, (x + w + 6) * sel.d, (y + h + 6) * sel.d)
    assert sel.mode == "box" and sel.ready
    assert masks.iou(masks.scale_mask(sel.mask, gt.shape), gt) > 0.8
    sel.render()
    sel.reset()
    assert sel.mask is None and sel.mode == "point"


def test_click_on_background_reports_failure() -> None:
    flat = np.full((300, 400, 3), 128, np.uint8)
    sel = Selection(flat, DEFAULTS)
    sel.click(200 * sel.d, 150 * sel.d)
    assert not sel.ready and "leak" in sel.message
    sel.render()  # must not crash with no mask
