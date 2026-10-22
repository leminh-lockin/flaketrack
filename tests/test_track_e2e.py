import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from flaketrack import masks
from flaketrack.cli import main
from flaketrack.config import DEFAULTS, deep_merge, load_config
from flaketrack.track import frame_row
from flaketrack.video_io import CSV_COLUMNS


def run_cli(video: Path, out: Path, *extra: str) -> int:
    return main(["track", "--video", str(video), "--out", str(out), *extra])


def video_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def test_end_to_end_synthetic(synth30: Path, tmp_path: Path) -> None:
    p = json.load(open(synth30 / "init.json"))
    out = tmp_path / "run"
    assert run_cli(synth30 / "video.mp4", out, "--init-point", str(p["x"]), str(p["y"]), "--debug") == 0

    rows = list(csv.DictReader(open(out / "track.csv")))
    assert len(rows) == 30
    assert list(rows[0].keys()) == CSV_COLUMNS
    lines = [json.loads(l) for l in (out / "masks.jsonl").read_text().splitlines()]
    assert len(lines) == 30
    # Every frame that claims an outline must actually overlap the flake.
    for row, rec in zip(rows, lines):
        gt = cv2.imread(str(synth30 / "gt_masks" / f"{rec['frame']:06d}.png"), cv2.IMREAD_GRAYSCALE) > 0
        if row["status"] == "LOST":
            assert rec["polygons"] == [] and row["cx"] == ""
        else:
            assert masks.iou(masks.from_polygons(rec["polygons"], gt.shape), gt) >= 0.8, rec["frame"]
    assert rows[0]["status"] == "OK"

    gt_row = next(csv.DictReader(open(synth30 / "gt.csv")))
    assert float(rows[0]["cx"]) == pytest.approx(float(gt_row["cx"]), abs=1.5)
    assert float(rows[0]["cy"]) == pytest.approx(float(gt_row["cy"]), abs=1.5)

    assert video_frames(out / "tracked.mp4") == 30
    summary = json.load(open(out / "summary.json"))
    assert summary["frames"] == 30
    assert sum(summary["counts"].values()) == 30
    assert (out / "debug" / "frame0_init.png").exists()


def test_max_frames(synth30: Path, tmp_path: Path) -> None:
    p = json.load(open(synth30 / "init.json"))
    out = tmp_path / "run"
    run_cli(synth30 / "video.mp4", out, "--init-point", str(p["x"]), str(p["y"]), "--max-frames", "7")
    assert len(list(csv.DictReader(open(out / "track.csv")))) == 7
    assert len((out / "masks.jsonl").read_text().splitlines()) == 7
    assert video_frames(out / "tracked.mp4") == 7


@pytest.fixture(scope="module")
def odd_large_clip(tmp_path_factory) -> tuple[Path, np.ndarray]:
    """5 frames of 1923x1285 (odd, > 960 so it is downscaled) with one clear
    flake whose full-res mask is known exactly."""
    d = tmp_path_factory.mktemp("odd")
    W, H = 1923, 1285
    rng = np.random.default_rng(1)
    poly = np.array([[1300, 900], [1460, 870], [1530, 1010], [1420, 1130], [1290, 1060]], np.int32)
    gt = np.zeros((H, W), np.uint8)
    cv2.fillPoly(gt, [poly], 1)
    base = np.full((H, W, 3), (150, 120, 170), np.float32)
    base[gt > 0] *= 0.8
    # PNG sequence: OpenCV's video writers truncate odd sizes, image sequences don't.
    for i in range(5):
        cv2.imwrite(str(d / f"f{i:03d}.png"), np.clip(base + rng.normal(0, 2, base.shape), 0, 255).astype(np.uint8))
    path = d / "f%03d.png"
    cap = cv2.VideoCapture(str(path))
    assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (W, H)
    cap.release()
    return path, gt > 0


def test_end_to_end_odd_size_full_res_coordinates(odd_large_clip, tmp_path: Path) -> None:
    path, gt = odd_large_clip
    out = tmp_path / "run"
    assert run_cli(path, out, "--init-point", "1410", "1000") == 0

    row = next(csv.DictReader(open(out / "track.csv")))
    gx, gy = masks.centroid(gt)
    assert float(row["cx"]) == pytest.approx(gx, abs=1.5)
    assert float(row["cy"]) == pytest.approx(gy, abs=1.5)
    assert float(row["area_px"]) == pytest.approx(masks.area(gt), rel=0.03)
    bx, by, bw, bh = masks.bbox(gt)
    assert abs(int(row["bbox_x"]) - bx) <= 3 and abs(int(row["bbox_y"]) - by) <= 3
    assert abs(int(row["bbox_w"]) - bw) <= 4 and abs(int(row["bbox_h"]) - bh) <= 4

    first = json.loads((out / "masks.jsonl").read_text().splitlines()[0])
    assert masks.iou(masks.from_polygons(first["polygons"], gt.shape), gt) >= 0.95

    summary = json.load(open(out / "summary.json"))
    assert summary["processing_size"] == [960, 641]
    vw, vh = summary["video_size"]
    assert vw % 2 == 0 and vh % 2 == 0
    assert video_frames(out / "tracked.mp4") == 5


def test_frame_row_uses_per_axis_scale() -> None:
    m = np.zeros((50, 100), bool)
    m[10:20, 20:40] = True  # proc bbox (20, 10, 20, 10), centroid (29.5, 14.5)
    row = frame_row(0, 10.0, m, (0.5, 0.125), 1.0, "OK")
    assert row["cx"] == pytest.approx((29.5 + 0.5) * 2 - 0.5)
    assert row["cy"] == pytest.approx((14.5 + 0.5) * 8 - 0.5)
    assert row["area_px"] == pytest.approx(200 * 2 * 8)
    assert (row["bbox_x"], row["bbox_y"], row["bbox_w"], row["bbox_h"]) == (40, 80, 40, 80)
    # 20x10 wide in processing px, 40x80 tall at full res: the axis flips to vertical.
    assert abs(row["angle_deg"]) == pytest.approx(90, abs=1)


def test_init_failure_exits_cleanly(tmp_path: Path) -> None:
    flat = tmp_path / "flat.avi"
    w = cv2.VideoWriter(str(flat), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    for _ in range(3):
        w.write(np.full((120, 160, 3), 128, np.uint8))
    w.release()
    out = tmp_path / "run"
    assert run_cli(flat, out, "--init-point", "80", "60") == 3
    # The overlay writer was aborted: no half-written video left behind.
    assert not any(p.suffix == ".mp4" for p in out.iterdir())


def test_gui_cancel_and_accept(synth30: Path, tmp_path: Path, monkeypatch) -> None:
    import flaketrack.gui as gui
    monkeypatch.setattr(gui, "select", lambda frame, cfg, out: None)
    assert run_cli(synth30 / "video.mp4", tmp_path / "a", "--gui") == 2
    p = json.load(open(synth30 / "init.json"))
    rec = {"kind": "point", "point": [p["x"], p["y"]], "tolerance_auto": True, "args": []}
    monkeypatch.setattr(gui, "select", lambda frame, cfg, out: rec)
    assert run_cli(synth30 / "video.mp4", tmp_path / "b", "--gui", "--max-frames", "3") == 0
    assert len(list(csv.DictReader(open(tmp_path / "b" / "track.csv")))) == 3


def test_config_yaml_mirrors_defaults() -> None:
    assert load_config(Path(__file__).parents[1] / "config.yaml") == DEFAULTS


def test_config_rejects_unknown_key() -> None:
    with pytest.raises(KeyError):
        deep_merge(DEFAULTS, {"init": {"tolerance": 3}})
