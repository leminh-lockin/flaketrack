import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from flaketrack.eval.synthetic import generate

N_FRAMES = 300


@pytest.fixture(scope="module")
def synth_dir(synth300: Path) -> Path:
    return synth300


def test_files_exist(synth_dir: Path) -> None:
    for name in ["video.mp4", "gt.csv", "init.json", "gt_masks"]:
        assert (synth_dir / name).exists(), name
    assert len(list((synth_dir / "gt_masks").glob("*.png"))) == N_FRAMES
    cap = cv2.VideoCapture(str(synth_dir / "video.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == N_FRAMES
    cap.release()


def test_gt_masks_nonempty(synth_dir: Path) -> None:
    for png in sorted((synth_dir / "gt_masks").glob("*.png")):
        m = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
        assert m.shape == (480, 640)
        assert set(np.unique(m)) <= {0, 255}
        assert (m > 0).sum() > 500, png.name


def test_gt_csv_matches_masks(synth_dir: Path) -> None:
    rows = list(csv.DictReader(open(synth_dir / "gt.csv")))
    assert len(rows) == N_FRAMES
    m = cv2.imread(str(synth_dir / "gt_masks" / "000180.png"), cv2.IMREAD_GRAYSCALE)
    assert int(rows[180]["area_px"]) == int((m > 0).sum())
    assert rows[179]["contact"] == "0" and rows[180]["contact"] == "1"


def test_init_point_inside_first_mask(synth_dir: Path) -> None:
    init = json.load(open(synth_dir / "init.json"))
    m = cv2.imread(str(synth_dir / "gt_masks" / "000000.png"), cv2.IMREAD_GRAYSCALE)
    assert m[init["y"], init["x"]] == 255


def test_reproducible(tmp_path: Path) -> None:
    a = generate(tmp_path / "a", seed=3, n_frames=5)
    b = generate(tmp_path / "b", seed=3, n_frames=5)
    a.pop("params"), b.pop("params")
    assert a == b
    for i in range(5):
        ma = cv2.imread(str(tmp_path / "a" / "gt_masks" / f"{i:06d}.png"))
        mb = cv2.imread(str(tmp_path / "b" / "gt_masks" / f"{i:06d}.png"))
        assert np.array_equal(ma, mb)


def test_odd_size_rejected(tmp_path: Path) -> None:
    from flaketrack.eval.synthetic import SynthParams
    with pytest.raises(ValueError, match="even"):
        generate(tmp_path / "odd", n_frames=2, params=SynthParams(width=641))
    assert not (tmp_path / "odd").exists()


def test_sink_aborted_on_error(tmp_path: Path, monkeypatch) -> None:
    import flaketrack.eval.synthetic as synth

    calls = []
    real = synth.VideoSink.abort
    monkeypatch.setattr(synth.VideoSink, "abort", lambda self: (calls.append(1), real(self)))
    monkeypatch.setattr(synth, "interior_point", lambda m: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        generate(tmp_path / "x", n_frames=2)
    assert calls == [1]
