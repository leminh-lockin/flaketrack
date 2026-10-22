import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from flaketrack.config import DEFAULTS
from flaketrack.eval import labels, metrics
from flaketrack.track import InitSpec, run


@pytest.fixture(scope="module")
def run30(synth30: Path, tmp_path_factory) -> Path:
    p = json.load(open(synth30 / "init.json"))
    out = tmp_path_factory.mktemp("run30")
    run(synth30 / "video.mp4", out, InitSpec("point", point=(p["x"], p["y"])), DEFAULTS)
    return out


def test_export_writes_drafts_only(run30: Path, synth30: Path, tmp_path: Path) -> None:
    frames = labels.export(run30, synth30 / "video.mp4", 10, tmp_path)
    assert frames == [0, 10, 20]
    for f in frames:
        assert (tmp_path / f"frame_{f:06d}.png").exists()
        m = cv2.imread(str(tmp_path / f"mask_{f:06d}.png"), cv2.IMREAD_GRAYSCALE)
        assert m.shape == (480, 640) and set(np.unique(m)) <= {0, 255} and m.any()
    assert not list(tmp_path.glob("gt_*.png"))  # never writes ground truth


def test_editor_paint_erase_save(run30: Path, synth30: Path, tmp_path: Path) -> None:
    labels.export(run30, synth30 / "video.mp4", 10, tmp_path)
    ed = labels.Editor(tmp_path)
    assert ed.source == "draft" and ed.frame == 0
    before = ed.mask.sum()
    ed.stroke(10 * ed.scale, 10 * ed.scale, paint=True, start=True)
    ed.stroke(60 * ed.scale, 10 * ed.scale, paint=True)
    ed.end_stroke()
    assert ed.mask[10, 35] and ed.dirty and ed.mask.sum() > before
    ed.stroke(35 * ed.scale, 10 * ed.scale, paint=False, start=True)
    assert not ed.mask[10, 35]
    path = ed.save()
    assert path.name == "gt_000000.png" and not ed.dirty
    ed.load(1)
    assert ed.frame == 10 and ed.source == "draft"
    ed.load(0)
    assert ed.source == "gt"  # saved labels win over drafts
    ed.set_brush(+1000)
    assert ed.brush == 100
    ed.render((5, 5))


def test_metrics_against_hand_labels(run30: Path, synth30: Path, tmp_path: Path) -> None:
    labels.export(run30, synth30 / "video.mp4", 10, tmp_path)
    # Stand-in "hand labels": the synthetic truth for frames 0 and 10, and an
    # empty label for frame 20 (flake absent) to exercise that rule.
    for f in (0, 10):
        shutil.copy(synth30 / "gt_masks" / f"{f:06d}.png", tmp_path / f"gt_{f:06d}.png")
    cv2.imwrite(str(tmp_path / "gt_000020.png"), np.zeros((480, 640), np.uint8))
    res = metrics.main(["--run", str(run30), "--labels", str(tmp_path), "--montage", str(tmp_path / "w.png")])
    a = res["all"]
    assert a["frames"] == 3
    ious = {r["frame"]: r["iou"] for r in res["per_frame"]}
    assert ious[0] > 0.8 and ious[10] > 0.8 and ious[20] == 0.0  # predicted a flake that "isn't there"
    assert a["pct_iou_ge_0.5"] == pytest.approx(66.7, abs=0.1)
    assert res["worst"][0]["frame"] == 20
    assert "fps" in res and (run30 / f"eval_{tmp_path.name}.md").exists()
    assert cv2.imread(str(tmp_path / "w.png")) is not None


def test_metrics_with_no_labels(run30: Path, tmp_path: Path) -> None:
    res = metrics.evaluate(run30, labels_dir=tmp_path)
    assert res["all"] == {"frames": 0}
    assert "No labelled frames" in metrics.to_markdown(res, "x")
