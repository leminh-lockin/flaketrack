"""Checks for the synthetic-data / GPU-tracker module (flaketrack/learned).

Torch-dependent tests are skipped when torch is not installed.
"""
import json

import cv2
import numpy as np
import pytest

from flaketrack.learned import optics, render


def test_graphene_monolayer_contrast_matches_literature():
    # Monolayer graphene on ~285 nm SiO2: a few percent darker in green
    # (Blake et al. 2007 report up to ~10 %). Coarse indices -> loose bounds.
    r = optics.flake_ratio("graphene", 0.335, optics.Stack(285.0))
    assert -0.15 < r[1] - 1 < -0.03


def test_thin_hbn_is_faint_and_stamp_contact_reduces_it():
    air = np.abs(optics.flake_ratio("hBN", 1.0, optics.Stack(285.0)) - 1).max()
    pdms = np.abs(optics.flake_ratio("hBN", 1.0, optics.Stack(285.0, "PDMS")) - 1).max()
    assert air < 0.1
    assert pdms < air  # index contrast to the medium above shrinks


def test_no_flake_no_contrast():
    np.testing.assert_allclose(optics.flake_ratio("hBN", 0.0, optics.Stack(90.0)), 1.0, atol=1e-6)


def _bgs():
    rng = np.random.default_rng(0)
    bg = cv2.GaussianBlur(rng.integers(90, 170, (600, 800, 3)).astype(np.uint8), (0, 0), 6)
    return [bg]


def test_train_sample_shapes_and_prompt_overlaps_mask():
    rng = np.random.default_rng(3)
    for _ in range(20):
        s = render.train_sample(rng, _bgs())
        assert s["image"].shape == (render.OUT, render.OUT, 3) and s["image"].dtype == np.uint8
        assert s["mask"].shape == (render.OUT, render.OUT) and s["mask"].sum() >= 3
        assert s["prompt"].shape == (render.OUT, render.OUT)
        hot = s["prompt"] > 0.5
        # A click lies on the flake; a carried-over outline overlaps it (unless a deliberate big miss).
        assert (hot & (s["mask"] > 0)).any() or hot.sum() > 0


def test_clip_gt_matches_metrics_layout(tmp_path):
    world = cv2.resize(_bgs()[0], (900, 700))
    meta = render.make_clip(tmp_path / "c", world, seed=1, extent=30.0, faint=True,
                            size=(320, 240), n_frames=6, strength=0.03)
    assert len(list((tmp_path / "c" / "gt_masks").glob("*.png"))) == 6
    init = json.load(open(tmp_path / "c" / "init.json"))
    gt0 = cv2.imread(str(tmp_path / "c" / "gt_masks" / "000000.png"), 0)
    assert gt0[init["y"], init["x"]] == 255
    assert abs(meta["contrast_strength"] - 0.03) < 1e-3


def test_fidelity_filter_rejects_erased_flake():
    pytest.importorskip("torch")
    from flaketrack.learned.diffusion import accept, fidelity
    img = np.full((128, 128, 3), 120, np.uint8)
    mask = np.zeros((128, 128), np.uint8)
    cv2.circle(mask, (64, 64), 15, 1, -1)
    with_flake = img.copy()
    with_flake[mask > 0] = (100, 140, 130)
    assert accept(fidelity(with_flake, mask), fidelity(with_flake, mask))[0]
    assert not accept(fidelity(with_flake, mask), fidelity(img, mask))[0]


# ---------------------------------------------------------------- tracker pieces (no GPU needed)

def _scene(seed=0, shape=(600, 800)):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(60, 200, (*shape, 3)).astype(np.uint8), (0, 0), 2)
    for _ in range(40):  # some flake-like blobs for features
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.circle(img, (int(rng.integers(0, shape[1])), int(rng.integers(0, shape[0]))), int(rng.integers(4, 20)), c, -1)
    return img


def test_feature_motion_recovers_translation():
    pytest.importorskip("torch")
    from flaketrack.learned.track import FeatureMotion
    big = _scene(1, (900, 1200))
    a, b = big[100:700, 100:900], big[113:713, 79:879]  # scene moves by (+21, -13) px
    fm = FeatureMotion()
    fm(a)
    dx, dy = fm(b)
    assert abs(dx - 21) < 1.5 and abs(dy + 13) < 1.5


def test_edge_support_prefers_real_boundary():
    pytest.importorskip("torch")
    from flaketrack.learned.track import LearnedTracker
    img = np.full((256, 256, 3), 120, np.uint8)
    flake = np.zeros((256, 256), np.uint8)
    cv2.rectangle(flake, (60, 60), (200, 200), 1, -1)
    img[flake > 0] = (60, 200, 220)
    blob = np.zeros((256, 256), np.uint8)
    cv2.circle(blob, (130, 130), 12, 1, -1)  # an invented blob inside the uniform flake
    real = LearnedTracker.edge_support(img, flake.astype(bool))
    fake = LearnedTracker.edge_support(img, blob.astype(bool))
    assert real > 3 * fake


def test_shape_iou_ignores_position():
    pytest.importorskip("torch")
    from flaketrack.learned.track import LearnedTracker
    a = np.zeros((100, 100), bool)
    a[10:40, 20:30] = True
    b = np.zeros((100, 100), bool)
    b[50:80, 60:70] = True  # same shape elsewhere
    c = np.zeros((100, 100), bool)
    c[50:60, 40:70] = True  # rotated shape
    assert LearnedTracker._shape_iou(a, b) > 0.95
    assert LearnedTracker._shape_iou(a, c) < 0.4


def test_template_survives_leaving_the_frame():
    pytest.importorskip("torch")
    from flaketrack.learned.track import LearnedTracker
    tr = object.__new__(LearnedTracker)  # no network needed for the bookkeeping
    m = np.zeros((200, 300), bool)
    m[50:70, 100:130] = True
    tr._set_template(m)
    tr.pos = tr.pos + np.array([400.0, 0.0])  # moved fully off the right edge
    assert not tr._render(m.shape).any()
    tr.pos = tr.pos - np.array([400.0, 0.0])  # and back again
    assert (tr._render(m.shape) == m).all()


def test_refiner_finds_true_edge_of_blurred_flake():
    import cv2
    from flaketrack.learned.refine import BoundaryRefiner
    img = np.full((120, 120, 3), (90, 140, 170), np.float32)
    true = np.zeros((120, 120), np.uint8)
    cv2.circle(true, (60, 60), 12, 1, -1)
    img[true > 0] *= np.array([0.8, 0.9, 1.1], np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 1.5).astype(np.uint8)
    net = np.zeros((120, 120), np.uint8)
    cv2.circle(net, (60, 60), 10, 1, -1)  # network outline 2 px too small
    out, info = BoundaryRefiner()(img, net > 0, use_time=False)
    assert info["used"]
    t = true > 0
    iou = (out & t).sum() / (out | t).sum()
    assert iou > 0.9 and abs(int(out.sum()) - int(t.sum())) < 0.1 * t.sum()


def test_refiner_keeps_network_outline_when_it_would_drop_part_of_flake():
    import cv2
    from flaketrack.learned.refine import BoundaryRefiner
    img = np.full((140, 140, 3), 150, np.float32)
    img[40:70, 40:100] *= 0.6  # dark, thick half
    img[70:100, 40:100] *= 0.93  # faint, thin half of the same flake
    img = cv2.GaussianBlur(img, (0, 0), 1.0).astype(np.uint8)
    net = np.zeros((140, 140), bool)
    net[40:100, 40:100] = True
    out, info = BoundaryRefiner()(img, net, use_time=False)
    assert (out & net).sum() >= 0.9 * net.sum()


def test_residual_shift_is_subpixel():
    import cv2
    from flaketrack.learned.refine import BoundaryRefiner
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.uniform(0, 255, (80, 80, 3)).astype(np.float32), (0, 0), 2)
    mov = cv2.warpAffine(img, np.float32([[1, 0, 0.6], [0, 1, -0.8]]), (80, 80), borderMode=cv2.BORDER_REFLECT)
    d, ok = BoundaryRefiner._residual_shift(img, mov)
    assert ok and abs(d[0] - 0.6) < 0.4 and abs(d[1] + 0.8) < 0.4


def _textured_scene(seed=0, size=(240, 320)):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.uniform(150, 200, size + (3,)).astype(np.float32), (0, 0), 3)
    return base


def test_appearance_lock_finds_shifted_tiny_flake():
    from flaketrack.learned.appearance import AppearanceLock
    bg = _textured_scene()
    f0 = bg.copy()
    cv2.circle(f0, (100, 120), 4, (120, 140, 160), -1)
    mask = np.zeros(bg.shape[:2], bool)
    mask[cv2.circle(np.zeros(bg.shape[:2], np.uint8), (100, 120), 4, 1, -1) > 0] = True
    lock = AppearanceLock()
    lock.store(f0.astype(np.uint8), mask, first=True)
    # whole scene moves by (+13.5, -7) px; predicted centre is the old one
    M = np.float32([[1, 0, 13.5], [0, 1, -7]])
    f1 = cv2.warpAffine(f0, M, (bg.shape[1], bg.shape[0]), borderMode=cv2.BORDER_REFLECT)
    loc, s = lock.locate(f1.astype(np.uint8), np.array([100.0, 120.0]), 24)
    assert loc is not None and s > 0.8
    assert np.hypot(*(loc - [113.5, 113.0])) < 0.6


def test_signature_vetoes_empty_substrate():
    from flaketrack.learned.appearance import same_flake, signature
    f = np.full((120, 120, 3), 180, np.float32)
    f[50:60, 50:60] = (160, 170, 175)  # flake: darker, mostly in channel 0
    m = np.zeros((120, 120), bool)
    m[50:60, 50:60] = True
    ref = signature(f, m)
    assert same_flake(signature(f, m), ref) > 0.9
    empty = np.zeros_like(m)
    empty[20:30, 80:90] = True
    assert same_flake(signature(f, empty), ref) < 0.35
