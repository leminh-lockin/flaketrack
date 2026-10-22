import numpy as np
import pytest

from flaketrack import masks


def rect(shape=(50, 60), x=10, y=5, w=20, h=10) -> np.ndarray:
    m = np.zeros(shape, bool)
    m[y:y + h, x:x + w] = True
    return m


def disk(shape=(100, 100), c=(50, 40), r=20) -> np.ndarray:
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= r * r


def test_area_bbox_centroid_use_xy() -> None:
    m = rect()
    assert masks.area(m) == 200
    assert masks.bbox(m) == (10, 5, 20, 10)
    cx, cy = masks.centroid(m)
    assert cx == pytest.approx(19.5) and cy == pytest.approx(9.5)


def test_empty_mask() -> None:
    m = np.zeros((10, 10), bool)
    assert masks.area(m) == 0
    assert masks.bbox(m) is None
    assert masks.centroid(m) is None
    assert masks.iou(m, m) == 0.0
    assert masks.to_polygons(m) == []


def test_iou() -> None:
    a = rect(x=0, w=20)
    b = rect(x=10, w=20)
    assert masks.iou(a, a) == 1.0
    assert masks.iou(a, b) == pytest.approx(100 / 300)


def test_orientation() -> None:
    assert abs(masks.orientation_deg(rect(w=30, h=4))) < 1
    assert abs(abs(masks.orientation_deg(rect(w=4, h=30))) - 90) < 1


def test_fill_holes() -> None:
    m = rect(w=20, h=20)
    m[10:15, 15:20] = False
    assert masks.area(masks.fill_holes(m)) == 400


def test_component_at_and_best_overlap() -> None:
    m = rect(x=2, w=10) | rect(x=30, w=10)
    left = masks.component_at(m, (5, 8))
    assert masks.area(left) == 100 and left[8, 5] and not left[8, 35]
    assert not masks.component_at(m, (20, 8)).any()   # off the mask
    assert not masks.component_at(m, (500, 8)).any()  # off the image
    ref = rect(x=32, w=5)
    assert masks.iou(masks.component_best_overlap(m, ref), rect(x=30, w=10)) == 1.0
    assert not masks.component_best_overlap(m, np.zeros_like(m)).any()


def test_erode_dilate_elliptical() -> None:
    d = disk(r=20)
    assert masks.iou(masks.erode(d, 5), disk(r=15)) > 0.95
    assert masks.iou(masks.dilate(d, 5), disk(r=25)) > 0.95
    assert masks.erode(d, 0).sum() == d.sum()


def test_polygon_roundtrip() -> None:
    d = disk(r=20)
    polys = masks.to_polygons(d)
    assert len(polys) == 1
    assert masks.iou(masks.from_polygons(polys, d.shape), d) > 0.98


def test_polygon_scaling_matches_scaled_mask() -> None:
    d = disk((100, 100), (50, 40), 20)
    big = masks.scale_mask(d, (400, 400))
    from_polys = masks.from_polygons(masks.to_polygons(d, 4.0), (400, 400))
    assert masks.iou(big, from_polys) > 0.95
    cx, cy = masks.centroid(big)
    assert cx == pytest.approx((50 + 0.5) * 4 - 0.5, abs=1)
    assert cy == pytest.approx((40 + 0.5) * 4 - 0.5, abs=1)


def test_scale_mask_down() -> None:
    small = masks.scale_mask(disk((200, 200), (100, 80), 40), (100, 100))
    assert masks.iou(small, disk((100, 100), (50, 40), 20)) > 0.9


def test_polygon_per_axis_scale() -> None:
    m = rect((50, 60), x=10, y=5, w=20, h=10)
    polys = masks.to_polygons(m, (2.0, 4.0))
    xs = [p[0] for p in polys[0]]
    ys = [p[1] for p in polys[0]]
    # pixel-centre convention: x' = (x + 0.5) * s - 0.5
    assert min(xs) == pytest.approx(10.5 * 2 - 0.5) and max(xs) == pytest.approx(29.5 * 2 - 0.5)
    assert min(ys) == pytest.approx(5.5 * 4 - 0.5) and max(ys) == pytest.approx(14.5 * 4 - 0.5)
    back = masks.from_polygons(polys, (50, 60), (0.5, 0.25))
    assert masks.iou(back, m) > 0.9


def test_orientation_with_anisotropic_scale() -> None:
    # A 45-degree diagonal line becomes steeper when y is stretched 2x.
    m = np.zeros((100, 100), bool)
    for i in range(10, 90):
        m[i, i - 1:i + 2] = True
    assert masks.orientation_deg(m) == pytest.approx(45, abs=2)
    assert masks.orientation_deg(m, (1.0, 2.0)) == pytest.approx(np.degrees(np.arctan(2)), abs=2)
