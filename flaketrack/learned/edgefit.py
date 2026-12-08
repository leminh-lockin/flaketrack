"""How far an outline sits from the image's real edge, in pixels (no labels needed).

    python -m flaketrack.learned.edgefit --tags v1h v1i [--every 5]

For each outline: signed distance of every nearby pixel to the outline (negative
inside, positive outside), then the mean gradient magnitude in 0.5 px distance
bins from -6 to +6 px. The flake's real edge is where that profile peaks, so
the peak's position is the outline's error: 0 = on the edge, > 0 = the edge is
outside the outline (outline too small), < 0 = outline too big. Reported per
case as the median |offset| over frames, plus the share of frames within 1 px.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from .. import masks
from .realtest import CASES, RUNS, clip_for


def gradient(img: np.ndarray) -> np.ndarray:
    f = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.7)
    g = np.zeros(f.shape[:2], np.float32)
    for c in range(3):
        g = np.maximum(g, np.hypot(cv2.Sobel(f[..., c], cv2.CV_32F, 1, 0), cv2.Sobel(f[..., c], cv2.CV_32F, 0, 1)))
    return g


def edge_offset(frame: np.ndarray, polys: list, up: int = 4) -> float | None:
    """Peak position of the gradient profile across the outline (px). Works at
    `up`x resolution so sub-pixel outlines are measured as drawn."""
    if not polys:
        return None
    pts = np.concatenate([np.asarray(p, np.float32) for p in polys])
    x0, y0 = np.floor(pts.min(0) - 10).astype(int)
    x1, y1 = np.ceil(pts.max(0) + 10).astype(int)
    H, W = frame.shape[:2]
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return None
    roi = frame[y0:y1, x0:x1]
    g = cv2.resize(gradient(roi), ((x1 - x0) * up, (y1 - y0) * up), interpolation=cv2.INTER_CUBIC)
    # Polygons follow the project convention (through boundary pixel centres,
    # boundary pixels included): rasterise natively, then the mask's edge is the
    # pixel boundary, which nearest-neighbour upsampling keeps exactly.
    shifted = [np.asarray(p, np.float64) - [x0, y0] for p in polys]
    nat = masks.from_polygons(shifted, (y1 - y0, x1 - x0)).astype(np.uint8)
    m = cv2.resize(nat, ((x1 - x0) * up, (y1 - y0) * up), interpolation=cv2.INTER_NEAREST)
    if m.sum() < 4:
        return None
    din = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    dout = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    sd = (np.where(m > 0, -din, dout)) / up  # px, negative inside
    step = 0.25
    bins = np.arange(-6.0, 6.01, step)
    prof = []
    for b in bins:
        sel = np.abs(sd - b) < step / 2
        prof.append(float(g[sel].mean()) if sel.sum() >= 4 else np.nan)
    prof = np.array(prof)
    # inside a tiny flake the inner bins do not exist: ignore NaNs
    if np.all(np.isnan(prof)):
        return None
    k = int(np.nanargmax(prof))
    # sub-bin peak: parabola through the peak bin and its neighbours
    if 0 < k < len(bins) - 1 and not np.isnan(prof[k - 1]) and not np.isnan(prof[k + 1]):
        a, b, c = prof[k - 1], prof[k], prof[k + 1]
        den = a - 2 * b + c
        if den < 0:
            return float(bins[k] + step * 0.5 * (a - c) / den)
    return float(bins[k])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    res = {}
    for name, (video, step, click, kind, note) in CASES.items():
        if a.only and name not in a.only:
            continue
        clip = clip_for(video, step)
        rows = {}
        for t in a.tags:
            f = RUNS / t / name / "masks.jsonl"
            rows[t] = {r["frame"]: r for r in map(json.loads, open(f))} if f.exists() else {}
        cap = cv2.VideoCapture(str(clip))
        offs = {t: [] for t in a.tags}
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % a.every == 0:
                for t in a.tags:
                    r = rows[t].get(i)
                    if r and r["status"] != "LOST" and r["polygons"]:
                        o = edge_offset(fr, r["polygons"])
                        if o is not None:
                            offs[t].append(o)
            i += 1
        res[name] = {"kind": kind, **{t: {"median_abs_px": round(float(np.median(np.abs(v))), 2) if v else None,
                                          "bias_px": round(float(np.median(v)), 2) if v else None,
                                          "within_1px": round(float(np.mean(np.abs(v) <= 1.0)), 3) if v else None,
                                          "n": len(v)} for t, v in offs.items()}}
        print(f"{name:14s} {kind:5s} " + " | ".join(
            f"{t}: |off| {res[name][t]['median_abs_px']} bias {res[name][t]['bias_px']} <=1px {res[name][t]['within_1px']}"
            for t in a.tags), flush=True)
    json.dump(res, open(RUNS / "edgefit.json", "w"), indent=1)
    for t in a.tags:
        w = [r[t]["within_1px"] for r in res.values() if r[t]["within_1px"] is not None]
        e = [r[t]["median_abs_px"] for r in res.values() if r[t]["median_abs_px"] is not None]
        tiny = [r[t]["median_abs_px"] for r in res.values() if r[t]["median_abs_px"] is not None and r["kind"] == "tiny"]
        print(f"{t}: mean share of frames with outline within 1 px of the edge = {np.mean(w):.3f}; "
              f"mean |edge error| {np.mean(e):.2f} px (tiny flakes {np.mean(tiny):.2f} px)")


if __name__ == "__main__":
    main()
