"""Classical vs GPU tracker on REAL videos, from the same click.

    python -m flaketrack.learned.realcmp --ckpt runs/learned/v1/best.pt --out runs/realcmp/v1

There are no hand labels yet, so this reports AGREEMENT (IoU between the two
trackers' outlines), each tracker's own OK/LOW/LOST counts, and side-by-side
contact sheets for eyeballing. High agreement means "same answer", not "right
answer"; disagreement frames are where a human label would settle it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .. import masks
from ..config import load_config
from ..track import InitSpec, run as classical_run
from . import track as learned

MAIN = Path("../flaketrack")
CASES = [  # (name, video, click) - clicks from the earlier classical runs in ../flaketrack/runs
    ("rec1", "data/raw/recording1.avi", (2250, 880)),
    ("rec2_A_yellow", "data/raw/recording2.avi", (1320, 720)),
    ("rec2_B_darkblue", "data/raw/recording2.avi", (1700, 900)),
    ("rec2_E_greyblue", "data/raw/recording2.avi", (1240, 860)),
    ("rec2_F_blue_small", "data/raw/recording2.avi", (1150, 830)),
    ("rec2_edge", "data/raw/recording2.avi", (2660, 740)),
    ("rec3", "data/raw/recording3.avi", (1730, 1340)),
    ("rec4", "data/raw/recording4.avi", (3740, 1450)),
]


def load_masks(run: Path) -> dict[int, dict]:
    return {r["frame"]: r for r in map(json.loads, open(run / "masks.jsonl"))}


def compare(a: Path, b: Path, shape) -> dict:
    ma, mb = load_masks(a), load_masks(b)
    ious, both_ok = [], 0
    for f in sorted(set(ma) & set(mb))[::5]:
        if ma[f]["status"] == "LOST" or mb[f]["status"] == "LOST":
            continue
        both_ok += 1
        pa = masks.from_polygons(ma[f]["polygons"], shape)
        pb = masks.from_polygons(mb[f]["polygons"], shape)
        ious.append(masks.iou(pa, pb))
    st = lambda m: {s: sum(r["status"] == s for r in m.values()) for s in ("OK", "LOW", "LOST")}
    return {"agreement_mean_iou": round(float(np.mean(ious)), 4) if ious else None,
            "agreement_pct_ge_0.8": round(100 * float(np.mean(np.array(ious) >= 0.8)), 1) if ious else None,
            "frames_compared": len(ious), "classical": st(ma), "learned": st(mb)}


def sheet(video: Path, a: Path, b: Path, out: Path, n: int = 6) -> None:
    ma, mb = load_masks(a), load_masks(b)
    frames = sorted(set(ma) & set(mb))
    picks = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, n)]
    cap = cv2.VideoCapture(str(video))
    tiles = []
    for f in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if not ok:
            continue
        pa = masks.from_polygons(ma[f]["polygons"], im.shape[:2])
        pb = masks.from_polygons(mb[f]["polygons"], im.shape[:2])
        u = pa | pb
        if not u.any():
            continue
        ys, xs = np.nonzero(u)
        e = max(np.ptp(xs), np.ptp(ys))
        h = int(max(e * 0.9, 60))
        cx, cy = int(xs.mean()), int(ys.mean())
        y0, x0 = max(0, cy - h), max(0, cx - h)
        crop = im[y0:cy + h, x0:cx + h].copy()
        s = 320 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for m, col, th in ((pa, (255, 0, 255), 3), (pb, (0, 255, 0), 1)):
            cs, _ = cv2.findContours(m[y0:cy + h, x0:cx + h].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cs = [(c * s).astype(np.int32) for c in cs]
            cv2.drawContours(crop, cs, -1, col, th)
        cv2.putText(crop, f"f{f} C:{ma[f]['status']} L:{mb[f]['status']}", (4, 16), 0, 0.5, (255, 255, 255), 1)
        tiles.append(cv2.copyMakeBorder(crop, 0, 320 - crop.shape[0], 0, 324 - crop.shape[1], cv2.BORDER_CONSTANT))
    if tiles:
        cv2.imwrite(str(out), np.hstack(tiles))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-frames", type=int)
    a = ap.parse_args(argv)
    out = Path(a.out)
    cfg = load_config(None)
    cfg["output"]["transcode_h264"] = False
    cfg["output"]["video_max_side"] = 960
    results = {}
    for name, vid, click in CASES:
        video = MAIN / vid
        ca, le = out / name / "classical", out / name / "learned"
        if not (ca / "summary.json").exists():  # summary.json is written last: run completed
            classical_run(video, ca, InitSpec("point", click), cfg, max_frames=a.max_frames)
        s = learned.run(video, le, click, a.ckpt, a.max_frames)
        cap = cv2.VideoCapture(str(video))
        shape = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        r = compare(ca, le, shape)
        r["learned_fps"] = s["fps"]
        r["classical_fps"] = json.load(open(ca / "summary.json"))["fps"]
        results[name] = r
        sheet(video, ca, le, out / f"{name}_sheet.jpg")
        print(name, json.dumps(r), flush=True)
    json.dump(results, open(out / "realcmp.json", "w"), indent=1)


if __name__ == "__main__":
    main()
