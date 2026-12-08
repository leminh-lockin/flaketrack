"""Tiny / faint flakes on REAL lab videos: run classical and GPU trackers from the same click.

    python -m flaketrack.learned.realtest run   --tracker classical|learned [--ckpt ...] [--tag NAME] [--only NAME ...]
    python -m flaketrack.learned.realtest sheet --tags classical learned_v1 [--only ...]
    python -m flaketrack.learned.realtest stats --tags classical learned_v1

No hand labels exist, so a run is judged by (1) per-frame sheets checked by eye,
(2) proxies: fraction of frames tracked, outline-area stability, and whether the
outline stays put on a flake that only moves with the scene.
Long stamp videos are subsampled (every `step`-th frame) into data/realclips/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .. import masks

MAIN = Path("../flaketrack")
STAMP = MAIN / "Stamp Videos"
RAW = MAIN / "data/raw"
CLIPS = Path("data/realclips")
RUNS = Path("runs/realtest")

# name: (video, step, (x, y) click on frame 0 of the (sub)sampled clip, kind, note)
CASES: dict[str, tuple[Path, int, tuple[int, int], str, str]] = {
    # recording 2 (train-split video for backgrounds; flakes themselves never labelled)
    "r2_tiny_B": (RAW / "recording2.avi", 1, (1497, 387), "tiny", "~70 px yellow"),
    "r2_tiny_H": (RAW / "recording2.avi", 1, (2367, 430), "tiny", "~100 px yellow"),
    "r2_tiny_C": (RAW / "recording2.avi", 1, (2342, 121), "tiny", "~250 px yellow"),
    "r2_tiny_A": (RAW / "recording2.avi", 1, (2080, 147), "tiny", "~350 px yellow sliver"),
    "r2_thin_E": (RAW / "recording2.avi", 1, (282, 618), "thin", "grey-green thin sliver"),
    # recording 4 (held-out video)
    "r4_tiny_a": (RAW / "recording4.avi", 1, (1349, 2267), "tiny", "yellow"),
    "r4_tiny_c": (RAW / "recording4.avi", 1, (1698, 2075), "tiny", "yellow"),
    "r4_tiny_e": (RAW / "recording4.avi", 1, (4284, 2484), "tiny", "yellow"),
    "r4_tiny_i": (RAW / "recording4.avi", 1, (1500, 1220), "tiny", "yellow"),
    "r4_tiny_k": (RAW / "recording4.avi", 1, (5011, 1276), "tiny", "yellow sliver"),
    "r4_thin_h": (RAW / "recording4.avi", 1, (575, 1625), "thin", "dark grey thin flake"),
    "r4_thin_g": (RAW / "recording4.avi", 1, (2793, 1950), "thin", "grey-blue thin flake"),
    # stamp pickup, held-out video: flakes under a moving contact front
    "mid_faint_M1": (STAMP / "Bottom_stack_middle_hBN_pickup.mp4", 5, (1470, 1090), "faint", "~3% square under stamp"),
    "mid_faint_M2": (STAMP / "Bottom_stack_middle_hBN_pickup.mp4", 5, (630, 1185), "faint", "pale flake under stamp"),
    "mid_faint_M5": (STAMP / "Bottom_stack_middle_hBN_pickup.mp4", 5, (812, 908), "faint", "tiny faint flake"),
    "mid_tiny_M3": (STAMP / "Bottom_stack_middle_hBN_pickup.mp4", 5, (1003, 775), "tiny", "tiny yellow triangle"),
    "mid_tiny_M4": (STAMP / "Bottom_stack_middle_hBN_pickup.mp4", 5, (470, 1395), "tiny", "small pale sliver"),
    # stamp pickup 260911175558
    "s575_small_1": (STAMP / "260911175558.mp4", 5, (850, 270), "tiny", "small green flake"),
    "s575_small_2": (STAMP / "260911175558.mp4", 5, (1200, 705), "tiny", "small green flake"),
    "s575_thin_3": (STAMP / "260911175558.mp4", 5, (1240, 420), "thin", "green thin flake"),
    # stamp pickup bottom hBN
    "bot_faint_sq": (STAMP / "Bottom_stack__bottom_hBN_pickup.mp4", 3, (1330, 1060), "faint", "faint rectangular thin flake"),
    "bot_tiny_1": (STAMP / "Bottom_stack__bottom_hBN_pickup.mp4", 3, (894, 685), "tiny", "small bright flake (defocused)"),
}


def clip_for(video: Path, step: int) -> Path:
    if step == 1:
        return video
    out = CLIPS / f"{video.stem}_s{step}.mp4"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf", f"select=not(mod(n\\,{step}))",
                        "-fps_mode", "vfr", "-c:v", "libx264", "-crf", "12", "-preset", "fast", str(out)], check=True)
    return out


def run(tracker: str, ckpt: str | None, tag: str, only: list[str] | None) -> None:
    from ..config import load_config
    from ..track import InitSpec, run as classical_run
    from .track import DEFAULT_CKPT, run as learned_run
    cfg = load_config(None)
    cfg["output"]["transcode_h264"] = False
    cfg["output"]["video_max_side"] = 960
    for name, (video, step, click, kind, _) in CASES.items():
        if only and name not in only:
            continue
        out = RUNS / tag / name
        if (out / "summary.json").exists():
            continue
        clip = clip_for(video, step)
        try:
            if tracker == "classical":
                classical_run(clip, out, InitSpec("point", click), cfg)
            else:
                learned_run(clip, out, click, ckpt or DEFAULT_CKPT)
            print(tag, name, json.load(open(out / "summary.json")).get("counts"), flush=True)
        except Exception as e:  # classical init can fail on faint flakes: record and continue
            out.mkdir(parents=True, exist_ok=True)
            json.dump({"error": f"{type(e).__name__}: {e}"}, open(out / "error.json", "w"))
            print(tag, name, "ERROR", e, flush=True)


def load(run_dir: Path) -> dict[int, dict]:
    f = run_dir / "masks.jsonl"
    return {r["frame"]: r for r in map(json.loads, open(f))} if f.exists() else {}


def areas(rows: dict[int, dict]) -> dict[int, float]:
    out = {}
    for f, r in rows.items():
        if r["status"] == "LOST" or not r["polygons"]:
            continue
        out[f] = float(sum(cv2.contourArea(np.asarray(p, np.float32)) for p in r["polygons"]))
    return out


def scene_path(clip: Path, static: bool = False) -> np.ndarray:
    """Cumulative whole-frame shift per frame (phase correlation), cached. A flake
    lying on the wafer moves exactly with this path, so a tracker's outline centre
    should too; leaving it means the tracker jumped elsewhere."""
    if static:  # stamp videos: fixed camera; the moving contact rings would fool phase correlation
        n = int(cv2.VideoCapture(str(clip)).get(cv2.CAP_PROP_FRAME_COUNT))
        return np.zeros((n, 2))
    cache = RUNS / "paths" / f"{clip.stem}_orb.npy"
    if cache.exists():
        return np.load(cache)
    from .track import FeatureMotion
    sm = FeatureMotion()
    cap = cv2.VideoCapture(str(clip))
    pos, out = np.zeros(2), []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        d = sm(im)
        if d is not None:
            pos = pos + np.array(d)
        out.append(pos.copy())
    cache.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(out)
    np.save(cache, arr)
    return arr


def centre(r: dict) -> np.ndarray | None:
    if r["status"] == "LOST" or not r["polygons"]:
        return None
    pts = np.concatenate([np.asarray(p, np.float64) for p in r["polygons"]])
    return (pts.min(0) + pts.max(0)) / 2


def looks_like(clip: Path, rows: dict[int, dict], every: int = 3, tol: float = 6.0) -> dict[int, bool]:
    """Per sampled frame, two checks that use no motion estimate:
    - the inside of the outline shows the same colour change against its local
      background as the frame-0 outline (an outline on empty substrate fails);
    - the frame-0 image patch of the flake, searched for afresh (no chaining)
      within 40 px, is found within `tol` px of the outline's centre. Frames
      where the patch is not found confidently are judged on colour alone."""
    from .. import masks
    from .appearance import AppearanceLock, same_flake, signature
    cap = cv2.VideoCapture(str(clip))
    out, ref, i = {}, None, 0
    lock = AppearanceLock(min_score=0.6)
    while True:
        ok, im = cap.read()
        if not ok:
            break
        r = rows.get(i)
        if (i == 0 or i % every == 0) and r and r["status"] != "LOST" and r["polygons"]:
            m = masks.from_polygons([np.asarray(p, np.float64) for p in r["polygons"]], im.shape[:2])
            sig = signature(im, m)
            ys, xs = np.nonzero(m)
            c = np.array([xs.mean(), ys.mean()]) if len(xs) else None
            if i == 0:
                ref = sig
                lock.store(im, m, first=True)
            ok_pos = True
            if c is not None and lock.first is not None:
                loc, _ = lock.locate(im, c, 40)
                ok_pos = loc is None or float(np.linalg.norm(loc - c)) <= tol
            out[i] = same_flake(sig, ref) >= 0.5 and ok_pos
        i += 1
    return out


def stats(tags: list[str]) -> dict:
    res = {}
    for name, (video, step, click, kind, note) in CASES.items():
        row = {"kind": kind, "note": note}
        clip = clip_for(video, step)
        path = scene_path(clip, static=video.parent == STAMP)
        moving_cam = video.parent != STAMP
        cap = cv2.VideoCapture(str(clip))
        W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        for t in tags:
            rows = load(RUNS / t / name)
            if not rows:
                row[t] = {"error": True}
                continue
            a = areas(rows)
            n = len(rows)
            look = looks_like(clip, rows, tol=max(0.5 * np.sqrt(max(a.get(0, 0.0), 25.0)), 6.0)) if moving_cam else {}
            st = {s: sum(r["status"] == s for r in rows.values()) for s in ("OK", "LOW", "LOST")}
            v = np.array(list(a.values())) if a else np.array([0.0])
            a0 = a.get(0, 0.0)
            c0 = centre(rows[0]) if 0 in rows else None
            ext = np.sqrt(max(a0, 25.0))
            # frames where the flake should still be fully in view (expected centre >= 1 extent from the border)
            inview, tracked_iv, drift, strict = 0, 0, [], []
            tol = max(0.5 * ext, 6.0)  # px: half the flake's own size
            for f, r in rows.items():
                if c0 is None or f >= len(path):
                    break
                exp = c0 + path[f] - path[0]
                if not (ext < exp[0] < W - ext and ext < exp[1] < H - ext):
                    continue
                inview += 1
                c = centre(r)
                if c is not None:
                    tracked_iv += 1
                    drift.append(float(np.linalg.norm(c - exp)) / max(ext, 40.0))
                    near = float(np.linalg.norm(c - exp)) <= tol
                    if moving_cam:  # the scene path drifts over long scans: judge by the flake itself
                        if f in look:
                            strict.append(look[f])
                    else:
                        strict.append(near)
            dr = np.array(drift) if drift else np.array([np.inf])
            row[t] = {"frames": n, "inview": inview, "tracked": round(tracked_iv / max(inview, 1), 3), **st,
                      "area0": round(a0, 1), "area_med": round(float(np.median(v)), 1),
                      "area_spread": round(float(np.median(np.abs(v / max(np.median(v), 1) - 1))), 3),
                      "drift_med": round(float(np.median(dr)), 2),
                      "on_target": round(float(np.mean(dr < 1.0)) * tracked_iv / max(inview, 1), 3),
                      "strict_on": round(float(np.mean(strict)) * tracked_iv / max(inview, 1), 3) if strict else 0.0}
        res[name] = row
    return res


def sheet(tags: list[str], only: list[str] | None, n: int = 7) -> None:
    cols = {"classical": (255, 0, 255)}
    for name, (video, step, click, kind, note) in CASES.items():
        if only and name not in only:
            continue
        runs = {t: load(RUNS / t / name) for t in tags}
        if not any(runs.values()):
            continue
        clip = clip_for(video, step)
        path = scene_path(clip, static=video.parent == STAMP)
        cap = cv2.VideoCapture(str(clip))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        picks = [int(i) for i in np.linspace(0, total - 1, n)]
        # crop around frame-0 outline of the first tracker that has one (else the click)
        exts = []
        for t in tags:
            r = runs[t].get(0)
            if r and r["polygons"]:
                pts = np.concatenate([np.asarray(p) for p in r["polygons"]])
                e = float(max(pts.max(0) - pts.min(0)))
                if e < 800:  # ignore a run whose first outline flooded the frame
                    exts.append(e)
        cx, cy = click
        ext = max(40.0, min(exts)) if exts else 40.0
        side = int(max(120, ext * 3))
        rows_img = []
        for t in tags:
            col = cols.get(t, (60, 255, 60))
            tiles = []
            for f in picks:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, im = cap.read()
                if not ok:
                    continue
                # follow the tracker's own outline if it has one, else stay at the click
                r = runs[t].get(f)
                ex, ey = (np.array([cx, cy]) + path[min(f, len(path) - 1)] - path[0]).astype(int)
                x0, y0 = ex - side // 2, ey - side // 2
                pad = cv2.copyMakeBorder(im, side, side, side, side, cv2.BORDER_CONSTANT)
                crop = pad[max(0, y0 + side):max(0, y0 + 2 * side), max(0, x0 + side):max(0, x0 + 2 * side)]
                s = 240 / side
                if crop.shape[0] != side or crop.shape[1] != side:  # flake has left the field of view
                    tile = np.zeros((240, 240, 3), np.uint8)
                    cv2.putText(tile, f"{t[:9]} f{f} out of view", (3, 14), 0, 0.42, (255, 255, 255), 1)
                    tiles.append(tile)
                    continue
                tile = cv2.resize(crop, (240, 240), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
                if r and r["status"] != "LOST" and r["polygons"]:
                    pts = [np.round((np.asarray(p) - [x0, y0]) * s).astype(np.int32) for p in r["polygons"]]
                    cv2.polylines(tile, pts, True, col, 2, cv2.LINE_AA)
                stt = r["status"] if r else "-"
                cv2.putText(tile, f"{t[:9]} f{f} {stt}", (3, 14), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(tile)
            while len(tiles) < n:
                tiles.append(np.zeros((240, 240, 3), np.uint8))
            rows_img.append(np.hstack(tiles))
        head = np.zeros((26, rows_img[0].shape[1], 3), np.uint8)
        cv2.putText(head, f"{name}  [{kind}] {note}  click={click} step={step}", (4, 18), 0, 0.55, (255, 255, 255), 1)
        out = RUNS / "sheets" / f"{name}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), np.vstack([head] + rows_img))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tracker", choices=["classical", "learned"], required=True)
    r.add_argument("--ckpt")
    r.add_argument("--tag")
    r.add_argument("--only", nargs="*")
    s = sub.add_parser("sheet")
    s.add_argument("--tags", nargs="+", required=True)
    s.add_argument("--only", nargs="*")
    t = sub.add_parser("stats")
    t.add_argument("--tags", nargs="+", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.tracker, a.ckpt, a.tag or a.tracker, a.only)
    elif a.cmd == "sheet":
        sheet(a.tags, a.only)
    else:
        res = stats(a.tags)
        RUNS.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(RUNS / "stats.json", "w"), indent=1)
        for name, row in res.items():
            print(f"{name:14s} {row['kind']:5s} " + " | ".join(
                f"{t[:10]:10s} on {row[t]['on_target']:.2f} strict {row[t]['strict_on']:.2f} trk {row[t]['tracked']:.2f} drift {row[t]['drift_med']:5.2f} "
                f"A0 {row[t]['area0']:6.0f} med {row[t]['area_med']:6.0f}"
                if not row[t].get("error") else f"{t[:10]:10s} ERROR" for t in a.tags))


if __name__ == "__main__":
    main()
