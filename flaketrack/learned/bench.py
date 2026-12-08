"""Classical vs GPU tracker on clips with exact ground truth.

    python -m flaketrack.learned.bench make  --out data/bench           # build clips once
    python -m flaketrack.learned.bench run   --bench data/bench --runs runs/bench \
        --tracker classical|learned [--ckpt ...] [--tag NAME]
    python -m flaketrack.learned.bench report --runs runs/bench

Two clip sets:
  realbg/  - render.make_clip on HELD-OUT real backgrounds (videos never used
             in training), 4 size buckets x {faint 1.5-6 %, clear 10-60 %}.
             Home advantage for the learned model: same flake generator as
             its training data (backgrounds differ).
  legacy/  - flaketrack/eval/synthetic.py clips, the generator the classical
             tracker was developed against; the learned model never saw it.

Neither is real-video accuracy. That needs hand labels (gt_*.png).
"""
from __future__ import annotations

import argparse
import json
import traceback
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from ..eval import metrics, synthetic
from . import backgrounds, render

BANDS = [("lt100", (7.0, 12.0)), ("100-500", (17.0, 30.0)), ("500-2k", (38.0, 62.0)), ("gt2k", (85.0, 400.0))]


def bucket_of(area: float) -> str:
    return "<100" if area < 100 else "100-500" if area < 500 else "500-2k" if area < 2000 else ">2k"


def _make_one(job):
    out, bg_root, idx, seed, ext, faint, strength = job
    world = backgrounds.load(bg_root, "test")[idx]
    try:
        return render.make_clip(out, world, seed, ext, faint, strength=strength)
    except Exception:
        traceback.print_exc()
        return None


def make(out: Path, bg_root: Path, per_cell: int = 4, legacy: int = 6, workers: int = 6) -> None:
    out = Path(out)
    n_bg = len(json.load(open(Path(bg_root) / "index.json"))["test"])
    rng = np.random.default_rng(7)
    jobs = []
    for band, (lo, hi) in BANDS:
        for faint in (True, False):
            for k in range(per_cell):
                seed = int(rng.integers(1 << 30))
                ext = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
                strength = float(rng.uniform(0.015, 0.06)) if faint else float(rng.uniform(0.10, 0.6))
                name = f"{band}_{'faint' if faint else 'clear'}_{k}"
                jobs.append((out / "realbg" / name, bg_root, int(rng.integers(n_bg)), seed, ext, faint, strength))
    with Pool(workers) as p:
        for j, m in zip(jobs, p.imap(_make_one, jobs)):
            print(j[0].name, "area", m and m["area_px_median"], "contrast", m and m["contrast_strength"])
    for s in range(legacy):
        d = out / "legacy" / f"seed{s}"
        synthetic.generate(d, seed=100 + s, n_frames=300)
        print(d.name, "done")


def clips(bench: Path) -> list[Path]:
    return sorted(p.parent for p in Path(bench).glob("*/*/meta.json"))


def run(bench: Path, runs: Path, tracker: str, ckpt: str | None, tag: str | None) -> None:
    from ..config import load_config
    from ..track import InitSpec, run as classical_run
    tag = tag or tracker
    cfg = load_config(None)
    cfg["output"]["transcode_h264"] = False
    cfg["output"]["video_max_side"] = 640
    lt = None
    for c in clips(bench):
        init = json.load(open(c / "init.json"))
        out = Path(runs) / tag / c.parent.name / c.name
        try:
            if tracker == "classical":
                classical_run(c / "video.mp4", out, InitSpec("point", (init["x"], init["y"])), cfg)
            else:
                from .track import DEFAULT_CKPT, run as learned_run
                learned_run(c / "video.mp4", out, (init["x"], init["y"]), ckpt or DEFAULT_CKPT)
            res = metrics.evaluate(out, gt_dir=c)
            res.pop("per_frame")
        except Exception as e:  # e.g. classical init failing on a faint flake: score 0, keep going
            res = {"error": f"{type(e).__name__}: {e}"}
            out.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out / "eval.json", "w"), indent=1)
        a = res.get("all", {})
        print(f"{tag:10s} {c.parent.name}/{c.name:22s} IoU {a.get('mean_iou', 0):.3f} "
              f"lost {a.get('lost_rate', 1):.2f} fps {res.get('fps', '-')}", flush=True)


def clip_info(c: Path) -> dict:
    meta = json.load(open(c / "meta.json"))
    if "area_px_median" in meta:
        area, strength = meta["area_px_median"], meta["contrast_strength"]
    else:  # legacy synthetic.py clip
        areas = [cv2.countNonZero(cv2.imread(str(p), 0)) for p in sorted((c / "gt_masks").glob("*.png"))[::30]]
        area, strength = float(np.median(areas)), float(np.abs(meta["target_contrast"]).max())
    return {"bucket": bucket_of(area), "faint": strength < 0.07, "area": area, "strength": strength}


def report(bench: Path, runs: Path) -> dict:
    runs = Path(runs)
    tags = sorted(p.name for p in runs.iterdir() if p.is_dir())
    table = {}
    for c in clips(bench):
        info = clip_info(c)
        for t in tags:
            e = runs / t / c.parent.name / c.name / "eval.json"
            if not e.exists():
                continue
            r = json.load(open(e))
            a = r.get("all", {})
            table.setdefault(t, []).append({
                "set": c.parent.name, "clip": c.name, **info,
                "iou": a.get("mean_iou", 0.0), "ge50": a.get("pct_iou_ge_0.5", 0.0),
                "after": r.get("after_contact", {}).get("mean_iou", 0.0), "lost": a.get("lost_rate", 1.0),
                "fps": r.get("fps"), "error": r.get("error")})
    out = {"tags": tags, "groups": {}, "clips": table}
    lines = ["| set | group | clips | " + " | ".join(f"{t} IoU" for t in tags) + " |",
             "|---|---|---|" + "---|" * len(tags)]
    for st in ("realbg", "legacy"):
        groups = [("all", lambda r: True)]
        if st == "realbg":
            groups += [(f"size {b}", lambda r, b=b: r["bucket"] == b) for b in ("<100", "100-500", "500-2k", ">2k")]
            groups += [("faint (<7%)", lambda r: r["faint"]), ("clear", lambda r: not r["faint"])]
            groups += [(f"{b} faint", lambda r, b=b: r["bucket"] == b and r["faint"])
                       for b in ("<100", "100-500", "500-2k", ">2k")]
        for name, f in groups:
            vals, n = [], 0
            for t in tags:
                rows = [r for r in table.get(t, []) if r["set"] == st and f(r)]
                n = max(n, len(rows))
                vals.append(round(float(np.mean([r["iou"] for r in rows])), 3) if rows else None)
            if n:
                out["groups"][f"{st}/{name}"] = dict(zip(tags, vals))
                lines.append(f"| {st} | {name} | {n} | " + " | ".join("-" if v is None else f"{v:.3f}" for v in vals) + " |")
    md = "\n".join(lines)
    print(md)
    (runs / "report.md").write_text(md + "\n")
    json.dump(out, open(runs / "report.json", "w"), indent=1)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--out", default="data/bench")
    m.add_argument("--bg", default="data/bg")
    m.add_argument("--per-cell", type=int, default=4)
    m.add_argument("--legacy", type=int, default=6, help="number of synthetic.py clips (0 = skip)")
    r = sub.add_parser("run")
    r.add_argument("--bench", default="data/bench")
    r.add_argument("--runs", default="runs/bench")
    r.add_argument("--tracker", choices=["classical", "learned"], required=True)
    r.add_argument("--ckpt")
    r.add_argument("--tag")
    p = sub.add_parser("report")
    p.add_argument("--bench", default="data/bench")
    p.add_argument("--runs", default="runs/bench")
    a = ap.parse_args(argv)
    if a.cmd == "make":
        make(Path(a.out), Path(a.bg), a.per_cell, a.legacy)
    elif a.cmd == "run":
        run(Path(a.bench), Path(a.runs), a.tracker, a.ckpt, a.tag)
    else:
        report(Path(a.bench), Path(a.runs))


if __name__ == "__main__":
    main()
