"""Score a tracking run against ground truth.

    python -m flaketrack.eval.metrics --run runs/<run> --gt runs/synth          # synthetic GT
    python -m flaketrack.eval.metrics --run runs/<run> --labels labels/<clip>/  # hand labels

The prediction is what the user gets: masks.jsonl polygons at full
resolution, so a LOST frame (no outline) scores 0 unless the flake is truly
absent (empty GT), which then scores 1. Hand labels are the gt_<frame>.png
files written by `labels edit`; tracker drafts (mask_*.png) are never used.

Writes <run>/eval_<name>.json and .md; --montage PATH also saves the worst
frames (prediction green, GT magenta).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .. import masks

WORST_N = 5


def iou_or_absent(pred: np.ndarray, gt: np.ndarray) -> float:
    if not gt.any() and not pred.any():
        return 1.0  # flake correctly reported absent
    return masks.iou(pred, gt)


def load_predictions(run_dir: Path) -> dict[int, dict]:
    out = {}
    for line in (Path(run_dir) / "masks.jsonl").read_text().splitlines():
        rec = json.loads(line)
        out[rec["frame"]] = rec
    return out


def score(run_dir: Path, gt_paths: dict[int, Path]) -> list[dict]:
    preds = load_predictions(run_dir)
    rows = []
    for f, path in sorted(gt_paths.items()):
        if f not in preds:
            continue
        gt = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 0
        pred = masks.from_polygons(preds[f]["polygons"], gt.shape)
        rows.append({"frame": f, "status": preds[f]["status"], "iou": round(iou_or_absent(pred, gt), 4)})
    return rows


def stats(rows: list[dict]) -> dict:
    if not rows:
        return {"frames": 0}
    iou = np.array([r["iou"] for r in rows])
    return {
        "frames": len(rows),
        "mean_iou": round(float(iou.mean()), 4),
        "min_iou": round(float(iou.min()), 4),
        "pct_iou_ge_0.5": round(100 * float((iou >= 0.5).mean()), 1),
        "pct_iou_ge_0.8": round(100 * float((iou >= 0.8).mean()), 1),
        "lost_rate": round(sum(r["status"] == "LOST" for r in rows) / len(rows), 4),
        "status": {s: sum(r["status"] == s for r in rows) for s in ("OK", "LOW", "LOST")},
    }


def evaluate(run_dir: Path, gt_dir: Path | None = None, labels_dir: Path | None = None) -> dict:
    run_dir = Path(run_dir)
    if gt_dir is not None:
        gt_dir = Path(gt_dir)
        gt_paths = {int(p.stem): p for p in (gt_dir / "gt_masks").glob("*.png")}
        source = {"kind": "synthetic", "path": str(gt_dir)}
    elif labels_dir is not None:
        gt_paths = {int(p.stem.split("_")[1]): p for p in Path(labels_dir).glob("gt_*.png")}
        source = {"kind": "labels", "path": str(labels_dir)}
    else:
        raise ValueError("need gt_dir or labels_dir")
    rows = score(run_dir, gt_paths)
    out = {"source": source, "all": stats(rows)}
    if gt_dir is not None:
        contact = json.load(open(gt_dir / "meta.json"))["contact_frame"]
        out["before_contact"] = stats([r for r in rows if r["frame"] < contact])
        out["after_contact"] = stats([r for r in rows if r["frame"] >= contact])
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        s = json.load(open(summary_path))
        out["fps"] = s["fps"]
        out["run_frames"] = s["frames"]
        out["run_lost_rate"] = round(s["counts"]["LOST"] / max(1, s["frames"]), 4)
        out["video"] = s["video"]
    out["worst"] = sorted(rows, key=lambda r: r["iou"])[:WORST_N]
    out["per_frame"] = rows
    return out


def to_markdown(res: dict, title: str) -> str:
    a = res["all"]
    lines = [f"# {title}", "", f"Ground truth: {res['source']['kind']} ({res['source']['path']})", ""]
    if not a["frames"]:
        return "\n".join(lines + ["No labelled frames to score."]) + "\n"
    lines += ["| frames | mean IoU | % IoU>=0.5 | % IoU>=0.8 | LOST rate (labelled) | LOST rate (run) | fps |",
              "|---|---|---|---|---|---|---|",
              f"| {a['frames']} | {a['mean_iou']:.3f} | {a['pct_iou_ge_0.5']:.1f} | {a['pct_iou_ge_0.8']:.1f} | "
              f"{a['lost_rate']:.1%} | {res.get('run_lost_rate', float('nan')):.1%} | {res.get('fps', '-')} |", "",
              "Worst frames:", "", "| frame | status | IoU |", "|---|---|---|"]
    lines += [f"| {r['frame']} | {r['status']} | {r['iou']:.3f} |" for r in res["worst"]]
    lines += ["", "Per frame:", "", "| frame | status | IoU |", "|---|---|---|"]
    lines += [f"| {r['frame']} | {r['status']} | {r['iou']:.3f} |" for r in res["per_frame"]]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- montage

def frame_source(res: dict, labels_dir: Path | None) -> Callable[[int], np.ndarray]:
    """Frame image by index: the exported PNG for labels, else the video."""
    if labels_dir is not None:
        return lambda f: cv2.imread(str(Path(labels_dir) / f"frame_{f:06d}.png"))
    cache: dict[int, np.ndarray] = {}
    wanted = {r["frame"] for r in res["worst"]}
    cap = cv2.VideoCapture(res["video"])
    i = 0
    while len(cache) < len(wanted):
        ok, fr = cap.read()
        if not ok:
            break
        if i in wanted:
            cache[i] = fr
        i += 1
    cap.release()
    return cache.__getitem__


def gt_path(res: dict, f: int) -> Path:
    src = Path(res["source"]["path"])
    return src / "gt_masks" / f"{f:06d}.png" if res["source"]["kind"] == "synthetic" else src / f"gt_{f:06d}.png"


def montage(res: dict, run_dir: Path, path: Path, labels_dir: Path | None = None, tile: int = 360) -> None:
    """Worst frames side by side: crop around GT + prediction, pred green, GT magenta."""
    if not res["worst"]:
        return
    get = frame_source(res, labels_dir)
    preds = load_predictions(run_dir)
    tiles = []
    for r in res["worst"]:
        f = r["frame"]
        img = get(f)
        gt = cv2.imread(str(gt_path(res, f)), cv2.IMREAD_GRAYSCALE) > 0
        pred = masks.from_polygons(preds[f]["polygons"], gt.shape)
        b = masks.bbox(gt | pred) or (0, 0, img.shape[1], img.shape[0])
        x, y, w, h = b
        side = int(max(w, h) * 1.8) + 20
        cx, cy = x + w // 2, y + h // 2
        x0 = int(np.clip(cx - side // 2, 0, max(0, img.shape[1] - side)))
        y0 = int(np.clip(cy - side // 2, 0, max(0, img.shape[0] - side)))
        crop = img[y0:y0 + side, x0:x0 + side].copy()
        s = tile / max(crop.shape[:2])
        crop = cv2.resize(crop, (round(crop.shape[1] * s), round(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
        for m, colour in ((gt, (255, 0, 255)), (pred, (0, 255, 0))):
            for p in masks.to_polygons(m[y0:y0 + side, x0:x0 + side], s):
                cv2.polylines(crop, [np.round(np.asarray(p)).astype(np.int32)], True, colour, 2, cv2.LINE_AA)
        canvas = np.zeros((tile, tile, 3), np.uint8)
        canvas[:crop.shape[0], :crop.shape[1]] = crop
        label = f"#{f} {r['status']} IoU {r['iou']:.2f}"
        cv2.rectangle(canvas, (0, 0), (tile, 24), (0, 0, 0), -1)
        cv2.putText(canvas, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(canvas)
    key = np.zeros((26, tile * len(tiles), 3), np.uint8)
    cv2.putText(key, "prediction = green   ground truth = magenta", (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles), key]))


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Score a run against ground truth.")
    ap.add_argument("--run", type=Path, required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gt", type=Path, help="synthetic output dir (gt_masks/, meta.json)")
    src.add_argument("--labels", type=Path, help="labels dir with hand-made gt_<frame>.png")
    ap.add_argument("--montage", type=Path, help="save the worst frames to this PNG")
    args = ap.parse_args(argv)
    res = evaluate(args.run, args.gt, args.labels)
    tag = "synthetic" if args.gt else Path(args.labels).name
    with open(args.run / f"eval_{tag}.json", "w") as f:
        json.dump(res, f, indent=2)
    md = to_markdown(res, f"{args.run.name} vs {tag}")
    (args.run / f"eval_{tag}.md").write_text(md)
    print(md if res["all"]["frames"] <= 40 else md.split("\nPer frame:")[0])
    if args.montage:
        montage(res, args.run, args.montage, args.labels)
    return res


if __name__ == "__main__":
    main()
