"""Build runs/results.md: one table over the synthetic clip and every clip in
labels/, plus runs/worst_<clip>.png montages for whatever has ground truth.

    python scripts/make_results.py [--runs runs/final] [--labels labels] [--out runs/results.md]

Real clips are scored only against hand-made labels/<clip>/gt_*.png. A clip
without them is listed with fps and LOST rate but no IoU: the tracker's own
drafts are not ground truth.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from flaketrack.eval import metrics


def row(clip: str, res: dict | None, summary: dict) -> str:
    fps = summary["fps"]
    lost = summary["counts"]["LOST"] / max(1, summary["frames"])
    if res is None or not res["all"]["frames"]:
        return f"| {clip} | 0 (not labelled) | – | – | – | {lost:.1%} | {fps} |"
    a = res["all"]
    return (f"| {clip} | {a['frames']} | {a['mean_iou']:.3f} | {a['pct_iou_ge_0.5']:.1f} | "
            f"{a['pct_iou_ge_0.8']:.1f} | {lost:.1%} | {fps} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs/final"))
    ap.add_argument("--labels", type=Path, default=Path("labels"))
    ap.add_argument("--synth", type=Path, default=Path("runs/synth"))
    ap.add_argument("--out", type=Path, default=Path("runs/results.md"))
    args = ap.parse_args()

    rows, notes, worst = [], [], []
    syn_run = args.runs / "synthetic"
    syn = metrics.evaluate(syn_run, gt_dir=args.synth)
    metrics.montage(syn, syn_run, args.out.parent / "worst_synthetic.png")
    rows.append(row("synthetic (exact GT)", syn, json.load(open(syn_run / "summary.json"))))
    worst.append(("synthetic", syn))

    for d in sorted(p for p in args.labels.iterdir() if p.is_dir()):
        clip, run_dir = d.name, args.runs / d.name
        if not (run_dir / "summary.json").exists():
            notes.append(f"- {clip}: labels exist but no run in {run_dir}")
            continue
        res = metrics.evaluate(run_dir, labels_dir=d)
        rows.append(row(clip, res, json.load(open(run_dir / "summary.json"))))
        if res["all"]["frames"]:
            metrics.montage(res, run_dir, args.out.parent / f"worst_{clip}.png", d)
            worst.append((clip, res))
        else:
            drafts = len(list(d.glob("mask_*.png")))
            notes.append(f"- {clip}: {drafts} drafts exported, 0 hand labels yet "
                         f"(`python -m flaketrack.eval.labels edit {d}/`), so no IoU.")

    lines = [f"# Tracking results ({date.today()})", "",
             f"Runs: `{args.runs}`. IoU is from masks.jsonl (what the user gets), so a LOST frame scores 0.", "",
             "| clip | frames labelled | mean IoU | % IoU≥0.5 | % IoU≥0.8 | LOST rate | fps |",
             "|---|---|---|---|---|---|---|", *rows, ""]
    if notes:
        lines += ["Notes:", "", *notes, ""]
    lines += ["Worst frames (montages: prediction green, ground truth magenta):", ""]
    for clip, res in worst:
        w = ", ".join(f"#{r['frame']} {r['iou']:.3f}" for r in res["worst"])
        lines.append(f"- {clip}: {w} (`runs/worst_{clip.split(' ')[0]}.png`)")
    args.out.write_text("\n".join(lines) + "\n")
    print(args.out.read_text())


if __name__ == "__main__":
    main()
