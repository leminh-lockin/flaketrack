"""Real microscope frames used as backgrounds for synthetic flakes.

Backgrounds are split BY VIDEO into train and test, so a benchmark clip is
never built on footage the model has seen in training. Real backgrounds
contain real, unlabelled flakes; that is intended - they are distractors the
model must learn to ignore when the prompt points at a different flake.

    python -m flaketrack.learned.backgrounds --out data/bg     # extract once
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

STAMP_DIR = Path("../flaketrack/Stamp Videos")
RAW_DIR = Path("../flaketrack/data/raw")

# Held out: one primary thin/hard case and one high-contrast recording.
TEST_VIDEOS = {"Bottom_stack_middle_hBN_pickup.mp4", "recording4.avi"}
SKIP = {"260831183057.mp4"}  # aborted recording (brief)
MAX_WIDTH = 3072              # recordings at 5440 px are resized to the stamp-video width


def sources(stamp_dir: Path = STAMP_DIR, raw_dir: Path = RAW_DIR) -> list[Path]:
    vids = sorted(p for p in Path(stamp_dir).glob("*.mp4") if p.name not in SKIP)
    vids += sorted(Path(raw_dir).glob("*.avi"))
    return vids


def extract(out: Path, per_video: int = 10, seed: int = 0) -> dict:
    out = Path(out)
    rng = np.random.default_rng(seed)
    index = {"train": [], "test": []}
    for v in sources():
        cap = cv2.VideoCapture(str(v))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0:
            continue
        picks = sorted(set(np.linspace(0, n - 1, per_video + 2)[1:-1].astype(int)
                           + rng.integers(-5, 6, per_video)))
        split = "test" if v.name in TEST_VIDEOS else "train"
        (out / split).mkdir(parents=True, exist_ok=True)
        for f in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(0, f)))
            ok, im = cap.read()
            if not ok:
                continue
            if im.shape[1] > MAX_WIDTH:
                s = MAX_WIDTH / im.shape[1]
                im = cv2.resize(im, (MAX_WIDTH, round(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
            name = f"{v.stem}_{int(f):06d}.png"
            cv2.imwrite(str(out / split / name), im)
            index[split].append(name)
        cap.release()
        print(f"{split:5s} {v.name}: {len(picks)} frames")
    json.dump(index, open(out / "index.json", "w"), indent=1)
    return index


def load(root: Path, split: str, limit: int | None = None) -> list[np.ndarray]:
    names = json.load(open(Path(root) / "index.json"))[split]
    if limit:
        names = names[:: max(1, len(names) // limit)][:limit]
    return [cv2.imread(str(Path(root) / split / n)) for n in names]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/bg")
    ap.add_argument("--per-video", type=int, default=10)
    a = ap.parse_args()
    extract(Path(a.out), a.per_video)


if __name__ == "__main__":
    main()
