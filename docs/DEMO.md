# Group meeting demo (≈10 minutes)

Everything below runs on the desktop that has `data/raw/` (videos are not in git).

## Before the meeting (5 minutes)

```bash
cd ~/Documents/Research/ZengLab/flaketrack
source .venv/bin/activate
git pull
pytest -q                                   # 94 passed
```

Open these in a video player and leave them in tabs (backups if the live part fails):

- `runs/demo.mp4` — 41 s: synthetic clip, real clip, failure case
- `runs/multi/all_flakes.mp4` — six flakes tracked on the same clip
- `docs/img/failure_edge.jpg` — the failure, explained

If any is missing: `PYTHONPATH=. python scripts/make_demo.py` (≈1 min) and the
combine command in part 3.

## 1. The problem and the result (2 min) — play `runs/demo.mp4`

- Input: microscope video, you click one flake on the first frame.
- Output: outline on every frame, CSV with position / area / angle, and an honest
  **LOST** when it is unsure.
- Segment 1 (synthetic): a deliberately faint flake (4–8 % contrast) next to an
  identical-looking one, exposure drift, and a colour flip at frame 180 that imitates
  stamp contact. Outline overlap with the true shape: 98 %.
- Segment 2 (real, recording2): the stage moves by ~800 px in jerks with repeated
  frames; the outline stays on.
- Segment 3 (failure): the flake leaves the field of view; LOST is correct, but it is
  not picked up again when it comes back. Say this plainly; the fix is known.

## 2. Live: pick a flake (3 min)

```bash
python -m flaketrack track --video data/raw/recording2.avi --out runs/meeting --gui
```

- Click a flake — the outline appears with its area.
- Press `[` and `]` to show the tolerance changes the outline; `b` + drag for a box.
- Enter → tracking runs (~25 s for 478 frames at ~19 fps; the requirement is ≥ 5 fps).
- Open `runs/meeting/tracked.mp4` and `runs/meeting/track.csv`.

Safe clicks on recording2 frame 0 (full-res pixels): yellow (1320, 720), dark blue
(1700, 900), yellow square (1610, 730). Avoid flakes near the right or bottom edge: the
stage moves them out of view (that is the failure case).

## 3. "Can it select other flakes?" (2 min) — play `runs/multi/all_flakes.mp4`

Yes — any flake you click. Six different flakes on recording2 (three yellow, three
dark/grey-blue, 1 900–16 000 px²), each tracked through all 478 frames, all OK, ~19–20 fps
each.

How we know they were all tracked correctly without hand labels: the flakes sit on the
same substrate, so the distances between them must stay constant while the stage moves.
The stage moved ~750 px; the 15 pairwise distances stayed constant to **0.74 px** (median
standard deviation, full resolution, worst pair 1.2 px). A tracker that slipped to a
neighbouring flake would show a jump of tens of pixels.

Today this is one run per flake, combined afterwards:

```bash
while read name x y; do
  python -m flaketrack track --video data/raw/recording2.avi --out runs/multi/$name --init-point $x $y </dev/null
done <<'EOF'
A 1320 720
B 1700 900
C 1610 730
EOF
PYTHONPATH=. python scripts/combine_runs.py --video data/raw/recording2.avi \
    --runs runs/multi/A runs/multi/B runs/multi/C --out runs/multi/combined.mp4
```

Selecting several flakes in one GUI session and tracking them in one pass is a
straightforward next step if the group wants it.

## 4. Honest status (1 min)

- Real clips: by eye correct, and the distance check above, but **no hand-labelled
  accuracy yet** — that needs ~15 labelled frames per clip (editor exists:
  `python -m flaketrack.eval.labels edit labels/recording2/`).
- No real stamp-contact video tested yet; contact behaviour is tested on synthetic data.
- Known failures: flake leaving the field of view is not recovered; touching flakes can
  be merged at selection (fix with `[` or a box).

## 5. What I need from the group (1 min)

1. **The outline algorithm** (offered): flaketrack already accepts any outline as a
   white-on-black PNG the size of the video frame (`--init-mask outline.png`), so it can
   be used immediately. If it is code, I can wire it in as a selection method — which
   language / input / output does it use?
2. **A video of a real transfer** (stamp contact), ideally with exposure locked.
3. **Someone to label** ~15 frames per clip, or agreement that I do it.
4. Do we want **slip and rotation during transfer** as an output? The data is there;
   adding substrate-relative columns to the CSV is a small change.

## Likely questions

- *How fast?* 10–19 fps end to end on our 5440 px and 2736 px recordings on this desktop
  (requirement ≥ 5); lab machine not measured yet.
- *Why not deep learning?* Not needed so far and no training data; a SAM 2 refiner can
  be plugged in later (needs a GPU for speed).
- *What if the flake changes colour at contact?* Motion is estimated from edges, and the
  outline fitting relearns colours every frame; tested on synthetic contact (98 %).
- *How does it know it is lost?* Confidence = agreement between predicted and fitted
  outline × area stability × motion quality; plus a check that the flake moves like the
  substrate. Below threshold for 15 frames → LOST, no outline drawn.
