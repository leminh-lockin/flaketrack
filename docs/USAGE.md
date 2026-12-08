# Classical tracker: usage and reference

This page documents the classical tracker (the `flaketrack track` and `flaketrack live` commands).
For the GPU tracker and the latest results, see the [main README](../README.md) and [RESULTS.md](RESULTS.md).

flaketrack follows one exfoliated 2D-material flake through a microscope video. You click
the flake on the first frame; the program finds its outline and keeps that outline on the
flake while the stage moves, the exposure drifts, and the flake changes colour when the
stamp touches it. It writes a video with the outline drawn on every frame, a CSV with the
flake's position, area and angle per frame, and the outline polygons — or a red **LOST**
label on frames where it is not sure it is still on the right flake.

![Tracking on a real clip](img/screenshot_recording2.jpg)

*recording2 (2736×1824, 30 fps) in the middle of a stage move. Left: the whole field; right:
zoom on the tracked flake.*

A 41-second demo (synthetic clip, a real clip, and a failure) is produced by
`scripts/make_demo.py` as `runs/demo.mp4` (not in git: videos are ignored).

---

## 1. Install

Python 3.10 or newer. `ffmpeg` is optional but recommended (the output video is then
H.264, which plays everywhere).

```bash
git clone https://github.com/leminh-lockin/flaketrack.git
cd flaketrack
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                          # optional: ~1 minute, all tests should pass
```

## 2. Run

All coordinates are **full-resolution pixels of the first frame** (what an image viewer
shows when you open frame 0).

**With a window** — click the flake, adjust, press Enter:

```bash
python -m flaketrack track --video data/raw/recording2.avi --out runs/my_run --gui
```

| key / mouse | action |
|---|---|
| left click | select the flake under the cursor |
| `[` / `]` | lower / raise the flood-fill tolerance (smaller / larger outline) |
| `b`, then drag | draw a box around the flake instead |
| `r` | reset |
| Enter or Space | accept and start tracking |
| Esc | quit |

The choice is saved to `runs/my_run/init.json` together with the exact command-line
arguments that repeat it without the window.

**Live** — the video plays in a window; click any flake at any moment and it is
outlined and tracked as the video plays. Click another flake to switch.

```bash
python -m flaketrack live --video data/raw/recording2.avi            # recorded video
python -m flaketrack live --camera 0                                 # microscope camera
python -m flaketrack live --video data/raw/recording2.avi --out runs/live   # also save CSV
```

| key / mouse | action |
|---|---|
| left click | track the flake under the cursor (switches if one is already tracked) |
| right click | stop tracking |
| Space | pause / resume (you can click while paused to pick precisely) |
| Esc or q | quit |

Live speed (tracking + drawing, this desktop): recording2 (2736 px, 30 fps video) 28 fps;
recording1 and recording4 (5440 px, 10 fps video) 10 fps, i.e. real time in all cases.
`--camera N` works for cameras that the operating system sees as an ordinary video device
(USB/UVC); scientific cameras that need a vendor SDK need a small adapter (not written yet).
With a camera the window always shows the newest image; if tracking is slower than the
camera, frames are skipped rather than queued, so the view never lags.

**Headless** (scripts, batch runs, the lab machine over ssh):

```bash
# a point inside the flake
python -m flaketrack track --video data/raw/recording2.avi --out runs/r2 --init-point 1320 720

# or a box around it (x y width height)
python -m flaketrack track --video data/raw/recording2.avi --out runs/r2 --init-box 1260 660 130 120

# or a mask image you drew yourself (white = flake, same size as the video)
python -m flaketrack track --video data/raw/recording2.avi --out runs/r2 --init-mask my_mask.png
```

Useful options: `--debug` (extra diagnostic videos and plots in `OUT/debug/`),
`--max-frames 100` (quick test), `--config my.yaml` (override any setting, see §6),
`--refiner none` (motion only, faster, outline shape frozen).

**Several flakes.** Any flake can be selected. Each run follows one flake; for several,
run once per flake and draw them together:

```bash
python -m flaketrack track --video data/raw/recording2.avi --out runs/multi/A --init-point 1320 720
python -m flaketrack track --video data/raw/recording2.avi --out runs/multi/B --init-point 1700 900
PYTHONPATH=. python scripts/combine_runs.py --video data/raw/recording2.avi \
    --runs runs/multi/A runs/multi/B --out runs/multi/combined.mp4
```

`combine_runs.py` also checks that the distances between the flakes stayed constant
(they sit on the same substrate), which catches a run that slipped onto another flake.
Six flakes on recording2: all frames OK, distances constant to 0.74 px (median std) while
the stage moved ~750 px.

**Outputs** in `--out`:

| file | content |
|---|---|
| `tracked.mp4` | video with the outline: green = OK, yellow = LOW, red **LOST** label = no outline |
| `track.csv` | one row per frame: `frame, time_s, cx, cy, area_px, angle_deg, bbox_x, bbox_y, bbox_w, bbox_h, confidence, status` (full-res pixels; geometry is empty on LOST frames) |
| `masks.jsonl` | one line per frame with the outline polygon(s) in full-res pixels |
| `summary.json` | speed (fps), OK/LOW/LOST counts and frame ranges, how the flake was selected |

## 3. How it works

The program works on a copy of each frame shrunk to at most 960 px wide (for speed) and
converts results back to full resolution at the end.

**Contrast normalisation.** A thin flake changes the reflected light by a *fraction*:
a few percent for few-layer flakes. The program divides each frame by a heavily blurred
copy of itself. The blur removes the flake but keeps slow variations (vignetting, uneven
illumination, exposure drift), so the ratio is ≈1.0 on bare substrate and e.g. 0.94 on a
flake that is 6 % darker, independent of where in the field it sits.

**Selecting the flake.** From your click, the program grows a region of similar contrast
(flood fill), trying stricter-to-looser tolerances and stopping just before the region
suddenly "leaks" into the substrate. GrabCut (below) then tidies the outline.

**Motion from edges around the flake.** Each frame, the program estimates how the flake
moved since the previous frame: a shift and a small rotation. It compares *edge images*
(where brightness changes sharply) in a window around the flake, giving most weight to a
band along the flake's outline. Edges rather than colours, because at stamp contact the
flake's colour flips but its outline does not. It also measures how the whole field of
view moved; if the flake appears to jump in a way the substrate did not, that is treated
as "probably a different flake" rather than accepted.

**GrabCut refinement.** The predicted outline is then fitted to the actual image with
GrabCut, a standard method that learns two colour models — "flake" and "background" —
from a band around the prediction and assigns each pixel to the better one. It relearns
both models every frame, so it follows the flake through colour changes (contact,
exposure) instead of looking for the colour it had in frame 0.

**Confidence and LOST.** Every frame gets a confidence between 0 and 1: the product of
(a) how well the refined outline agrees with the motion prediction, (b) how close its area
is to the recent typical area, and (c) how reliable the motion estimate was. Because it is
a product, any one bad sign is enough to fail. At 0.6 or above the frame is **OK** and the
new outline is accepted. Below, the frame is **LOW** and the program keeps the motion
prediction instead. After 15 LOW frames in a row it reports **LOST**, draws no outline,
and keeps predicting where the flake should be; it returns to OK only after 3 consecutive
good frames. The design rule is: never draw a confident outline on the wrong object —
an honest LOST is better.

## 4. Results

Synthetic clip: a generated video with exact ground truth (faint flake, an identical-looking
distractor 13 px away, stage drift and rotation, ±8 % exposure drift, a colour flip and
slow slip at frame 180). Real clips: four recordings from our microscope, flakes chosen
by hand. IoU = overlap between predicted and true outline (1 = perfect, ≥ 0.8 is a good
outline).

From `runs/results.md` (`python scripts/make_results.py`):

| clip | frames labelled | mean IoU | % IoU≥0.5 | % IoU≥0.8 | LOST rate | fps |
|---|---|---|---|---|---|---|
| synthetic (exact GT) | 300 | 0.982 | 100.0 | 100.0 | 0.0% | 25.6 |
| recording1 (5440×3648, 10 fps) | 0 (not labelled) | – | – | – | 0.0% | 10.3 |
| recording2 (2736×1824, 30 fps) | 0 (not labelled) | – | – | – | 0.0% | 19.2 |
| recording3 (2736×1824, 30 fps) | 0 (not labelled) | – | – | – | 0.0% | 18.3 |
| recording4 (5440×3648, 10 fps) | 0 (not labelled) | – | – | – | 0.0% | 9.7 |

Speeds are end to end (reading, tracking, writing the video) on a 16-core desktop; the
requirement is ≥ 5 fps.

**Read this table carefully.**

- **The real clips have no accuracy numbers yet.** Nobody has hand-labelled them; a 0 %
  LOST rate only means the tracker never *said* it was lost. By eye (sample frames,
  including mid-move) the outlines sit on the flake in all four clips, but that is not a
  measurement.
- **The synthetic clip is easier than the real ones**: no repeated frames, slower motion.
  0.982 is an upper bound, not an expected real-world score.

**Known failures:**

| case | what happens | frames |
|---|---|---|
| Flake leaves the field of view (recording2, flake at the right edge, `runs/final/recording2_edge`) | Correctly goes LOW then LOST when it leaves. When the stage brings it back (~frame 200) it is **never recovered**: while sliding out, the partly visible flake was accepted as the outline, so the program now looks for a sliver. | OK 52, LOW 15, LOST 411 of 478 |
| Two flakes touching (recording4) | The initial outline includes a small flake touching the selected one; it is then tracked consistently, i.e. consistently a bit too large. Fix: `[` in the GUI or a box. | all OK, outline too big |
| Click on bare substrate | Accepted if the noise happens to form a small blob; the program then "tracks" a patch of substrate. | — |

![Failure: flake leaving the field of view](img/failure_edge.jpg)

*Left to right: the flake at the right edge (OK); sliding out (LOW); back in view at
frame 261 but still LOST — the debug view shows the prediction (blue) is only the sliver
that was visible as it left.*

## 5. Limitations and next steps

- **SAM 2.** A learned segmentation model could replace GrabCut for difficult flakes. The
  hook exists (`--refiner`), a `sam2` branch exists, but no SAM 2 code has been written
  yet. It would need a GPU on the lab machine to keep ≥ 5 fps.
- **Contact frames.** None of our four recordings contains an actual stamp contact; the
  colour flip and slip at contact are tested only on the synthetic clip. The first real
  transfer video is the most important next test.
- **Labelled data.** Accuracy on real clips is unknown until frames are labelled.
  `python -m flaketrack.eval.labels edit labels/recording2/` opens an editor on frames
  that are already exported, with the tracker's outline as a starting draft; fix and save
  a few frames per clip, then `python scripts/make_results.py`.
- **Flakes leaving the frame** (above). Planned fix: never accept an outline that touches
  the image border as the new reference shape.
- **No search when lost.** If the flake is lost while in view, the program only looks
  where it predicts the flake to be; it does not search the whole frame.
- **Measuring slip and rotation during transfer.** `track.csv` gives the flake's position
  and angle *in the image*. Image position = stage motion + flake motion relative to the
  substrate. To get slip (flake relative to substrate) you need the substrate's motion too:
  the program estimates it every frame (for the identity check) but does not yet write it
  to the CSV — adding `scene_dx, scene_dy` columns is a small, planned change. Then slip
  = cumulative (`cx`, `cy`) change − cumulative scene motion, and `angle_deg` change gives
  the flake's rotation (the stage itself does not rotate in our recordings).
- **Speed** was measured on a fast desktop; check on the lab machine with
  `summary.json["fps"]`. If it is below 5 fps, set `refine.every: 2` first (see §6).

## 6. All settings

Defaults live in `flaketrack/config.py` and are mirrored in `config.yaml`. To change a
value, write a small YAML file with only that value and pass `--config`; unknown names
are rejected (so typos are caught).

```yaml
# example: faster on a slow machine
refine:
  every: 2
```

Sizes in px are at processing scale (≤ 960 px wide) unless stated.

| setting | default | meaning |
|---|---|---|
| `process.max_side` | 960 | longest side of the shrunk working copy of each frame |
| `contrast.blur_sigma` | 50 | blur radius for the "background" the frame is divided by |
| `contrast.downsample` | 8 | the blur is computed on a 1/8-size copy (speed) |
| `contrast.levels_per_percent` | 4 | display scale of contrast: 1.0 → grey 128, each 1 % → 4 grey levels |
| `edge.pre_blur_sigma` | 1.0 | smoothing before edge detection (suppresses pixel noise) |
| `edge.norm_percentile` | 99 | edge strength scaled by this percentile |
| `init.median_ksize` | 5 | noise filter before the flood fill |
| `init.seed_patch` | 5 | the click's colour = average of a 5×5 patch |
| `init.tolerances` | 4 … 50 | flood-fill tolerances tried, strict to loose |
| `init.max_growth` | 2.5 | stop before a tolerance step grows the region more than 2.5× (a leak) |
| `init.max_area_frac` | 0.25 | … or makes it larger than 25 % of the frame |
| `init.min_area_frac` | 0.0003 | the growth test starts only once the region is this large |
| `init.grabcut_iters` | 5 | GrabCut iterations when tidying the first outline / box |
| `init.core_erode_frac` | 0.15 | "surely flake" core = outline shrunk by 15 % of its radius |
| `init.ring_dilate_frac` | 0.35 | "surely background" = beyond the outline grown by 35 % |
| `init.min_ring_px` | 3 | minimum shrink / grow, px |
| `init.crop_margin_px` | 10 | extra margin of the GrabCut window |
| `init.min_grabcut_iou` | 0.5 | keep the flood fill if GrabCut disagrees with it strongly |
| `init.box_margin_frac` | 0.3 | box selection: margin around the box, fraction of box size |
| `motion.pad_min_px` | 40 | search window = flake box padded by at least 40 px … |
| `motion.pad_frac` | 0.75 | … or 0.75 × flake size, whichever is larger |
| `motion.band_px` | 10 | width of the band along the outline that dominates the motion estimate |
| `motion.min_roi_px` | 16 | smaller search window → motion marked unreliable |
| `motion.ecc_iters_coarse` | 40 | iterations of the alignment at half resolution |
| `motion.ecc_iters_fine` | 40 | iterations at full working resolution |
| `motion.ecc_eps` | 1e-4 | alignment stops when it improves less than this |
| `motion.ecc_gauss` | 5 | internal smoothing of the alignment |
| `motion.min_corr` | 0.30 | alignment quality below this → try the fallback method |
| `motion.phase_min_response` | 0.10 | fallback quality below this → motion unreliable |
| `motion.max_step_frac` | 0.5 | a step larger than max(0.5 × flake size, … |
| `motion.max_step_px` | 50 | … 50 px) is rejected (our stage moves up to 44 px/frame) |
| `motion.max_rot_deg` | 5 | rotation larger than 5°/frame is rejected |
| `motion.scene_max_side` | 480 | the whole-field motion is measured on a 480 px copy |
| `motion.scene_min_response` | 0.3 | whole-field motion below this quality is not used |
| `motion.identity_tol_px` | 10 | flake may move up to 10 px differently from the substrate per frame |
| `motion.max_coast_frames` | 5 | without any motion estimate, keep the last velocity for 5 frames, then stop |
| `refine.method` | classical | `classical` (GrabCut) or `none` (motion only) |
| `refine.every` | 1 | refine every N-th frame (2 = roughly twice as fast refinement) |
| `refine.fg_erode_px` | 4 | "surely flake" = prediction shrunk by 4 px |
| `refine.bg_dilate_px` | 10 | "probably background" out to 10 px beyond the prediction |
| `refine.crop_margin_px` | 10 | "surely background" margin beyond that |
| `refine.grabcut_iters` | 1 | GrabCut iterations per frame |
| `refine.stretch_percentiles` | [1, 99] | contrast stretch of the window before GrabCut |
| `refine.open_px` | 1 | removes 1-px spurs from the refined outline |
| `track.ok_threshold` | 0.6 | confidence needed for OK |
| `track.lost_after` | 15 | LOST after more than 15 bad frames in a row |
| `track.recover_frames` | 3 | good frames in a row needed to leave LOST |
| `track.area_ema` | 0.1 | how fast the "typical area" follows accepted outlines |
| `track.w_iou` | 1.0 | weight (exponent) of the prediction/refinement agreement in the confidence |
| `track.w_area` | 1.0 | weight of the area check |
| `track.w_motion` | 1.0 | weight of the motion quality |
| `track.prefetch_frames` | 4 | frames decoded ahead in a background thread |
| `output.video_name` | tracked.mp4 | name of the overlay video |
| `output.csv_name` | track.csv | name of the CSV |
| `output.masks_name` | masks.jsonl | name of the polygon file |
| `output.video_max_side` | 1920 | overlay video width; 0 = full resolution (slow for 5440 px input) |
| `output.transcode_h264` | true | convert the video to H.264 if ffmpeg is installed |
| `output.crf` | 20 | H.264 quality (lower = better and larger) |
| `output.line_px_per_1000` | 2.0 | outline thickness per 1000 px of video width |
| `output.polygon_decimals` | 1 | decimals of polygon coordinates in masks.jsonl |

For a guided walk-through of the code, outputs and workflow, see
[TUTORIAL.md](TUTORIAL.md).
