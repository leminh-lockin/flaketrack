# flaketrack tutorial

A guided tour for whoever maintains or presents this project: what each part does, what
to run, what to look at in the outputs, how to tell good tracking from bad, and where to
change things. Read the [README](../README.md) first for the short version.

Contents

1. The mental model
2. Repository map
3. Your first hour
4. Tracking your own clip
5. Reading the outputs
6. Debug mode: what to look at when something goes wrong
7. Measuring accuracy (synthetic data and hand labels)
8. Changing settings safely
9. Measuring slip and rotation during transfer
10. Code tour: one frame through the pipeline
11. Design decisions and why they were made
12. Extending the project
13. Glossary
14. Checklists

---

## 1. The mental model

```
frame 0 ──► INIT: click → flood fill on contrast image → GrabCut tidy-up → mask₀
                                                                         │
for every next frame:                                                    ▼
   ┌────────────────────────────────────────────────────────────────────────────┐
   │ 1 PREPROCESS  shrink to ≤960 px; contrast = frame / blurred frame           │
   │ 2 MOTION      how did the flake move? (edges around it, ECC alignment)      │
   │               how did the whole field move? (phase correlation)             │
   │               disagree by >10 px → "probably another flake" → reject        │
   │ 3 PREDICT     warp the trusted outline by the accumulated motion            │
   │ 4 REFINE      GrabCut around the prediction → outline fitted to this image   │
   │ 5 CONFIDENCE  agreement × area stability × motion quality                    │
   │ 6 STATUS      ≥0.6 OK (accept refined) │ LOW (keep prediction) │ LOST        │
   │ 7 OUTPUT      outline on video, row in CSV, polygon in masks.jsonl          │
   └────────────────────────────────────────────────────────────────────────────┘
```

Two ideas carry the whole design:

- **Predict, then verify.** Motion says where the flake *should* be; refinement looks at
  the image and says where it *is*. When the two agree, trust the result. When they don't,
  say so (LOW / LOST) rather than guess.
- **Never draw a confident outline on the wrong object.** Every safeguard (identity check
  against the whole-field motion, product-style confidence, no outline when LOST) exists
  because a wrong outline that *looks* right is worse than an honest LOST.

## 2. Repository map

```
flaketrack/
  config.py       every tunable number, with a one-line comment (start here when tuning)
  preprocess.py   shrink frames, contrast image (frame / blurred frame), edge image
  masks.py        small mask utilities: IoU, area, bbox, centroid, polygons, morphology
  init_mask.py    frame 0: point → flood fill + GrabCut; box → GrabCut; file → load
  motion.py       frame-to-frame motion: ECC on edges, phase-correlation fallback,
                  whole-field (scene) motion, plausibility checks
  refine.py       Refiner interface; ClassicalRefiner (GrabCut); NoneRefiner
  track.py        the main loop: MotionTracker, confidence(), StatusMachine, outputs, --debug
  video_io.py     threaded reader, overlay/plain video writers, CSV and JSONL writers
  gui.py          the --gui window (thin; logic in Selection)
  live.py         `flaketrack live`: play video/camera, click to track in real time (LiveSession)
  cli.py          command-line parsing → track.run()
  eval/
    synthetic.py  generates a test video with exact ground truth
    metrics.py    scores a run against synthetic GT or hand labels; worst-frame montage
    labels.py     export drafts for labelling; the label editor
scripts/
  inspect_videos.py   first look at raw clips: contact sheet, brightness, motion plots
  contact_sheet.py    contact sheet of a video with GT outlines
  make_results.py     builds runs/results.md and worst-frame montages
  make_demo.py        builds runs/demo.mp4 and the README images
tests/                pytest suite (94 tests, ~1 minute)
config.yaml           all defaults, editable copy
data/raw/             your videos (not in git)
runs/                 all outputs (not in git)
labels/               exported frames, drafts, and your hand labels gt_*.png
```

Reading order if you want to understand the code: `track.py` (`run()` at the bottom,
then `MotionTracker`, `confidence`, `StatusMachine`) → `motion.py` (`estimate`) →
`refine.py` → `init_mask.py`. Everything else is support.

## 3. Your first hour

```bash
source .venv/bin/activate
pytest -q                                              # 1. everything passes?

python -m flaketrack.eval.synthetic --out runs/synth   # 2. make the synthetic test video
python scripts/contact_sheet.py --video runs/synth/video.mp4 --masks runs/synth/gt_masks \
    --frames 0 90 179 180 270 --out runs/synth/sheet.png

python -m flaketrack track --video runs/synth/video.mp4 --out runs/try1 \
    --init-point 319 238 --debug                       # 3. track it (point from runs/synth/init.json)

python -m flaketrack.eval.metrics --run runs/try1 --gt runs/synth \
    --montage runs/try1/worst.png                      # 4. score it
```

What to look at:

1. `runs/synth/sheet.png` — the synthetic flake is deliberately faint; at frame 180 it
   flips from darker to brighter (simulated stamp contact).
2. `runs/try1/tracked.mp4` — the outline should stay on the flake, green throughout,
   including after frame 180.
3. The metrics printout — expect mean IoU ≈ 0.98, 0 LOST.
4. `runs/try1/debug/confidence.png` — confidence flat near 1, area flat, status all green.
   This is what *healthy* looks like; remember it for comparison.

Then run a real clip with the GUI (§4) and look at the same things.

## 4. Tracking your own clip

1. **First look at the raw video** (once per new batch of recordings):
   `python scripts/inspect_videos.py` → `runs/inspect/`. Check resolution and fps,
   whether the corner brightness wanders (auto-exposure on?), and when the stage moves.
   Facts about our current recordings are in the project rules → "Data facts".
2. **Pick the flake**: `--gui`, click inside the flake. Check the green outline covers
   the flake and nothing else:
   - outline too small (only part of the flake) → `]` to raise tolerance;
   - outline spills onto the substrate or a neighbour → `[` to lower it;
   - flakes touching each other → use `b` and drag a box, or draw a mask yourself.
3. **Run**, then **always watch `tracked.mp4`** at least once. Statistics can look fine
   while the outline sits on the wrong thing.
4. **Check `summary.json`**: `fps` (must be ≥ 5 on the lab machine), `counts`,
   `low_ranges` / `lost_ranges` (go to those frames in the video), `init` (what the
   initial selection found).

The headless equivalent of a GUI session is printed when you accept, and saved in
`OUT/init.json` (`args`). If you changed the tolerance by hand, that command uses the
saved mask (`--init-mask OUT/init_mask.png`), because the automatic tolerance would
pick a different outline.

## 5. Reading the outputs

`track.csv`, one row per frame, all geometry in **full-resolution pixels of the input**:

| column | meaning | notes |
|---|---|---|
| `frame`, `time_s` | index and time (index / video fps) | |
| `cx`, `cy` | centroid of the outline | image coordinates, y points down |
| `area_px` | area in pixels² | multiply by (µm/px)² for physical area |
| `angle_deg` | orientation: initial long-axis angle + accumulated rotation | does not wrap at ±90°; changes = rotation of the flake *in the image* |
| `bbox_*` | bounding box | |
| `confidence` | 0–1 (see README §3) | |
| `status` | OK / LOW / LOST | geometry columns are **empty** on LOST frames |

Load it in Python without extra packages:

```python
import csv, numpy as np
rows = list(csv.DictReader(open("runs/r2/track.csv")))
ok = [r for r in rows if r["status"] == "OK"]
t  = np.array([float(r["time_s"]) for r in ok])
cx = np.array([float(r["cx"]) for r in ok])
cy = np.array([float(r["cy"]) for r in ok])
```

`masks.jsonl`: one JSON object per line, `{"frame", "status", "polygons": [[[x, y], ...]]}`.
Rasterise with `flaketrack.masks.from_polygons(polys, (height, width))`.

How to read the status in practice:

- **Long OK stretches with flat confidence** — normal.
- **Short LOW blips** (1–5 frames) during fast stage moves — normal; the prediction carries
  the outline through.
- **LOW that does not end, area drifting** — the outline is degrading; watch that part of
  the video.
- **LOST** — the program does not know where the flake is. Check whether the flake really
  left the view, was picked up, or is hidden. Re-run with `--debug` to see why.

## 6. Debug mode: what to look at when something goes wrong

`--debug` writes `OUT/debug/`:

| file | what it shows | what to look for |
|---|---|---|
| `frame0_contrast_u8.png` | the contrast image the selection works on | is the flake clearly different from the substrate here? |
| `frame0_init.png`, `init_info.json` | first outline; tolerances tried and the region size at each | a jump in `flood_steps` area = where it leaked |
| `motion.mp4` | blue = previous outline, green = predicted; grey box = search window | does green land on the flake? |
| `motion.csv` | per frame: `dx, dy, dtheta_deg, corr, method, reliable, coast, scene_dx, scene_dy, scene_resp, refine, note` | `reliable=0` and `note` explain rejections; `coast` says how the flake was moved when unsure |
| `refine.mp4` | blue = prediction, green = refined outline, status text | green should hug the flake; disagreement = low confidence |
| `confidence.png`, `confidence.csv` | confidence and its three parts, area vs reference, status over time | which part drops first tells you the cause |

Symptom → likely cause → what to try:

| symptom | likely cause | try |
|---|---|---|
| LOST right after a fast stage move | step rejected as implausible (`note`: "step … > …") | check the move size in `motion.csv`; raise `motion.max_step_px` *and re-run everything* (§8) |
| outline slides off during moves but says OK | motion estimate wrong, refinement followed it | look at `motion.mp4`; if `scene_dx` disagrees with `dx`, consider lowering `motion.identity_tol_px` |
| area slowly shrinks / grows | refinement eating into the flake or the substrate | `refine.mp4`; check contrast of the flake; `refine.fg_erode_px`, `bg_dilate_px` |
| confidence drops at contact | colour flip larger than GrabCut adapts to in one frame | `confidence.png` → `c_iou`; try `refine.grabcut_iters: 2` |
| never recovers after flake leaves and returns | partial (cut-off) outline became the reference | known limitation (README §5) |
| fps < 5 | large frames, slow machine | `refine.every: 2`, then smaller `motion.pad_min_px`, then `process.max_side: 720` |

## 7. Measuring accuracy

**Synthetic** (exact ground truth, any time):
`python -m flaketrack.eval.metrics --run runs/X --gt runs/synth` reports mean IoU,
the share of frames with IoU ≥ 0.5 / ≥ 0.8, LOST rate, fps, before/after contact, and the
5 worst frames. Use it after *every* code or setting change (the project rules requires it).

**Real clips** need hand labels:

```bash
# drafts are already exported for recording1-4; for a new run:
python -m flaketrack.eval.labels export --run runs/final/recording2 \
    --video data/raw/recording2.avi --every 10 --out labels/recording2/
python -m flaketrack.eval.labels edit labels/recording2/
```

In the editor the magenta overlay starts as the tracker's own outline (a *draft*).
Left-drag paints flake, right-drag erases, `[` `]` brush size, `n`/`p` next/previous,
`h` hides the overlay to see the edge, **`s` saves** → `gt_<frame>.png`. Only saved
frames count. Be strict: label the flake as you see it, not as the draft suggests —
otherwise you measure agreement with the tracker, not accuracy. 10–20 frames per clip,
spread over the clip and including the hard moments (moves, contact), is a good start.

Then `python scripts/make_results.py` rebuilds `runs/results.md` and
`runs/worst_<clip>.png` (prediction green, ground truth magenta).

Interpreting IoU: 1.0 perfect; 0.9 = a pixel or two off along the edge; 0.8 = clearly
right flake, visibly imperfect outline; < 0.5 = wrong place or badly wrong shape;
0 = LOST (no outline) or a different object. Report mean IoU *and* the share ≥ 0.5,
because a few total failures hide inside a good mean.

## 8. Changing settings safely

- Make a YAML with only what you change and pass `--config my.yaml`; do not edit
  defaults casually. Unknown names fail loudly.
- the project rules rule: **never tune a threshold to fix one clip without saying so and
  re-running the synthetic test and the other clips.** A setting that fixes recording1
  can break recording3. Re-run all, compare `summary.json`s and watch the videos.
- Thresholds already changed from the original spec, with reasons (git history and
  comments in `config.py` have details): `motion.max_step_px` floor (50 px; real stage
  moves reach 44 px/frame), `motion.max_rot_deg` (5°; the stage does not rotate),
  confidence as a product instead of an average.

## 9. Measuring slip and rotation during transfer

Goal: does the flake slide or rotate relative to the substrate when the stamp touches it?

- What `track.csv` gives: flake position and angle **in the image**.
- Image motion = stage motion + flake-relative-to-substrate motion.
- Rotation: the stage does not rotate in our recordings, so changes in `angle_deg` across
  contact are flake rotation directly.
- Translation: you need the substrate's motion too. The tracker already measures it each
  frame (`scene_dx`, `scene_dy` in `debug/motion.csv`, processing-scale pixels per frame;
  multiply by full-res width / processing width). Until it is added to `track.csv`:

```python
import csv, json, numpy as np
run = "runs/transfer1"                           # tracked with --debug
s = json.load(open(f"{run}/summary.json"))
k = s["size"][0] / s["processing_size"][0]       # processing px -> full-res px
m = list(csv.DictReader(open(f"{run}/debug/motion.csv")))      # frames 1..N-1
t = list(csv.DictReader(open(f"{run}/track.csv")))             # frames 0..N-1
scene = np.cumsum([[float(r["scene_dx"]) * k, float(r["scene_dy"]) * k] for r in m], axis=0)
scene = np.vstack([[0, 0], scene])
pos = np.array([[float(r["cx"] or "nan"), float(r["cy"] or "nan")] for r in t])
slip = (pos - pos[0]) - scene                    # flake motion relative to the substrate, px
```

Caveats:

- Scene motion is accurate to < 1 px per frame on our clips, but errors accumulate over
  hundreds of frames; compare slip just before vs. just after contact rather than over the
  whole clip.
- **Ignore frames where the outline touches the image border.** Only the visible part of
  the flake is outlined there, so its centroid lags. Checked on recording2 (flake at the
  right edge): slip is ≈ 1 px while the flake is fully visible (frame 45, after a 12 px
  stage move) but reads −10 to −13 px at frames 49–51 as the flake slides out of view —
  an artefact, not slip.
- Convert px to µm with the objective's calibration.

## 10. Code tour: one frame through the pipeline

In `track.run()` (the live window runs the same `FlakeTracker.step` per frame):

1. `VideoReader` (background thread) decodes the frame and makes two shrunk copies:
   processing size (≤ 960 px) and overlay-video size (≤ 1920 px).
2. Frame 0: `initial_mask()` → `init_mask.from_point/from_box/from_file`. Creates
   `MotionTracker`, sets the reference area.
3. Later frames: `MotionTracker.predict(proc)`:
   - `SceneMotion.update` → whole-field shift (phase correlation on a 480 px edge image);
   - `motion.estimate` → flake shift + rotation: ECC on edge images in a window around
     the current outline, tried from up to three starting guesses (last velocity, scene
     motion, no motion); each result checked: step size, rotation, agreement with scene;
     phase correlation as fallback;
   - if unreliable, coast on scene motion (or briefly on velocity);
   - predicted mask = trusted mask warped by the motion accumulated since it was set.
4. `refiner.update(proc, predicted)` → refined mask + `status` (refined / skipped /
   off / failed).
5. `confidence(...)` → value and its three parts.
6. `StatusMachine.step(conf)` → OK / LOW / LOST and whether to accept.
7. `tracker.commit(mask, rebase=...)` — the refined mask becomes the new trusted outline
   only if it was accepted *and* actually fitted by GrabCut.
8. Outputs: overlay frame, CSV row, JSONL line; `--debug` extras.

## 11. Design decisions and why they were made

| decision | why |
|---|---|
| contrast = frame / blurred frame | flakes change reflectance by a fraction; division removes vignetting and exposure drift |
| motion on edge images | colour flips at contact; outlines do not |
| band around the outline weights the motion estimate | after pickup the flake moves with the stamp, not with the substrate |
| prediction = trusted mask × accumulated motion | re-drawing the mask every frame rounds away sub-pixel motion (0.4 px/frame would never move) |
| scene-motion identity check | without it, a vanished flake was handed to an identical neighbour 48 px away at confidence 0.98 |
| confidence is a product | with an average, a mask shrunk to 36 % of its area still passed |
| nothing accepted while LOST until 3 good frames | a single lucky frame must not re-anchor the track |
| no outline on LOST frames | hard requirement: never a confident outline on the wrong object |
| multiple ECC starting guesses | 20–30 % of frames during our stage moves are exact repeats; the velocity guess is then 2× wrong |
| work at ≤ 960 px, write video at ≤ 1920 px | speed: full-res 5440 px frames cost ~200 ms just to encode |
| OpenCV 5 workarounds | `phaseCorrelate` modifies its input and has a 0.5 px bias on odd sizes; we copy and crop to even sizes |

## 12. Extending the project

- **New refiner (e.g. SAM 2):** subclass `Refiner` in a new `refine_sam2.py`, import
  torch/sam2 lazily inside it, return `(mask, {"status": "refined" | "failed" ...})`,
  register in `refine.make_refiner` and the `--refiner` choices. The confidence and status
  logic work unchanged. Develop on the `sam2` branch.
- **New CSV column:** add to `video_io.CSV_COLUMNS` and fill it in `track.frame_row`
  (e.g. cumulative scene motion for slip, §9).
- **Fix the edge failure:** in `run()`, do not `rebase` when the accepted mask touches the
  image border (`masks.bbox` against the frame size). Add a test like
  `tests/test_review_fixes.py::test_flake_leaving_and_reentering_frame_is_reacquired`
  but with the flake leaving through an edge *while OK* (partial masks).
- **Always verify** (the project rules): `pytest -q`; synthetic eval; at least one real clip,
  watching the video; report the exact commands and numbers.

## 13. Glossary

- **Processing scale** — the shrunk copy (≤ 960 px) everything is computed on.
- **Contrast image** — frame ÷ blurred frame; 1.0 = substrate.
- **Edge image** — strength of brightness change at each pixel; outlines light up.
- **ECC** (Enhanced Correlation Coefficient) — an alignment method: finds the shift and
  rotation that best overlay two images; its score ("correlation", 0–1) measures the fit.
- **Phase correlation** — a fast way to find a pure shift between two images using the
  Fourier transform; its "response" (0–1) measures how clear the answer is.
- **Scene motion** — how the whole field of view moved (the stage).
- **Flood fill** — grow a region from a seed pixel over neighbours of similar value.
- **GrabCut** — splits an image window into foreground and background by learning a
  colour model for each from a rough initial labelling (the *trimap*: surely flake,
  probably flake, probably background, surely background).
- **IoU** (intersection over union) — overlap of two outlines: shared area ÷ combined area.
- **OK / LOW / LOST** — see README §3.

## 14. Checklists

**Before a measurement session** — `pytest -q`; a 100-frame test run on one recording
(`--max-frames 100`) to check fps on that machine; exposure locked (the project rules data facts).

**After every tracking run** — watch `tracked.mp4`; read `summary.json` (fps, counts,
ranges); jump to every LOW/LOST range in the video.

**Before presenting results** — real clips labelled (§7); `runs/results.md` regenerated;
worst-frame montages looked at; failures stated, not hidden (README §4 lists the known
ones).
