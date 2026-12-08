# flaketrack

**Tracking atomically thin 2D-material flakes and the transfer stamp in optical microscope video.**

When you build a van der Waals heterostructure, you pick up flakes one atomic layer thick with
a polymer stamp under a microscope. flaketrack follows a chosen flake through that video, and
also follows the stamp's contact region as it spreads and retreats. You click the flake once.
After that, each frame gets an outline, a position, and an OK / LOW / LOST status.

The hard cases are flakes that are only a few pixels wide or only a few percent brighter than
the substrate. Those are the ones that matter for assembly, and the ones classical computer
vision loses.

![Tiny flake: original, classical tracker, GPU tracker](assets/demo_tiny.jpg)

*A flake about 6 px across in a 2736×1824 frame, zoomed about 20×. The classical tracker reports
LOST. The GPU tracker keeps a tight outline on it through the whole stage scan. Below is the full
camera view, with the zoomed region in the red box.*

<img src="assets/full_view_tiny.jpg" width="420" alt="Full camera view with the tracked region boxed">

---

## Results at a glance

Tested on **22 hand-picked hard flakes** (tiny, thin or faint) in 5 real lab videos, 2 of them
held out from all development. Full tables and how each number was measured are in
[docs/RESULTS.md](docs/RESULTS.md).

| | Classical tracker | GPU tracker |
|---|---|---|
| Cases on target in at least 95% of frames | 3 / 22 (lenient check) | **22 / 22** (strict check) |
| Worst case on the strict check (right place *and* still looks like the clicked flake) | – | **98%** of frames |
| Outline vs. visible edge, mean | – | **0.53 px** (85% of frames within 1 px) |
| Synthetic benchmark, mean IoU (32 held-out clips) | 0.244 | **0.663** |
| Synthetic benchmark, flakes under 100 px | 0.003 | **0.443** |
| Synthetic benchmark, faint flakes (under 7% contrast) | 0.111 | **~0.49** |

![Very faint flake](assets/demo_faint.jpg)

*A flake with about 3% contrast under the stamp. The classical tracker says OK, but its outline
covers a region millions of pixels in size, larger than the whole panel. The GPU tracker
outlines the flake itself.*

![Stamp contact tracking](assets/demo_stamp_contact.jpg)

*Stamp contact tracker, no click needed. Left: raw frame. Right: the accepted contact boundary
(green), found from the Newton's-ring fringes around it.*

---

## What is in this repository

| Component | What it does | How |
|---|---|---|
| **GPU flake tracker** (`flaketrack/learned/`) | Click-to-track for tiny and faint flakes. | Prompted U-Net trained only on physics-simulated video, plus camera-motion estimation, appearance matching and sub-pixel edge refinement. |
| **Classical flake tracker** (`flaketrack/`) | Click-to-track with GUI, headless and **live** modes (recorded video or camera, 10–28 fps). | Flood fill, edge-based motion, GrabCut, product-of-signals confidence. |
| **Stamp contact tracker** (`src/trackers/stamp.py`, `touchdown.py`) | Finds the stamp's contact region with no click. Reports contact area, a fitted ellipse and front velocity per frame, plus touchdown events. | Scores uniform regions by the interference fringes around them: fringe periodicity and fringes getting finer outward. |
| **Synthetic video generator** (`flaketrack/learned/render.py`, `optics.py`) | Exact-ground-truth training and test clips. | Thin-film interference colours, contrast change at stamp contact, optical blur, stage motion, on real background frames. |
| **Evaluation harnesses** | Score any tracker the same way. | Synthetic IoU split by flake size and contrast (`bench.py`). Label-free real-video checks (`realtest.py`, `edgefit.py`). |

## Why this is hard

- **Tiny contrast.** A single-layer flake differs from the substrate by 1–5% in one colour
  channel. It is visible only through thin-film interference.
- **Contrast changes when the stamp touches down.** Polymer replaces air in the optical stack.
  The flake's contrast can drop or flip sign while the flake itself does not move. Any colour
  template from the first frame breaks.
- **Newton's rings.** Fringes around the contact zone have stronger edges than the flake and
  sweep across the view, so edge and optical-flow trackers latch onto them.
- **Tiny targets in huge frames.** Flakes can be about 6 px wide in 2736×1824 to 5440×3648 frames.
- **Fast stage scans.** Scans at 10 fps move the view by up to ~230 px per frame, with motion
  blur and repeated frames.
- **No labels.** There is no hand-labelled ground truth for real videos. The network is trained
  only on simulation.

The design rule throughout: **an honest LOST is better than a confident outline on the wrong
object.** An operator can re-click; they cannot spot a silently wrong box.

## How the GPU tracker works

1. **Pick.** One click on the first frame. Candidate windows are scored by how well the
   network's outline sits on real image edges, then refined at a flake-sized window.
2. **Outline.** A 2.07M-parameter prompted U-Net segments the flake the prompt points at.
   It was trained on 30k iterations of physics-rendered flakes on real background frames.
3. **Follow the camera.** Camera motion comes from translation-first ORB feature matching,
   with phase correlation as the fallback in texture-poor scenes. Duplicated frames are
   detected and skipped.
4. **Stay on *this* flake.** The flake's own image patch is matched with high-pass normalised
   cross-correlation at sub-pixel precision, with velocity and wide-search fallbacks. This runs
   only while the camera moves; on a still camera, moving fringes could pull the match away.
5. **Guards.** These stop the track from drifting or grabbing the wrong object:
   - an anchor in wafer coordinates against slow creep;
   - a size-consistency check against fast and slow area references;
   - uncertain frames never move the track;
   - off-screen position memory, so a flake that leaves the view is found again.
6. **Sharpen.** The edge is placed at half of the flake's contrast level, along its own colour
   direction, from a median of 5 registered frames. This outline is what gets reported.

Ideas that were tested and **not** adopted:
- **Diffusion-based sim-to-real image translation.** It did not improve accuracy, and its
  filter dropped 60% of the smallest flakes.
- **A retrain with stamp-like augmentations.** It was better on its own validation set but
  not on real video.
- **A colour-signature veto.** The flake's colour legitimately changes at contact.

Details: [docs/RESULTS.md](docs/RESULTS.md).

## Install

Python 3.10+ (tested with 3.14). `ffmpeg` is recommended for H.264 output.

```bash
git clone https://github.com/leminh-lockin/flaketrack.git
cd flaketrack
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # classical + stamp trackers
pip install -r requirements-gpu.txt      # GPU tracker (PyTorch; CUDA recommended)
pytest -q                                # 164 tests
```

The trained network weights ship with the repo: `models/flake_unet_v1.pt` (8 MB).

## Run

```bash
# GPU tracker: click position (x, y) in full-resolution pixels of frame 0
python -m flaketrack.learned.track --video my_video.avi --out runs/my_run --init-point 1497 387 --overlay

# Classical tracker, pick the flake in a window
python -m flaketrack track --video my_video.avi --out runs/my_run --gui

# Live: play a video or camera feed, click any flake to track it; stamp contact overlay on top
python -m flaketrack live --video my_video.avi
python -m flaketrack live --camera 0

# Stamp contact: area-vs-time report for a whole recording
python tools/contact_report.py --video transfer.mp4
```

Each run writes a CSV of per-frame position, area, angle and status, the outline polygons
(`masks.jsonl`), a `summary.json`, and optionally an overlay video.

## Reproduce the experiments

```bash
python -m flaketrack.learned.train --out runs/learned/v1 --iters 30000         # train
python -m flaketrack.learned.bench make && \
python -m flaketrack.learned.bench run --tracker learned --tag gpu             # synthetic benchmark
python -m flaketrack.learned.realtest run --tracker learned --tag gpu          # real cases
python -m flaketrack.learned.realtest stats --tags classical gpu
python -m flaketrack.learned.edgefit --tags gpu                                # edge accuracy
```

The lab videos themselves are not included.

## Documentation

- [docs/RESULTS.md](docs/RESULTS.md): full results, how each number was measured, limitations.
- [docs/USAGE.md](docs/USAGE.md): classical tracker in depth, covering every command, key and setting.
- [docs/TUTORIAL.md](docs/TUTORIAL.md): a walk through the code for new contributors.

## Status and next steps

- **Integration with the transfer setup's control system,** so that flake position and outline
  can be used during a transfer.
- **Image as input.** Give the system a picture of a flake, and it finds that flake in every
  frame without a click. Appearance matching already works after the first frame. Still to do:
  a whole-frame search on the first frame, and robustness to zoom, rotation and lighting.
- **GPU tracker in live mode.** Today it runs on recorded video. The classical tracker already
  runs live.
- **Hand-corrected real outlines,** for pixel-level accuracy numbers and fine-tuning.

Developed in the Zeng Lab (two-dimensional materials), 2026.
