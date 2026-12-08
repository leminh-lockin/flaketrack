# Results

The GPU tracker stays on the right flake in at least 98% of frames for all 22 hard real test
cases (19 of them at 100%). Its outlines sit on average 0.53 px from the visible edge. On the
synthetic benchmark it lifts mean IoU from 0.244 (classical) to 0.663, and on flakes under
100 px from 0.003 to 0.443.

All numbers are for the final GPU tracker (version tag `v1r`, network `models/flake_unet_v1.pt`)
unless a column says otherwise. They are as of December 2026.

---

## 1. Real lab videos

### Test set

There is no hand-labelled ground truth for our real recordings. Instead, 22 target flakes were
picked by zooming into frames, mostly the hardest ones: tiny, thin or faint.

| Video | Kind of footage | Cases | Held out from development? |
|---|---|---|---|
| Recording 2 (2736×1824, 30 fps) | stage scan | 4 tiny, 1 thin | no (backgrounds used in training) |
| Recording 4 (5440×3648, 10 fps) | fast stage scan, view jumps up to ~230 px/frame, blurred and repeated frames | 5 tiny, 2 thin | **yes** |
| Stamp pickup, middle hBN | stamp transfer, static camera, contact zone passes over flakes | 3 faint, 2 tiny | **yes** |
| Stamp video 260911175558 | stamp transfer, rainbow fringes | 2 tiny, 1 thin | no |
| Stamp pickup, bottom hBN | stamp transfer | 1 faint, 1 tiny (defocused) | no |

### How a frame is judged without labels

- **Strict check (the main number).** For a frame to pass, the outline centre must lie within
  max(half the flake's size, 6 px) of where the flake must be.
  - On a static camera (stamp videos), "where it must be" is the first-frame position.
  - On a moving camera, the flake is re-found independently in every checked frame from its
    first-frame image patch, with no frame-to-frame chaining (so no drift). Its colour must
    also still match the clicked flake.
- **Edge error.** Along the outline, measure where the image gradient actually peaks; 0 px means
  the outline sits exactly on the visible edge. This was checked on a synthetic disc: an outline
  1 px too small reads +0.98 px, and 1 px too big reads −0.99 px.
- **By eye.** Dense 40-frame sheets for every case were reviewed visually.

An earlier, more lenient check (within max(size, 40 px) of a feature-tracked path) was found to
pass frames where tiny flakes were outlined on empty substrate. That finding led to the strict
check and to the appearance-matching step in the tracker.

### Per-case results

Columns:
- **Classical:** share of frames on target under the earlier lenient check.
- **GPU strict:** share of in-view frames passing the strict check.
- **Edge error:** median edge error, in px.
- **≤ 1 px:** share of checked frames with edge error at most 1 px.

| Case | Kind | Frames in view | Flake area (px) | Classical | GPU strict | Edge error (px) | ≤ 1 px |
|---|---|---|---|---|---|---|---|
| r2_tiny_B | tiny | 478 | 37 | 0.03 | **1.00** | 0.25 | 100% |
| r2_tiny_H | tiny | 478 | 83 | 0.03 | **1.00** | 0.25 | 100% |
| r2_tiny_C | tiny | 383 | 166 | 0.04 | **1.00** | 0.25 | 100% |
| r2_tiny_A | tiny | 386 | 343 | 0.04 | **1.00** | 0.25 | 100% |
| r2_thin_E | thin | 318 | 1288 | 0.85 | **1.00** | 0.25 | 100% |
| r4_tiny_a | tiny | 164 | 176 | 0.00 | **1.00** | 0.25 | 100% |
| r4_tiny_c | tiny | 164 | 351 | 0.47 | **1.00** | 0.25 | 100% |
| r4_tiny_e | tiny | 164 | 206 | 0.00 | **0.98** | 0.25 | 100% |
| r4_tiny_i | tiny | 164 | 467 | 0.10 | **1.00** | 0.57 | 94% |
| r4_tiny_k | tiny | 164 | 594 | 0.10 | **1.00** | 0.25 | 100% |
| r4_thin_h (leaves view, returns) | thin | 118 | 3506 | 0.15 | **1.00** | 0.25 | 100% |
| r4_thin_g (touching a neighbour) | thin | 164 | 2400 | 0.10 | **1.00** | 0.25 | 100% |
| mid_faint_M1 (~3%, fringe passes over) | faint | 697 | 20091 | 0.67 | **1.00** | 1.60 | 29% |
| mid_faint_M2 | faint | 697 | 9649 | 1.00 | **1.00** | 0.25 | 95% |
| mid_faint_M5 (tiny and faint) | faint | 697 | 124 | 0.00 | **1.00** | 0.45 | 86% |
| mid_tiny_M3 | tiny | 697 | 264 | 0.00 | **1.00** | 0.79 | 70% |
| mid_tiny_M4 | tiny | 697 | 323 | 0.00 | **1.00** | 0.25 | 96% |
| s575_small_1 | tiny | 655 | 3297 | 0.12 | **1.00** | 2.47 | 31% |
| s575_small_2 | tiny | 655 | 1917 | 0.22 | **1.00** | 0.67 | 73% |
| s575_thin_3 | thin | 655 | 14091 | 1.00 | **1.00** | 0.80 | 54% |
| bot_faint_sq | faint | 532 | 14673 | 1.00 | **1.00** | 0.51 | 80% |
| bot_tiny_1 (defocused) | tiny | 532 | 393 | 0.03 | **0.99** | 0.65 | 66% |

mid_faint_M5 shows 0.997, rounded to 1.00 here. The edge error is a median over checked frames.
The overall mean is 0.53 px, with 85% of frames within 1 px.

Cases at 95% or better: classical **3 / 22**, first GPU version **11 / 20**, final GPU tracker
**22 / 22**. Classical mostly loses tiny flakes right after the first frame, or floods into the
substrate. Its "OK" outlines on faint flakes can cover 1–3 million pixels.

### Development history on real video

| Version | What changed | Effect |
|---|---|---|
| v1 | Network alone, phase-correlation motion | 11 / 20 cases at ≥ 95% (lenient) |
| v1h | Edge-scored first-frame pick; ORB motion; off-screen memory; shape, size and distance candidate choice; uncertain frames don't move the track; wafer anchor | 21 / 22 at ≥ 95% (lenient); edge error 0.67 px |
| v1l | Sub-pixel boundary refinement (report-only); fixed a half-pixel polygon convention bias | edge error 0.55 px |
| v1r | Appearance matching while the camera moves; velocity and wide-search fallbacks; duplicate-frame detection; size-consistency guard | worst case on strict check 0.55 → **0.98**; 15 → **19** cases at 100%; edge error **0.53 px** |

---

## 2. Synthetic benchmark (exact ground truth)

There are 32 clips. Physics-rendered flakes are placed on background frames from videos held out
from training. The clips are stratified by flake area (under 100, 100–500, 500–2000, over
2000 px) and by contrast (faint means under 7%). The score is mean IoU between the reported
outline and the true outline.

| Group | Clips | Classical | GPU v1 | GPU v1h | GPU final |
|---|---|---|---|---|---|
| All | 32 | 0.244 | 0.622 | 0.652 | **0.663** |
| Under 100 px | 8 | 0.003 | 0.444 | 0.402 | **0.443** |
| 100–500 px | 8 | 0.173 | 0.668 | – | – |
| 500–2000 px | 8 | 0.640 | 0.830 | – | – |
| Over 2000 px | 8 | 0.160 | 0.546 | 0.729 | – |
| Faint (under 7%) | 16 | 0.111 | 0.420 | 0.489 | – |
| Clear | 16 | 0.377 | 0.824 | – | – |
| Older synthetic clips the classical tracker was tuned on | 6 | **0.986** | 0.921 | 0.921 | – |

A dash means that version was not broken down by that group. Two caveats:
- The renderer is the same one the network trained on, which gives it a home advantage.
- The classical tracker's low score on large synthetic flakes is partly a renderer artefact.
  It tracks large real flakes fine.

## 3. The network

| | |
|---|---|
| Architecture | Prompted U-Net, 5 levels (16–256 channels), 2.07M parameters. Input: RGB crop, local contrast channels and a prompt map of where the flake is expected. Output: flake mask. |
| Training data | Only synthetic: thin-film interference colours for flakes of varied thickness, contrast drop at stamp contact, optical blur, stage motion, pasted on real background frames. |
| Training | 30k iterations, batch 16, lr 2e-3, one GPU. |
| Validation IoU | 0.795 overall; 0.570 under 100 px; 0.663 faint |
| Crops | Native resolution around the flake, at least 256 px and 3× the flake extent. Small flakes are never downscaled. |

### Tried and not adopted

| Idea | Result | Why it was dropped |
|---|---|---|
| Diffusion-based sim-to-real translation (style LoRA, then translate synthetic crops) | val 0.793 vs 0.799 for a same-length control without it | No gain. The quality filter removed 60% of the smallest flakes, where help was most needed. |
| Retrain with stamp-like augmentations (fringes, contact tint, motion and defocus blur) | own validation 0.765 vs 0.755 | Not better on real cases. The tracker changes mattered more. |
| Colour-signature veto (inside of outline must show the flake's colour change) | −0.03 synthetic IoU; lost two stamp flakes | A flake's colour legitimately changes under the stamp. The code is kept, but the veto is off. |
| Feeding the refined outline back into tracker memory | less stable tracking | The refinement is used for reporting only. |

## 4. Speed

| Tracker | Mode | Speed |
|---|---|---|
| Classical | live, 2736 px video | 28 fps |
| Classical | live, 5440 px video | 10 fps |
| Classical | end to end with video output, 2736 px | 18–19 fps |
| GPU | recorded video, 4K frames | 20–30 fps |

The requirement is at least 5 fps. The GPU tracker is not wired into live mode yet.

## 5. Limitations

- **No pixel-level ground truth on real video.** Real-video accuracy is position plus edge
  agreement, checked by eye; it is not IoU against hand labels.
- **Small test set.** 22 hand-picked cases in 5 videos, chosen to be hard.
- **Faint flake under the contact zone.** On mid_faint_M5, the outline shape wobbles for a few
  seconds while the stamp's contact zone passes over it. The position stays correct.
- **Defocused particles.** bot_tiny_1 changes shape after contact and is ambiguous.
- **Edge error on large or out-of-focus targets.** mid_faint_M1 and s575_small_1 have high edge
  error (1.6 and 2.5 px). M1 is hidden under an interference fringe for part of the clip, so
  the remembered outline is held. s575_small_1 includes the blur halo while the stamp is out
  of focus.
- **A faint flake right next to a bright one.** This is slightly worse than before, because the
  edge-based first-frame pick prefers strong edges. The same rule is what fixes large bright
  flakes, so it was kept.
