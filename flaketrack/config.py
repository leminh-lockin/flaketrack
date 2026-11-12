"""Defaults for every tunable value, plus YAML override.

Every threshold lives here so that tuning is visible in one place and in
config.yaml; modules read values from the merged dict, never hard-code them.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "process": {
        "max_side": 960,            # longest side of the processing-scale frame, px
    },
    "contrast": {
        "blur_sigma": 50.0,         # Gaussian sigma of the background estimate, processing px
        "downsample": 8,            # background blur computed on a 1/N copy for speed
        "levels_per_percent": 4.0,  # contrast_u8: grey levels per 1% contrast (1.0 -> 128)
    },
    "edge": {
        "pre_blur_sigma": 1.0,      # smoothing before Sobel to suppress pixel noise
        "norm_percentile": 99.0,    # magnitude divided by this percentile, clipped to 1
    },
    "init": {
        "median_ksize": 5,          # median filter on contrast_u8 before flood fill
        "seed_patch": 5,            # seed colour = mean of an NxN patch at the click
        "tolerances": [4, 6, 9, 13, 18, 25, 35, 50],  # flood-fill tolerances tried in order
        "max_growth": 2.5,          # stop before a step that grows the area by more than this
        "max_area_frac": 0.25,      # ... or that exceeds this fraction of the frame (leak)
        "min_area_frac": 0.0003,    # growth test only once the fill is at least this big
        "grabcut_iters": 5,         # GrabCut iterations for refinement / box init
        "core_erode_frac": 0.15,    # sure-fg core = mask eroded by this x equivalent radius
        "ring_dilate_frac": 0.35,   # sure-bg beyond mask dilated by this x equivalent radius
        "min_ring_px": 3,           # lower bound on erode / dilate radius, px
        "crop_margin_px": 10,       # extra crop margin around the ring for GrabCut
        "min_grabcut_iou": 0.5,     # keep flood fill if GrabCut disagrees more than this
        "box_margin_frac": 0.3,     # from_box: crop margin around the box, fraction of size
    },
    "motion": {
        "pad_min_px": 40,           # ROI = mask bbox padded by max(this, pad_frac x flake size)
        "pad_frac": 0.75,           # flake size = longest bbox side, processing px
        "band_px": 10,              # ECC weights a band = mask dilated by this, px
        "min_roi_px": 16,           # smaller ROI -> motion unreliable; coarse pass needs 2x this
        "ecc_iters_coarse": 40,     # ECC iterations on the 2x-downscaled ROI
        "ecc_iters_fine": 40,       # ECC iterations at processing scale
        "ecc_eps": 1.0e-4,          # ECC convergence threshold on correlation increment
        "ecc_gauss": 5,             # ECC internal Gaussian blur size (odd)
        "min_corr": 0.30,           # ECC correlation below this -> phase-correlation fallback
        "phase_min_response": 0.10, # phase-correlation response below this -> unreliable
        "max_step_frac": 0.5,       # step limit = max(this x flake size, max_step_px) ...
        "max_step_px": 50,          # ... floor: real stage moves reach 44 px/frame at 960 px
        "max_rot_deg": 5.0,         # rotating more than this per frame -> unreliable
        "scene_max_side": 480,      # whole-frame (scene) motion estimated at this size, px
        "scene_min_response": 0.3,  # scene phase-correlation response below this -> not used
        "identity_tol_px": 10.0,    # flake step may differ from scene motion by this much, px
        "max_coast_frames": 5,      # without scene motion, coast on velocity this long, then stop
        "anchor_features": 300,     # SubstrateAnchor: corner features on the keyframe
        "anchor_min_inliers": 20,   # fewer RANSAC inliers -> substrate motion unknown
    },
    "refine": {
        "method": "classical",      # none | classical (CLI --refiner overrides)
        "every": 1,                 # refine every N frames; others use the prediction
        "fg_erode_px": 4,           # sure flake = prediction eroded by this, px
        "bg_dilate_px": 10,         # probable background ring out to this, px
        "crop_margin_px": 10,       # sure-background margin around the ring, px
        "grabcut_iters": 1,         # GrabCut iterations per frame
        "stretch_percentiles": [1.0, 99.0],  # contrast stretch of the crop for GrabCut
        "open_px": 1,               # morphological opening radius after GrabCut, px
    },
    "track": {
        "ok_threshold": 0.6,        # confidence >= this: accept refined mask, OK
        "lost_after": 15,           # LOST once more than this many consecutive frames are bad
        "recover_frames": 3,        # LOST -> OK after this many frames >= ok_threshold
        "area_ema": 0.1,            # reference-area update rate on accepted frames
        "w_iou": 1.0,               # confidence = product of scores ** weights:
        "w_area": 1.0,              #   IoU(predicted, refined), area vs reference,
        "w_motion": 1.0,            #   motion reliability / ECC correlation
        "prefetch_frames": 4,       # decoded frames buffered by the reader thread
        "anchor_settle_frames": 10, # reference shape = first accepted outline after this many frames
        "anchor_max_frac": 0.12,    # refined area off the selection's by more than this -> rejected
        "anchor_tol_px": 3,         # registration slack when testing a rejected fit for a hold:
        "hold_max_outside": 0.2,    # rejected fit still mostly inside the selection ...
        "hold_max_missing": 0.85,   # ... and some of the flake visible: hold the shape (LOW)
    },
    "output": {
        "video_name": "tracked.mp4",
        "csv_name": "track.csv",
        "masks_name": "masks.jsonl",
        "video_max_side": 1920,     # overlay video longest side, px; 0 = full resolution
        "transcode_h264": True,     # re-encode to H.264 yuv420p + faststart if ffmpeg exists
        "crf": 20,                  # H.264 quality (lower = better, bigger)
        "line_px_per_1000": 2.0,    # outline thickness per 1000 px of the longest side
        "polygon_decimals": 1,      # rounding of masks.jsonl coordinates
    },
}


def deep_merge(base: dict, override: dict, path: str = "") -> dict:
    """Recursively merge `override` into a copy of `base`.

    Unknown keys raise: a typo in config.yaml would otherwise be silently
    ignored and the default used.
    """
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        where = f"{path}{key}"
        if key not in out:
            raise KeyError(f"unknown config key: {where}")
        if isinstance(out[key], dict):
            if not isinstance(value, dict):
                raise TypeError(f"config key {where} must be a mapping")
            out[key] = deep_merge(out[key], value, where + ".")
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    if path is None:
        return copy.deepcopy(DEFAULTS)
    with open(path) as f:
        override = yaml.safe_load(f) or {}
    return deep_merge(DEFAULTS, override)
