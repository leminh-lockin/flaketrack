"""Geometry helpers for stamp tracking; no trained models or extra dependencies.

All motion coordinates are processing pixels. Refinement returns native pixels.
"""
from __future__ import annotations

import cv2
import numpy as np


def mask_iou(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def warp_mask(mask, matrix):
    h, w = mask.shape
    return cv2.warpAffine(mask.astype(np.uint8), matrix, (w, h),
                          flags=cv2.INTER_NEAREST).astype(bool)


def substrate_motion(previous, current, contact, p):
    """Robust feature motion away from the contact front, with forward/back check.

    None means unobservable, never an assertion of zero stage motion.
    Stable features may still belong to the stamp: this is a visual estimate,
    not a replacement for stage encoder measurements.
    """
    if previous is None or previous.shape != current.shape:
        return None, {"motion_status": "unavailable", "motion_inliers": 0}
    h, w = current.shape
    allowed = np.full((h, w), 255, np.uint8)
    allowed[:20] = allowed[-20:] = 0
    allowed[:, :20] = allowed[:, -20:] = 0
    if contact is not None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.motion_exclusion_px * 2 + 1,) * 2)
        m = contact.astype(np.uint8)
        band = cv2.dilate(m, k) != cv2.erode(m, k)
        allowed[band] = 0
    pts = cv2.goodFeaturesToTrack(previous, p.motion_features, 0.02, 10, mask=allowed)
    bad = {"motion_status": "unavailable", "motion_inliers": 0}
    if pts is None or len(pts) < p.motion_min_inliers:
        return None, bad
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, pts, None)
    if nxt is None:
        return None, bad
    back, bok, _ = cv2.calcOpticalFlowPyrLK(current, previous, nxt, None)
    if back is None:
        return None, bad
    good = (ok.ravel() > 0) & (bok.ravel() > 0) & (np.linalg.norm(back - pts, axis=2).ravel() < 1.0)
    a, b = pts[good, 0], nxt[good, 0]
    if len(a) < p.motion_min_inliers:
        return None, bad
    M, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                          ransacReprojThreshold=p.motion_residual_px)
    if M is None or inliers is None:
        return None, bad
    keep = inliers.ravel().astype(bool)
    spread = np.ptp(a[keep], axis=0) if keep.any() else np.zeros(2)
    scale = np.hypot(M[0, 0], M[1, 0])
    if (keep.sum() < p.motion_min_inliers or keep.mean() < 0.65
            or min(spread) < min(h, w) * 0.15 or not 0.97 < scale < 1.03):
        return None, bad
    return M, {"motion_status": "estimated", "motion_inliers": int(keep.sum()),
               "motion_affine_proc": M.tolist()}


def smooth_path(cost, penalty):
    """Minimum-cost offset sequence; penalize changes between adjacent normals."""
    n, width = cost.shape
    offsets = np.arange(width)
    transition = penalty * np.abs(offsets[:, None] - offsets[None, :])
    back = np.zeros((n, width), np.int32)
    scores = cost[0].copy()
    for i in range(1, n):
        options = scores[:, None] + transition
        back[i] = options.argmin(axis=0)
        scores = cost[i] + options.min(axis=0)
    path = np.empty(n, np.int32)
    path[-1] = scores.argmin()
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def refine_boundary(frame, coarse_mask, ring_pts, p):
    """Refine ring-facing boundary only using native-resolution normal strips.

    Field-clipped segments stay fixed. A narrow search and displacement penalty
    reduce jumps to an adjacent fringe. Weak profiles retain their coarse point.
    The flexible polygon, not a fitted ellipse, determines measured area.
    """
    ph, pw = coarse_mask.shape
    h, w = frame.shape[:2]
    axes = np.array([w / pw, h / ph], np.float32)
    contours, _ = cv2.findContours(coarse_mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=len).reshape(-1, 2).astype(np.float32)
    contour = contour[::max(1, len(contour) // p.refine_max_points)]
    tangent = np.roll(contour, -2, axis=0) - np.roll(contour, 2, axis=0)
    normals = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
    probe = np.clip(np.round(contour + 3 * normals).astype(int), 0, [pw - 1, ph - 1])
    normals[coarse_mask[probe[:, 1], probe[:, 0]]] *= -1
    # Distance to the ring-supported arc prevents field/flake edges being refined.
    ring = np.ones((ph, pw), np.uint8)
    rp = np.clip(np.round(ring_pts).astype(int), 0, [pw - 1, ph - 1])
    if len(rp):
        ring[rp[:, 1], rp[:, 0]] = 0
    distance = cv2.distanceTransform(ring, cv2.DIST_L2, 3)
    xy = contour.astype(int)
    active = distance[xy[:, 1], xy[:, 0]] <= p.refine_arc_distance_px
    points = contour * axes
    normals *= axes
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
    radius = max(2, int(round(p.refine_radius_proc * axes.max())))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    locations = points[:, None, :] + normals[:, None, :] * offsets[None, :, None]
    strip = cv2.remap(frame, locations[:, :, 0], locations[:, :, 1], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    lab = cv2.cvtColor(strip, cv2.COLOR_BGR2Lab).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (5, 1), 1.0)
    gradient = np.linalg.norm(np.gradient(lab, axis=1), axis=2)
    strength = gradient.max(axis=1)
    normalized = gradient / np.maximum(strength[:, None], 1e-6)
    cost = -normalized + p.refine_offset_penalty * np.abs(offsets)[None, :] / radius
    supported = active & (strength >= p.refine_min_gradient)
    # Pin unsupported profiles, which also anchors the seam of clipped arcs.
    cost[~supported] = 1e3
    cost[~supported, radius] = 0
    path = smooth_path(cost, p.refine_smoothness)
    displacement = offsets[path]
    poly = np.round(points + displacement[:, None] * normals).astype(np.int32)
    poly = np.clip(poly, 0, [w - 1, h - 1])
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [poly], 1)
    support = float(supported.sum() / max(1, active.sum()))
    clipped = float(np.mean(np.abs(displacement[supported]) >= radius - 1)) if supported.any() else 1.0
    return mask, poly, {"refinement_support": support, "refinement_limit_frac": clipped,
                        "refinement_median_shift_px": float(np.median(np.abs(displacement[supported])))
                        if supported.any() else None}
