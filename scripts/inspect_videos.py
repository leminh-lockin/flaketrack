"""Inspect raw microscope clips before designing the tracker.

For every video in --src (default data/raw):
  - prints resolution, fps, frame count, duration, codec
  - <name>_sheet.png       12 evenly spaced frames with frame number and time
  - <name>_brightness.png  mean B, G, R of four 40x40 corner patches over time
                           (reveals auto-exposure / white-balance drift)
  - <name>_motion.png      global dx, dy between consecutive frames
                           (phase correlation on grey frames)
and ends with a summary table.

    python scripts/inspect_videos.py [--src data/raw] [--out runs/inspect]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg"}
SHEET_N = 12
SHEET_COLS = 4
PATCH = 40
MOTION_MAX_SIDE = 960   # phase correlation at processing scale, as the tracker will
CORNERS = ["top-left", "top-right", "bottom-left", "bottom-right"]
CHANNELS = [("B", "#1f5fbf"), ("G", "#2e8b3a"), ("R", "#c4362b")]


@dataclass
class VideoStats:
    name: str
    width: int
    height: int
    fps: float
    header_frames: int
    fourcc: str
    frames_read: int = 0
    patch_bgr: list[np.ndarray] = field(default_factory=list)   # per frame: (4 corners, 3)
    shifts: list[tuple[float, float, float]] = field(default_factory=list)  # dx, dy, response
    sheet: dict[int, np.ndarray] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.frames_read / self.fps if self.fps > 0 else float("nan")


def fourcc_str(code: float) -> str:
    c = int(code)
    s = "".join(chr((c >> 8 * i) & 0xFF) for i in range(4))
    return s if s.isprintable() and s.strip() else f"0x{c:08x}"


def patch_boxes(w: int, h: int) -> list[tuple[int, int]]:
    """Top-left corners of 40x40 patches inset from the frame corners.

    Inset by 5% so the patch is clear of edge artefacts but still sits where
    vignetting and exposure changes are strongest.
    """
    mx, my = max(int(0.05 * w), 2), max(int(0.05 * h), 2)
    return [(mx, my), (w - mx - PATCH, my), (mx, h - my - PATCH), (w - mx - PATCH, h - my - PATCH)]


def sheet_indices(n: int) -> list[int]:
    return sorted(set(np.linspace(0, max(n - 1, 0), SHEET_N).round().astype(int).tolist()))


def to_grey_small(frame: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    s = min(1.0, MOTION_MAX_SIDE / max(h, w))
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if s < 1.0:
        g = cv2.resize(g, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return g.astype(np.float32), s


def read_video(path: Path) -> VideoStats:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    st = VideoStats(
        name=path.stem,
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps=float(cap.get(cv2.CAP_PROP_FPS)),
        header_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        fourcc=fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)),
    )
    boxes = patch_boxes(st.width, st.height)
    wanted = set(sheet_indices(st.header_frames))
    prev, window = None, None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        st.patch_bgr.append(np.array([frame[y:y + PATCH, x:x + PATCH].reshape(-1, 3).mean(0)
                                      for x, y in boxes]))
        grey, s = to_grey_small(frame)
        if window is None:
            # Hanning window suppresses the wrap-around edge that otherwise
            # biases phase correlation toward zero shift.
            window = cv2.createHanningWindow(grey.shape[::-1], cv2.CV_32F)
        if prev is not None:
            # OpenCV 5 phaseCorrelate windows src2 IN PLACE when no DFT padding
            # is needed (e.g. 960x640), which would corrupt `prev` next round.
            (dx, dy), resp = cv2.phaseCorrelate(prev, grey.copy(), window)
            st.shifts.append((dx / s, dy / s, resp))
        prev = grey
        if i in wanted:
            st.sheet[i] = frame
        i += 1
    cap.release()
    st.frames_read = i

    # Header frame counts are unreliable for some containers; if it was wrong,
    # re-read once to grab correctly spaced sheet frames.
    if st.frames_read != st.header_frames:
        st.sheet = grab_frames(path, sheet_indices(st.frames_read))
    return st


def grab_frames(path: Path, indices: list[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    wanted, out, i = set(indices), {}, 0
    while len(out) < len(wanted):
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = frame
        i += 1
    cap.release()
    return out


# ---------------------------------------------------------------- outputs

def save_sheet(st: VideoStats, out: Path) -> None:
    tw = 480
    tiles = []
    for idx, frame in sorted(st.sheet.items()):
        t = cv2.resize(frame, (tw, round(frame.shape[0] * tw / frame.shape[1])), interpolation=cv2.INTER_AREA)
        label = f"#{idx}  t={idx / st.fps:.2f}s" if st.fps > 0 else f"#{idx}"
        # Solid box behind the label: readable on any background, and avoids
        # the misaligned glyphs a thick-outline/thin-fill text pair produces.
        (lw, lh), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(t, (0, 0), (lw + 12, lh + base + 10), (0, 0, 0), -1)
        cv2.putText(t, label, (6, lh + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    if not tiles:
        return
    blank = np.full_like(tiles[0], 255)
    tiles += [blank] * (-len(tiles) % SHEET_COLS)
    rows = [np.hstack(tiles[r:r + SHEET_COLS]) for r in range(0, len(tiles), SHEET_COLS)]
    cv2.imwrite(str(out), np.vstack(rows))


def time_axis(st: VideoStats, n: int, offset: int = 0) -> tuple[np.ndarray, str]:
    if st.fps > 0:
        return (np.arange(n) + offset) / st.fps, "time (s)"
    return np.arange(n) + offset, "frame"


def style(ax: plt.Axes) -> None:
    ax.grid(True, color="#e3e3e3", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9a9a9a")
    ax.tick_params(colors="#555555", labelsize=8)


def save_brightness(st: VideoStats, out: Path) -> None:
    data = np.array(st.patch_bgr)  # (frames, 4, 3)
    t, xlabel = time_axis(st, len(data))
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey=True)
    for k, ax in enumerate(axes.flat):
        for c, (name, colour) in enumerate(CHANNELS):
            ax.plot(t, data[:, k, c], color=colour, linewidth=1.4, label=name)
        style(ax)
        ax.set_title(CORNERS[k], fontsize=10, loc="left", color="#333333")
    for ax in axes[:, 0]:
        ax.set_ylabel("mean value (0-255)", fontsize=9, color="#555555")
    for ax in axes[1]:
        ax.set_xlabel(xlabel, fontsize=9, color="#555555")
    axes[0, 1].legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
    fig.suptitle(f"{st.name}: corner-patch colour over time ({PATCH}x{PATCH} px)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def save_motion(st: VideoStats, out: Path) -> None:
    if not st.shifts:
        return
    d = np.array(st.shifts)
    t, xlabel = time_axis(st, len(d), offset=1)
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw={"height_ratios": [2, 2, 1]})
    for ax, col, label in zip(axes, range(3), ["dx (px/frame)", "dy (px/frame)", "phase-corr response"]):
        ax.plot(t, d[:, col], color="#1f5fbf" if col < 2 else "#777777", linewidth=1.2)
        if col < 2:
            ax.axhline(0, color="#9a9a9a", linewidth=0.8)
        ax.set_ylabel(label, fontsize=9, color="#555555")
        style(ax)
    axes[2].set_ylim(0, 1)
    axes[2].set_xlabel(xlabel, fontsize=9, color="#555555")
    fig.suptitle(f"{st.name}: global motion between consecutive frames (full-res px)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- summary

def summary_row(st: VideoStats) -> dict[str, str]:
    data = np.array(st.patch_bgr)
    # Drift per channel = max-min of the corner-averaged mean, relative to its mean.
    avg = data.mean(1)
    drift = (avg.max(0) - avg.min(0)) / np.maximum(avg.mean(0), 1e-6) * 100
    if st.shifts:
        d = np.array(st.shifts)
        speed = np.hypot(d[:, 0], d[:, 1])
        motion = f"{speed.mean():.2f} / {speed.max():.2f}"
        resp = f"{d[:, 2].min():.2f}"
    else:
        motion, resp = "-", "-"
    frames = str(st.frames_read) if st.frames_read == st.header_frames else f"{st.frames_read} (hdr {st.header_frames})"
    return {
        "video": st.name,
        "res": f"{st.width}x{st.height}",
        "fps": f"{st.fps:.2f}",
        "frames": frames,
        "dur_s": f"{st.duration:.1f}",
        "codec": st.fourcc,
        "drift B/G/R %": "/".join(f"{x:.1f}" for x in drift),
        "|d| mean/max px": motion,
        "min resp": resp,
    }


def print_table(rows: list[dict[str, str]]) -> None:
    cols = list(rows[0])
    widths = [max(len(c), *(len(r[c]) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(r[c].ljust(w) for c, w in zip(cols, widths)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect raw microscope clips.")
    ap.add_argument("--src", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("runs/inspect"))
    args = ap.parse_args()

    videos = sorted(p for p in args.src.iterdir() if p.suffix.lower() in VIDEO_EXTS) if args.src.is_dir() else []
    if not videos:
        print(f"no videos found in {args.src}")
        return
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in videos:
        st = read_video(path)
        print(f"{path.name}: {st.width}x{st.height}, {st.fps:.3f} fps, {st.frames_read} frames "
              f"(header {st.header_frames}), {st.duration:.2f} s, codec {st.fourcc}")
        save_sheet(st, args.out / f"{st.name}_sheet.png")
        save_brightness(st, args.out / f"{st.name}_brightness.png")
        save_motion(st, args.out / f"{st.name}_motion.png")
        rows.append(summary_row(st))
    print()
    print_table(rows)
    print(f"\nplots in {args.out}/")


if __name__ == "__main__":
    main()
