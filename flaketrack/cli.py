"""Command line: python -m flaketrack track --video IN --out OUT_DIR [...]"""

from __future__ import annotations

import argparse
import sys

from .config import load_config
from .init_mask import InitError
from .track import InitSpec, run


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="flaketrack")
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("track", help="track one flake through a video")
    t.add_argument("--video", required=True)
    t.add_argument("--out", required=True, help="output directory")
    init = t.add_mutually_exclusive_group(required=True)
    init.add_argument("--init-point", nargs=2, type=float, metavar=("X", "Y"),
                      help="click inside the flake, full-res frame-0 pixels")
    init.add_argument("--init-box", nargs=4, type=float, metavar=("X", "Y", "W", "H"),
                      help="box around the flake, full-res frame-0 pixels")
    init.add_argument("--init-mask", metavar="PATH", help="mask PNG at full resolution")
    init.add_argument("--gui", action="store_true", help="pick the flake in a window")
    t.add_argument("--config", help="YAML overriding the defaults")
    t.add_argument("--debug", action="store_true", help="extra outputs in OUT_DIR/debug/")
    t.add_argument("--max-frames", type=int)
    t.add_argument("--refiner", choices=["none", "classical"],
                   help="mask refiner (default: refine.method in the config)")

    lv = sub.add_parser("live", help="play a video or camera; click a flake to track it live")
    src = lv.add_mutually_exclusive_group(required=True)
    src.add_argument("--video")
    src.add_argument("--camera", type=int, help="OpenCV camera index (USB/UVC cameras)")
    lv.add_argument("--out", help="optional: save track.csv / masks.jsonl here")
    lv.add_argument("--config", help="YAML overriding the defaults")
    lv.add_argument("--refiner", choices=["none", "classical"])
    lv.add_argument("--start", type=float, default=0.0, help="video only: start at this time, seconds")
    lv.add_argument("--no-contact", action="store_true",
                    help="start with the stamp contact overlay hidden (toggle with c)")
    lv.add_argument("--contact-mode", choices=["stamp", "touchdown"], default="stamp",
                    help="stamp: ring-based contact front (close-up view); touchdown: brightness-based "
                         "touchdown / lift-off for the zoomed-out Stacking App view of the whole dome")
    lv.add_argument("--contact-over-flake", action="store_true",
                    help="draw the contact line across the tracked flake, not around it (toggle with o)")
    return ap


def gui_spec(video: str, out: str, cfg: dict) -> InitSpec | None:
    """Pick the flake in a window; the choice is saved to OUT_DIR/init.json."""
    from . import gui  # imported lazily: opens a display connection
    from .video_io import VideoReader

    _, frame0 = next(iter(VideoReader(video)))
    rec = gui.select(frame0, cfg, out)
    if rec is None:
        return None
    print("selection saved to", f"{out}/init.json; repeat headless with:", " ".join(rec["args"]))
    if rec["kind"] == "box":
        return InitSpec("box", box=tuple(rec["box"]))
    if rec["tolerance_auto"]:
        return InitSpec("point", point=tuple(rec["point"]))
    return InitSpec("file", path=rec["mask"])


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.command == "live":
        from .live import run_live  # lazy: opens a display connection
        summary = run_live(cfg, args.video, args.camera, args.out, args.refiner,
                           contact=not args.no_contact, start_s=args.start,
                           contact_over_flake=args.contact_over_flake,
                           contact_mode=args.contact_mode)
        print(f"live session: {summary['frames_seen']} frames, {len(summary['selections'])} selection(s)")
        return 0
    if args.gui:
        spec = gui_spec(args.video, args.out, cfg)
        if spec is None:
            print("selection cancelled", file=sys.stderr)
            return 2
    elif args.init_point:
        spec = InitSpec("point", point=tuple(args.init_point))
    elif args.init_box:
        spec = InitSpec("box", box=tuple(args.init_box))
    else:
        spec = InitSpec("file", path=args.init_mask)
    try:
        run(args.video, args.out, spec, cfg, args.debug, args.max_frames, args.refiner)
    except InitError as e:
        print(f"initialisation failed: {e}", file=sys.stderr)
        return 3
    return 0
