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
