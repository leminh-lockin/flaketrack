#!/usr/bin/env bash
# Group-meeting live demo: track one flake on the first 150 frames of
# recording2 (5 s of video, finishes in ~10 s), then open the result.
#
#   ./presentation/demo.sh          flake preset at (1320, 720), no clicking
#   ./presentation/demo.sh --gui    click the flake yourself on frame 0
#   NO_OPEN=1 ./presentation/demo.sh   run without opening the video
#
# If anything fails: open presentation/backup_demo.mp4 (full 478-frame run).
# Interactive version (click any flake while the video plays, Esc to quit):
#   python -m flaketrack live --video data/raw/recording2.avi
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate

OUT="runs/meeting_$(date +%Y%m%d_%H%M%S)"   # new folder each time, never overwrites a run
if [ "${1:-}" = "--gui" ]; then
    INIT=(--gui)
else
    INIT=(--init-point 1320 720)
fi

python -m flaketrack track --video data/raw/recording2.avi --out "$OUT" \
    "${INIT[@]}" --max-frames 150

echo "CSV:   $OUT/track.csv"
echo "Video: $OUT/tracked.mp4"
if [ -z "${NO_OPEN:-}" ]; then
    xdg-open "$OUT/tracked.mp4" >/dev/null 2>&1 &
fi
