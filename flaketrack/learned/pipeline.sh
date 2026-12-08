#!/usr/bin/env bash
# Remaining GPU experiment, end to end. Each stage drops runs/pipeline/<stage>.done;
# rerunning skips finished stages, so killing this and starting it again is safe.
#   bash flaketrack/learned/pipeline.sh >> runs/pipeline.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=runs/pipeline; mkdir -p "$D"
stage() { local name=$1; shift
  if [ -f "$D/$name.done" ]; then echo "== skip $name"; return; fi
  echo "== start $name $(date +%T)"; "$@"; touch "$D/$name.done"; echo "== done $name $(date +%T)"; }

# 1. finish v1 (already running separately? wait for it instead of starting a second copy)
while pgrep -f "learned.train --out runs/learned/v1" > /dev/null; do sleep 30; done
stage v1 bash -c "[ -f runs/learned/v1/train_summary.json ] || $PY -m flaketrack.learned.train --out runs/learned/v1 --iters 30000 --resume --workers 9"
stage bench_v1 $PY -m flaketrack.learned.bench run --tracker learned --ckpt runs/learned/v1/best.pt --tag learned_v1
stage realcmp_v1 $PY -m flaketrack.learned.realcmp --ckpt runs/learned/v1/best.pt --out runs/realcmp/v1
# 2. diffusion: style LoRA, then translate labelled synthetic crops (filtered)
stage lora $PY -m flaketrack.learned.diffusion lora --out data/models/lora_micro
stage translate $PY -m flaketrack.learned.diffusion translate --lora data/models/lora_micro --out data/translated --n 4800 --seed 1
# 3. fine-tune from v1 with translated crops, and a control with the same extra steps but no diffusion
stage v2 $PY -m flaketrack.learned.train --out runs/learned/v2_diff --init runs/learned/v1/best.pt \
    --iters 10000 --lr 5e-4 --extra data/translated --p-extra 0.5 --workers 9 --resume
stage v2c $PY -m flaketrack.learned.train --out runs/learned/v2_ctrl --init runs/learned/v1/best.pt \
    --iters 10000 --lr 5e-4 --workers 9 --resume
stage bench_v2 $PY -m flaketrack.learned.bench run --tracker learned --ckpt runs/learned/v2_diff/best.pt --tag learned_v2_diff
stage bench_v2c $PY -m flaketrack.learned.bench run --tracker learned --ckpt runs/learned/v2_ctrl/best.pt --tag learned_v2_ctrl
stage realcmp_v2 $PY -m flaketrack.learned.realcmp --ckpt runs/learned/v2_diff/best.pt --out runs/realcmp/v2_diff
stage report $PY -m flaketrack.learned.bench report
echo "== ALL DONE $(date +%T)"
