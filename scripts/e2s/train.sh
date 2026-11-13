#!/usr/bin/env bash
# Queue an E2S training session: train.sh NAME TIME_LIMIT [key=value ...]  (run directory runs/e2s/NAME; resumes
# from its last.pt). The trainer needs the GPU to itself.
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi
NAME=$1; LIMIT=$2; shift 2
"$M/scripts/e2s/submit.sh" "train-$NAME" "$LIMIT" -- "$M/.venv/bin/python" -m casmi.e2s.train --set "run_dir=runs/e2s/$NAME" "$@"
