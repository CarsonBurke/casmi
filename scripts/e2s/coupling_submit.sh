#!/usr/bin/env bash
# Queue the seed-coupling measurement: coupling_submit.sh [STEP ...]   (default: quality eval temporal mined)
# Priority 1; each step runs 12 processes (--cpus 12), is resumable and is expected to
# take 4-8 min (limit 30 min, 2 attempts); see coupling_measure.sh.
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi; cd "$M"
[ $# -gt 0 ] || set -- quality eval temporal mined
for s in "$@"; do
  # TODO(mlq): no --memory: nothing records a step's peak; declare it from a measured run
  mlq submit --json --name "casmi-e2s-coupling-$s" --priority 1 --time-limit 30m --cpus 12 \
    --max-attempts 2 --retry-delay 30s --cwd "$M" -- bash scripts/e2s/coupling_measure.sh "$s" \
    | .venv/bin/python -c 'import json,sys;print(sys.argv[1], json.load(sys.stdin)["id"])' "$s"
done | tee -a data/tmp/e2s_20261109/coupling/jobs.txt
