#!/usr/bin/env bash
# Queue the seed-coupling measurement: coupling_submit.sh [STEP ...]   (default: quality eval temporal mined)
# Priority 1; each step runs 4 processes (--cpus 4, the host's worker limit), is resumable and is expected to
# take about 12-24 min, 3x its 4-8 min at 12 processes (limit 40 min, 2 attempts); see coupling_measure.sh.
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi; cd "$M"
[ $# -gt 0 ] || set -- quality eval temporal mined
for s in "$@"; do
  # TODO(mlq): no --memory: nothing records a step's peak; declare it from a measured run
  mlq submit --json --name "casmi-e2s-coupling-$s" --priority 1 --time-limit 40m --cpus 4 \
    --max-attempts 2 --retry-delay 30s --cwd "$M" -- bash scripts/e2s/coupling_measure.sh "$s" \
    | .venv/bin/python -c 'import json,sys;print(sys.argv[1], json.load(sys.stdin)["id"])' "$s"
done | tee -a data/tmp/e2s_20261109/coupling/jobs.txt
