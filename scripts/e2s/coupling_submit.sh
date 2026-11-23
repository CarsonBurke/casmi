#!/usr/bin/env bash
# Queue the seed-coupling measurement: coupling_submit.sh [STEP ...]   (default: quality eval temporal mined)
# Priority 1; each step runs 4 processes (--cpus 4, the host's worker limit), is resumable and is expected to
# take 3x its 1-12 min at 12 processes (attempts 15466-15496, 2026-11-10), at most about 37 min (limit 50 min, 2
# attempts); see coupling_measure.sh. Its peak: main 1.43 GiB (temporal) and 0.30 per worker as logged, so 2.6 GiB
# at 4 workers; declared 4G.
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi; cd "$M"
[ $# -gt 0 ] || set -- quality eval temporal mined
for s in "$@"; do
  mlq submit --json --name "casmi-e2s-coupling-$s" --priority 1 --time-limit 50m --cpus 4 --memory 4G --vram 0 \
    --max-attempts 2 --retry-delay 30s --cwd "$M" -- bash scripts/e2s/coupling_measure.sh "$s" \
    | .venv/bin/python -c 'import json,sys;print(sys.argv[1], json.load(sys.stdin)["id"])' "$s"
done | tee -a data/tmp/e2s_20261109/coupling/jobs.txt
