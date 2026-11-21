#!/usr/bin/env bash
# Queue one recall GPU job: submit.sh NAME TIME_LIMIT -- COMMAND ...
# Priority 2, host-bound (--max-parallel-runs 2), run from this worktree's venv; output to
# data/tmp/recall_20261121/logs/NAME.log as well as mlq's capture, wall time and peak RSS in rss.jsonl
# (scripts/chain_sf/rss.py). torch.compile's worker pool is 2 processes.
set -euo pipefail
W=$(cd "$(dirname "$0")/../.." && pwd); M=/home/marvin/Documents/repositories/casmi; D=$M/data/tmp/recall_20261121
NAME=$1; LIMIT=$2; shift 2; [ "$1" = "--" ] && shift
mkdir -p "$D/logs"
U=$(id -u)
mlq submit --json --name "casmi-recall-$NAME" --priority 2 --time-limit "$LIMIT" --max-parallel-runs 2 --cwd "$W" \
  --env XDG_RUNTIME_DIR=/run/user/$U --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$U/bus -- \
  bash -c 'set -o pipefail; export TORCHINDUCTOR_COMPILE_THREADS=2; "$@" 2>&1 | tee -a "$0"' "$D/logs/$NAME.log" \
  "$W/.venv/bin/python" "$M/scripts/chain_sf/rss.py" "recall/$NAME" "$D/rss.jsonl" -- "$W/.venv/bin/python" "$@" \
  | "$W/.venv/bin/python" -c 'import json,sys;print(json.load(sys.stdin)["id"])'
