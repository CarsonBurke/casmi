#!/usr/bin/env bash
# Queue one E2S job: submit.sh NAME TIME_LIMIT [mlq submit options ...] -- COMMAND ...
# Priority 2; the job's output goes to data/tmp/e2s_20261109/logs/NAME.log as well as mlq's own capture, with
# wall time and peak RSS in data/tmp/e2s_20261109/rss.jsonl (scripts/chain_sf/rss.py). torch.compile's worker pool
# is the job's CPU grant (`casmi.compile_cache.size_compile_pool`). The job runs in the tree this
# script is in, so a worktree's job imports its own src (the venv's path hook takes the cwd's tree, AGENTS.md "Which
# tree runs"), with the main checkout's environment and data.
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi; D=$M/data/tmp/e2s_20261109
W=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
NAME=$1; LIMIT=$2; shift 2
OPTS=()
while [ "$1" != "--" ]; do OPTS+=("$1"); shift; done
shift
case " ${OPTS[*]} " in *" --memory "*|*" --memory="*) ;;
  *) echo "submit.sh: declare --memory (the measured peak plus 25%): mlq caps and charges a job given none at its 24G default" >&2
     exit 2 ;;
esac
mkdir -p "$D/logs"
U=$(id -u)
mlq submit --json --name "casmi-e2s-$NAME" --priority 2 --time-limit "$LIMIT" --cwd "$W" \
  --env XDG_RUNTIME_DIR=/run/user/$U --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$U/bus "${OPTS[@]}" -- \
  bash -c 'set -o pipefail; "$@" 2>&1 | tee -a "$0"' "$D/logs/$NAME.log" \
  "$M/.venv/bin/python" "$M/scripts/chain_sf/rss.py" "e2s/$NAME" "$D/rss.jsonl" -- "$@" \
  | "$M/.venv/bin/python" -c 'import json,sys;print(json.load(sys.stdin)["id"])'
