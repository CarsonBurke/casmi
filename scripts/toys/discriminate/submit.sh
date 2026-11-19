#!/usr/bin/env bash
# Queue one T-B job: submit.sh NAME TIME_LIMIT [mlq submit options ...] -- COMMAND ...
# Runs under systemd-run --user --scope (casmi.usage.Scope needs it); log in data/tmp/toys_20261119/discriminate/logs.
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi; D=$M/data/tmp/toys_20261119/discriminate
W=$M/.worktrees/toy-discriminate
NAME=$1; LIMIT=$2; shift 2
OPTS=()
while [ "$1" != "--" ]; do OPTS+=("$1"); shift; done
shift
mkdir -p "$D/logs"
U=$(id -u)
mlq submit --json --name "casmi-toyB-$NAME" --priority 2 --time-limit "$LIMIT" --cwd "$W" \
  --env XDG_RUNTIME_DIR=/run/user/$U --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$U/bus \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False --env TORCHINDUCTOR_COMPILE_THREADS=2 "${OPTS[@]}" -- \
  bash -c 'set -o pipefail; "$@" 2>&1 | tee -a "$0"' "$D/logs/$NAME.log" \
  systemd-run --user --scope --quiet -p MemoryMax=${MEMMAX:-16G} -p MemorySwapMax=0 "$M/.venv/bin/python" "$@" \
  | "$M/.venv/bin/python" -c 'import json,sys;print(json.load(sys.stdin)["id"])'
