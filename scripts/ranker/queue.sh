#!/usr/bin/env bash
# Fit lab arms one after another, each in its own agents.slice scope (5 threads, 7 GB cap). Arms come from a queue
# file (one per line, re-read before every fit, so it can be reordered while a fit runs), or from the arguments.
#   scripts/ranker/queue.sh ARM...            # these, in order
#   scripts/ranker/queue.sh --file PATH       # pop the first line of PATH until it is empty
set -u
LOGS=/home/marvin/Documents/repositories/casmi/data/tmp/ranker_20261121/logs
mkdir -p "$LOGS"
fit() {
  systemd-run --user --scope --slice=agents.slice -p MemoryMax=7G -p MemorySwapMax=0 --unit="ranker-fit-${1//:/_}-$$" \
    nice -n 10 uv run python scripts/ranker/lab.py fit "$1" > "$LOGS/$1.log" 2>&1
  echo "$1 exit $?"
}
if [ "${1:-}" = "--file" ]; then
  while arm=$(head -n1 "$2") && [ -n "$arm" ]; do
    sed -i 1d "$2"
    fit "$arm"
  done
else
  for arm in "$@"; do fit "$arm"; done
fi
