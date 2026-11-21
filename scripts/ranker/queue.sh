#!/usr/bin/env bash
# Fit lab arms one after another, each in its own agents.slice scope (5 threads, 7 GB cap).
set -u
LOGS=/home/marvin/Documents/repositories/casmi/data/tmp/ranker_20261121/logs
mkdir -p "$LOGS"
for arm in "$@"; do
  systemd-run --user --scope --slice=agents.slice -p MemoryMax=7G -p MemorySwapMax=0 --unit="ranker-fit-$arm-$$" \
    nice -n 10 uv run python scripts/ranker/lab.py fit "$arm" > "$LOGS/$arm.log" 2>&1
  echo "$arm exit $?"
done
