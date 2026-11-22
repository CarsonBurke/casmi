#!/usr/bin/env bash
# Run lab jobs one after another, each in its own agents.slice scope. A job is an arm to fit (5 threads, 7 GB cap) or
# `variant NAME [lab.py variant flags]` (a variant's feature prep, 12 GB cap). Jobs come from a queue file (one per
# line, re-read before every job, so it can be reordered while one runs), or from the arguments. A job starts only
# once the host can spare its cap and 6 GB besides (common.md host rules: MemoryMax <= MemAvailable - 6 GB), and
# never beside another lab job (a fit left running by a previous driver included).
#   scripts/ranker/queue.sh ARM...            # these, in order
#   scripts/ranker/queue.sh --file PATH       # pop the first line of PATH until it is empty
set -u
LOGS=/home/marvin/Documents/repositories/casmi/data/tmp/ranker_20261121/logs
mkdir -p "$LOGS"
wait_for() {  # $1: the job's cap in GB
  while systemctl --user list-units 'ranker-*' --state=active --no-legend | grep -q . ||
        [ $(( $(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo) - 6 )) -lt "$1" ]; do
    sleep 60
  done
}
run() {
  local cap=7 name=$1
  if [ "$1" = variant ]; then cap=12; name="variant-$2"; fi
  wait_for "$cap"
  if [ "$1" = variant ]; then
    systemd-run --user --scope --slice=agents.slice -p MemoryMax=${cap}G -p MemorySwapMax=0 \
      --unit="ranker-${name//:/_}-$$" nice -n 10 uv run python scripts/ranker/lab.py "$@" > "$LOGS/$name.log" 2>&1
  else
    systemd-run --user --scope --slice=agents.slice -p MemoryMax=${cap}G -p MemorySwapMax=0 \
      --unit="ranker-fit-${1//:/_}-$$" nice -n 10 uv run python scripts/ranker/lab.py fit "$1" > "$LOGS/$1.log" 2>&1
  fi
  echo "$name exit $?"
}
if [ "${1:-}" = "--file" ]; then
  while job=$(head -n1 "$2") && [ -n "$job" ]; do
    sed -i 1d "$2"
    # shellcheck disable=SC2086  # a job line is words: an arm, or `variant NAME flags...`
    run $job
  done
else
  for arm in "$@"; do run "$arm"; done
fi
