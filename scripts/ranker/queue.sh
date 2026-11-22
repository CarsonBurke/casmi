#!/usr/bin/env bash
# Run lab jobs one after another. A job is an arm to fit, or `variant NAME [lab.py variant flags]` (a variant's
# feature prep, 12 GB cap). Every job runs under the lab's LightGBM build (lab.CUDA_WHEEL; its CPU path equals the
# PyPI wheel's bit for bit) in its own agents.slice scope.
# - One job at a time (lead, on a loaded host): every job waits for any other ranker unit to end (one left by a
#   previous driver included). A CPU arm (5 threads, 7 GB cap) or a variant also waits until the host can spare its
#   cap and 6 GB besides (common.md host rules: MemoryMax <= MemAvailable - 6 GB). Every job runs at nice 19.
# - A GPU arm (g-*: LightGBM's CUDA learner; n-*: the set ranker) is an mlq job: its --time-limit is four times `lab.py plan`'s predicted wall (a hang guard; the host runs 2-3x slow under load); mlq admits it to the GPU, beside up to two other jobs (--max-parallel-runs 3: a fit takes 2-3 GB of the card, and its CPU phases need not hold the GPU alone).
# Jobs come from a queue file (one per line, re-read before every job, so it can be reordered while one runs), or
# from the arguments. One driver at a time.
#   scripts/ranker/queue.sh ARM...            # these, in order
#   scripts/ranker/queue.sh --file PATH       # pop the first line of PATH until it is empty
set -u
LAB=/home/marvin/Documents/repositories/casmi/data/tmp/ranker_20261121
LOGS=$LAB/logs
WHEEL=/home/marvin/Documents/repositories/casmi/data/wheels/lightgbm-4.7.0-cuda-rankw/lightgbm-4.7.0-py3-none-linux_x86_64.whl
mkdir -p "$LOGS"
wait_for() {  # $1: the job's cap in GB; $2: the units it must not run beside
  while systemctl --user list-units "$2" --state=active --no-legend | grep -q . ||
        [ $(( $(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo) - 6 )) -lt "$1" ]; do
    sleep 60
  done
}
scope() {  # $1 unit, $2 cap GB, then the command
  local unit=$1 cap=$2; shift 2
  systemd-run --user --scope --slice=agents.slice -p MemoryMax="${cap}G" -p MemorySwapMax=0 --unit="$unit" \
    nice -n 19 uv run --with "$WHEEL" python scripts/ranker/lab.py "$@"
}
run() {
  local name=$1 unit
  if [ "$1" = variant ]; then
    name="variant-$2"
    wait_for 12 'ranker-*'
    scope "ranker-${name//:/_}-$$" 12 "$@" > "$LOGS/$name.log" 2>&1
  elif [[ $1 == g-* || $1 == n-* ]]; then
    local wall
    wall=$(uv run --with "$WHEEL" python scripts/ranker/lab.py plan "$1" 2>/dev/null | awk '$1 == "cuda" {print $2}')
    [ -n "$wall" ] || { echo "$1: not a GPU arm"; return; }
    wait_for 7 'ranker-*'
    unit="ranker-gfit-${1//:/_}-$$"
    local job
    job=$(mlq submit --name "ranker-fit-$1" --priority 3 --max-parallel-runs 3 --time-limit "$((4 * wall))s" -- \
      env XDG_RUNTIME_DIR="/run/user/$(id -u)" DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus" \
      bash -c "$(declare -f scope); WHEEL=$WHEEL; cd $PWD; scope $unit 7 fit $1 > $LOGS/$1.log 2>&1" |
      awk '/^submitted job/ {print $3}')
    mlq follow "$job" > /dev/null 2>&1
  else
    wait_for 7 'ranker-*'
    scope "ranker-fit-${1//:/_}-$$" 7 fit "$1" > "$LOGS/$1.log" 2>&1
  fi
  echo "$name exit $? $(date +%H:%M)"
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
