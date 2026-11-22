#!/usr/bin/env bash
# Run lab jobs one after another. A job is an arm to fit, or `variant NAME [lab.py variant flags]` (a variant's
# feature prep). Every job runs under the lab's LightGBM build (lab.CUDA_WHEEL; its CPU path equals the PyPI wheel's
# bit for bit).
# - CPU work (a variant's prep, a CPU arm) goes through the project's admission, scripts/host/cpujob (AGENTS.md):
#   declared peak and threads, capped with no swap, queued FIFO against the casmi budget. The declarations are the
#   measured anon peaks (an additive variant 1.3 GB, a full one 2.9-4.6 GB; a CPU arm 2-3.5 GB) plus
#   margin; cpujob prints the measured peak beside them.
# - A GPU arm (`lab.py plan` says cuda: LightGBM's CUDA learner, or the set ranker) is an mlq job (mlqd.service carries the kernel cap):
#   its --time-limit is four times `lab.py plan`'s predicted wall (a hang guard), at priority 2 (lead: 3 is for jobs a
#   decision waits on). gpuscope admits it by its declared host memory and VRAM against the shared budget (main
#   4274cf3c); mlq's --max-parallel-runs 8 is only the backstop while mlq runs in count mode (it starts a job only while
#   total jobs <= N, so 4 waits for the queue to drain to 3); omit it once mlq admits in controlled mode.
# - Jobs run one at a time: the driver waits for each to end. One driver at a time.
# Jobs come from a queue file (one per line, re-read before every job, so it can be reordered while one runs), or
# from the arguments.
#   scripts/ranker/queue.sh ARM...            # these, in order
#   scripts/ranker/queue.sh --file PATH       # pop the first line of PATH until it is empty
set -u
LAB=/home/marvin/Documents/repositories/casmi/data/tmp/ranker_20261121
LOGS=$LAB/logs
WHEEL=/home/marvin/Documents/repositories/casmi/data/wheels/lightgbm-4.7.0-cuda-rankw/lightgbm-4.7.0-py3-none-linux_x86_64.whl
CPUJOB=$PWD/scripts/host/cpujob
mkdir -p "$LOGS"
lab() {  # lab.py under the lab's LightGBM build
  uv run --with "$WHEEL" python scripts/ranker/lab.py "$@"
}
cpu() {  # $1 name, $2 declared peak, $3 threads, then lab.py's arguments
  local name=$1 mem=$2 threads=$3; shift 3
  "$CPUJOB" --mem "$mem" --threads "$threads" --name "ranker-${name//:/_}" -- \
    uv run --with "$WHEEL" python scripts/ranker/lab.py "$@"
}
run() {
  local name=$1
  if [ "$1" = variant ]; then
    name="variant-$2"
    cpu "$name" 6G 6 "$@" > "$LOGS/$name.log" 2>&1
  else
    local device wall job
    read -r device wall < <(lab plan "$1" 2>/dev/null | tail -n1)
    [ -n "$wall" ] || { echo "$1: lab.py plan failed (no such arm, or its variant is not prepared)"; return; }
    if [ "$device" != cuda ]; then
      cpu "fit-$1" 4G 8 fit "$1" > "$LOGS/$1.log" 2>&1
      echo "$name exit $? $(date +%H:%M)"
      return
    fi
    # The fit runs in its own capped scope in mlq-jobs.slice (scripts/host/gpuscope; a bare systemd-run scope lands in
    # agents.slice whatever its --slice), so its casmi.usage record is its alone. --mem is the scope's MemoryMax
    # (MemoryHigh 80% of it), so 1.25x the measured anon peak: a GBDT fit 1.18 GB (_g-m1-perfold, one fold resident),
    # the set ranker 3.53 GB (n-m1). --vram: a GBDT fit holds 2-3 GiB of the card; the set ranker's is unmeasured, so
    # declared high until its next fit's gpuscope report gives it.
    # The CPU work goes outside the lease: the arm's binned sets are built under cpujob first (the set ranker has none).
    [[ $1 == n-* ]] || cpu "bin-$1" 4G 4 bin "$1" > "$LOGS/$1.bin.log" 2>&1 || { echo "$1: bin failed"; return; }
    local mem=1536M vram=3 limit=$((4 * wall))s
    [[ $1 == n-* ]] && { mem=4608M; vram=8; }
    job=$(mlq submit --name "ranker-fit-$1" --priority 2 --max-parallel-runs 8 --time-limit "$limit" \
      --memory "$mem" --vram "${vram}G" -- \
      "$PWD/scripts/host/gpuscope" --mem "$mem" --vram "$vram" --time-limit "$limit" -- \
      bash -c "nice -n 19 uv run --with $WHEEL python scripts/ranker/lab.py fit $1 > $LOGS/$1.log 2>&1" |
      awk '/^submitted job/ {print $3}')
    mlq follow "$job" > /dev/null 2>&1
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
