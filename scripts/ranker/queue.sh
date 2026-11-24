#!/usr/bin/env bash
# Run lab jobs one after another. A job is an arm to fit, or `variant NAME [lab.py variant flags]` (a variant's
# feature prep). Every job runs under the lab's LightGBM build (lab.CUDA_WHEEL; its CPU path equals the PyPI wheel's
# bit for bit).
# - Every job is an mlq job, admitted on measured and declared memory, VRAM and CPU (controlled admission,
#   2026-11-22): no wrapper (gpuscope and cpujob step aside under it) and no --max-parallel-runs (any N caps the total
#   job count at N). --memory is the attempt's hard cap, page cache included, so about 1.3x the measured peak with
#   page cache: a variant's prep peaked at 1.3-4.6 GB anon, a CPU arm 2-3.5 GB, a GBDT fit on the GPU 1.18 GB with one
#   fold resident, the set ranker 3.53 GB. --vram: a GBDT fit holds 2-3 GiB of the card; the set ranker's is unmeasured,
#   so declared high until a run confirms it. --cpus is the job's threads (CASMI_THREADS).
# - A GPU arm (`lab.py plan` says cuda: LightGBM's CUDA learner, or the set ranker) has a --time-limit of four times
#   `lab.py plan`'s predicted wall (a hang guard), at priority 2 (lead: 3 is for jobs a decision waits on).
# - An XGBoost arm (x-*; XGBoost and CuPy are the project's `ranker` dependency group) reads no binned sets, and holds its trained rows on the card: --vram 5G, --memory 4G until a run measures it.
# - Jobs run one at a time: the driver waits for each to end. One driver at a time.
# Jobs come from a queue file (one per line, re-read before every job, so it can be reordered while one runs), or
# from the arguments.
#   scripts/ranker/queue.sh ARM...            # these, in order
#   scripts/ranker/queue.sh --file PATH       # pop the first line of PATH until it is empty
set -u
LAB=/home/marvin/Documents/repositories/casmi/data/tmp/ranker_20261121
LOGS=$LAB/logs
WHEEL=/home/marvin/Documents/repositories/casmi/data/wheels/lightgbm-4.7.0-cuda-rankw/lightgbm-4.7.0-py3-none-linux_x86_64.whl
mkdir -p "$LOGS"
lab() {  # lab.py under the lab's LightGBM build
  uv run --with "$WHEEL" python scripts/ranker/lab.py "$@"
}
job() {  # $1 name, $2 memory cap, $3 cpus, $4 extra mlq flags (a word list; CPU jobs say --vram 0, else mlq charges a 4G default), $5 log, then lab.py's arguments
  local name=$1 mem=$2 cpus=$3 extra=$4 log=$5 id; shift 5
  # the host's worker limit (scripts/host/casmi_admission.py's MAX_WORKERS; the lead's brief of 2026-11-23)
  (( cpus <= 4 )) || { echo "ranker-$name: --cpus $cpus is over the host's limit of 4 without the lead's OK"; return 1; }
  # mlq captures the attempt's output and follow prints only the outcome, so the job writes its own log.
  # shellcheck disable=SC2086  # extra is a flag list
  id=$(mlq submit --json --name "ranker-${name//:/_}" --priority 2 --memory "$mem" --cpus "$cpus" $extra \
         --cwd "$PWD" --env "CASMI_THREADS=$cpus" -- \
         bash -c 'log=$1 wheel=$2; shift 2
                  exec nice -n 19 uv run --with "$wheel" python scripts/ranker/lab.py "$@" > "$log" 2>&1' \
         _ "$log" "$WHEEL" "$@" |
       python3 -c 'import json, sys; print(json.load(sys.stdin)["id"])') || return 1
  mlq follow "$id" > /dev/null
}
run() {
  local name=$1
  if [ "$1" = variant ]; then
    name="variant-$2"
    job "$name" 6G 4 "--vram 0" "$LOGS/$name.log" "$@"
  else
    local device wall
    read -r device wall < <(lab plan "$1" 2>/dev/null | tail -n1)
    [ -n "$wall" ] || { echo "$1: lab.py plan failed (no such arm, or its variant is not prepared)"; return; }
    if [ "$device" != cuda ]; then
      # one thread per fold (lab.FOLDS): the CPU learner is bit-exact at any thread count but gains 1.6x at 8 threads
      # for 3.6x the CPU (prof/thread_parity.json), so folds run side by side on one thread each; the host's limit
      # of 4 CPUs puts the 5 fold threads on 4 (outputs unchanged, wall at most 5/4)
      job "fit-$1" 5G 4 "--vram 0" "$LOGS/$1.log" fit "$1"
      echo "$name exit $? $(date +%H:%M)"
      return
    fi
    # The CPU work goes outside the GPU lease: a LightGBM arm's binned sets are built first (the set ranker and the
    # XGBoost arms have none).
    [[ $1 == [nx]-* ]] || job "bin-$1" 5G 4 "--vram 0" "$LOGS/$1.bin.log" bin "$1" || { echo "$1: bin failed"; return; }
    local mem=3G vram=3
    [[ $1 == n-* ]] && { mem=6G; vram=8; }
    [[ $1 == x-* ]] && { mem=4G; vram=5; }
    job "fit-$1" "$mem" 2 "--vram ${vram}G --time-limit $((4 * wall))s" "$LOGS/$1.log" fit "$1"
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
