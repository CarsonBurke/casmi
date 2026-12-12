#!/usr/bin/env bash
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
  (( cpus <= 4 )) || { echo "ranker-$name: --cpus $cpus is over the host's limit of 4 without the lead's OK"; return 1; }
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
      job "fit-$1" 5G 4 "--vram 0" "$LOGS/$1.log" fit "$1"
      echo "$name exit $? $(date +%H:%M)"
      return
    fi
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
