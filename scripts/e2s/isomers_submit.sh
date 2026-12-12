#!/usr/bin/env bash
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi; cd "$M"
LIMIT=$1; shift
mkdir -p data/tmp/e2s_20261109/isomers
after=()
memory() { case $1 in
  map) echo 4G ;; keys) echo 3G ;; index) echo 7G ;; masks) echo 8G ;; stats) echo 10G ;; write) echo 12G ;;
  anchors|bench) echo 18G ;;
  *) echo "isomers_submit.sh: no measured peak for stage $1; add one to memory()" >&2; return 1 ;;
esac; }
for stage in "$@"; do memory "$stage" >/dev/null; done  # refuse before queueing any
for stage in "$@"; do
  id=$(mlq submit --json --name "casmi-e2s-isomers-$stage" --priority 1 --time-limit "$LIMIT" --cwd "$M" \
         --memory "$(memory "$stage")" --cpus 4 --vram 0 --max-attempts 3 --retry-delay 30s "${after[@]}" \
         -- bash scripts/e2s/isomers_run.sh "$stage" \
       | .venv/bin/python -c 'import json,sys;print(json.load(sys.stdin)["id"])')
  echo "$stage $id" | tee -a data/tmp/e2s_20261109/isomers/jobs.txt
  after=(--after-success "$id")
done
