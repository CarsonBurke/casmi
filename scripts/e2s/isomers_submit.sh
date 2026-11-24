#!/usr/bin/env bash
# Queue stages of the E2S isomer store build, each after the one before: isomers_submit.sh LIMIT STAGE [STAGE...]
# (priority 1, CPU only; LIMIT is the per-attempt time limit of every stage queued by this call, e.g. 2h).
# A stage killed by its limit or by the machine is retried (three attempts; see isomers_run.sh for what resumes).
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi; cd "$M"
LIMIT=$1; shift
mkdir -p data/tmp/e2s_20261109/isomers
after=()
# Each stage's cap: its peak process-tree PSS in isomers/peakmem.jsonl (the 2026-11-10 build) plus about 25%.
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
