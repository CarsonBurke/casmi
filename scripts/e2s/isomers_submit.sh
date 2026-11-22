#!/usr/bin/env bash
# Queue stages of the E2S isomer store build, each after the one before: isomers_submit.sh LIMIT STAGE [STAGE...]
# (priority 1, CPU only; LIMIT is the per-attempt time limit of every stage queued by this call, e.g. 2h).
# A stage killed by its limit or by the machine is retried (three attempts; see isomers_run.sh for what resumes).
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi; cd "$M"
LIMIT=$1; shift
mkdir -p data/tmp/e2s_20261109/isomers
after=()
for stage in "$@"; do
  # TODO(mlq): no --memory/--cpus: nothing records a stage's peak or width; declare them from a measured run
  id=$(mlq submit --json --name "casmi-e2s-isomers-$stage" --priority 1 --time-limit "$LIMIT" --cwd "$M" \
         --vram 0 --max-attempts 3 --retry-delay 30s "${after[@]}" \
         -- bash scripts/e2s/isomers_run.sh "$stage" \
       | .venv/bin/python -c 'import json,sys;print(json.load(sys.stdin)["id"])')
  echo "$stage $id" | tee -a data/tmp/e2s_20261109/isomers/jobs.txt
  after=(--after-success "$id")
done
