#!/usr/bin/env bash
# The invfast merge's GPU parity job (scripts/inverse_architecture/step_losses.py): the first 50 steps of S1-A under
# 6fdc0779 twice, then under this tree, then the comparison. Run from a snapshot of this tree (snap_submit), after
# `step_losses.py reference-tree` made the reference worktree:
#   parity_job.sh OUT [CONFIG]
set -euo pipefail
out=${1:?usage: parity_job.sh OUT [CONFIG]}
repo=$(cd "$(dirname "$0")/../.." && pwd)
root=$(dirname "$(readlink -f "$repo/data")")  # the main checkout, whose data every worktree and snapshot links
ref=${REFERENCE_TREE:-$root/.worktrees/invfast-parity-6fdc0779}
config=${2:-$repo/data/tmp/invfast/s1-a/config.json}
python=${PYTHON:-/home/marvin/Documents/repositories/casmi/.venv/bin/python}
script=$repo/scripts/inverse_architecture/step_losses.py
mkdir -p "$out"
test -f "$ref/src/casmi/inverse/train.py" || { echo "no reference tree at $ref" >&2; exit 2; }
# PYTHONPATH names the tree each run imports (it wins over the venv's path hook).
PYTHONPATH=$ref/src "$python" "$script" record --config "$config" --out "$out/ref.json"
PYTHONPATH=$ref/src "$python" "$script" record --config "$config" --out "$out/ref2.json"
PYTHONPATH=$repo/src "$python" "$script" record --config "$config" --out "$out/merged.json"
"$python" "$script" compare "$out/ref.json" "$out/merged.json" --repeat "$out/ref2.json"
