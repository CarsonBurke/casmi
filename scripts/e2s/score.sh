#!/usr/bin/env bash
# Queue scoring and measuring of an E2S checkpoint on the frozen A3 rows: score.sh NAME TIME_LIMIT [mlq submit
# options ... --] [score options ...]  (runs/e2s/NAME/best.pt -> data/tmp/e2s_20261109/NAME/score).
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi; D=$M/data/tmp/e2s_20261109
NAME=$1; LIMIT=$2; shift 2
OPTS=()
if [[ " $* " == *" -- "* ]]; then
  while [ "$1" != "--" ]; do OPTS+=("$1"); shift; done
  shift
fi
"$M/scripts/e2s/submit.sh" "score-$NAME" "$LIMIT" "${OPTS[@]}" -- bash -c '
  set -euo pipefail; M=$1; out=$2; name=$3; shift 3
  "$M/.venv/bin/python" -m casmi.e2s.score --ckpt "runs/e2s/$name/best.pt" --out "$out" "$@"
  "$M/.venv/bin/python" -m casmi.e2s.measure --scores "$out/scores.parquet"' _ "$M" "$D/$NAME/score" "$NAME" "$@"
