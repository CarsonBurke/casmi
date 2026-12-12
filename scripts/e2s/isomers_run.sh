#!/usr/bin/env bash
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi
S=$M/data/tmp/e2s_20261109/isomers
STAGE=$1; shift
cd "$M"
mkdir -p "$S"
exec env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python scripts/peakmem.py \
  --record "$S/peakmem.jsonl" --label "$STAGE" -- \
  uv run --no-sync python -m casmi.e2s.isomers "$STAGE" "$@"
