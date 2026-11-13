#!/usr/bin/env bash
# One stage of the E2S isomer store build (casmi.e2s.isomers): isomers_run.sh STAGE [ARGS...]
#   map index keys write anchors masks stats bench
# map, keys and write resume at the database row group an earlier attempt stopped in; the other stages take
# minutes and write their output whole or not at all. Wall time and peak memory of the process tree go to
# data/tmp/e2s_20261109/isomers/peakmem.jsonl (scripts/peakmem.py).
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi
S=$M/data/tmp/e2s_20261109/isomers
STAGE=$1; shift
cd "$M"
mkdir -p "$S"
exec env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python scripts/peakmem.py \
  --record "$S/peakmem.jsonl" --label "$STAGE" -- \
  uv run --no-sync python -m casmi.e2s.isomers "$STAGE" "$@"
