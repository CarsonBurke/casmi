#!/usr/bin/env bash
# Queue one S1 read (s1_read.py) of a checkpoint over bench's packed parts, scored by the checkpoint's training
# source: COMMIT's src/, exported once into data/tmp/inverse2_20261121/runtime/COMMIT.
# usage: submit_s1.sh CHECKPOINT COMMIT TIME_LIMIT NAME [--intervene X] [--domain D] PACK OUT [PACK OUT ...]
set -euo pipefail
ROOT=/home/marvin/Documents/repositories/casmi
WT=$ROOT/.worktrees/inverse2
CC=$ROOT/data/tmp/inverse2_20261121/compiler
checkpoint=$1 commit=$(git -C "$ROOT" rev-parse --verify "$2^{commit}") limit=$3 name=$4; shift 4
opts=()
while [[ $1 == --* ]]; do opts+=("$1" "$2"); shift 2; done
pack=$1 out=$2; shift 2
next=()
while (($#)); do next+=(--next-part "$1" "$2"); shift 2; done
RT=$ROOT/data/tmp/inverse2_20261121/runtime/$commit
if [[ ! -f $RT/COMMIT ]]; then
  mkdir -p "$RT.tmp" && git -C "$ROOT" archive "$commit" src | tar -x -C "$RT.tmp"
  ln -s "$ROOT/data" "$RT.tmp/data"  # the package resolves data/ beside src/, as bench's sealed runtime does
  echo "$commit" > "$RT.tmp/COMMIT" && mv "$RT.tmp" "$RT"
fi
uid=$(id -u)
mlq submit --json --name "casmi-inverse2-s1-$name" --priority 2 --max-parallel-runs 2 --cwd "$WT" \
  --time-limit "$limit" --env XDG_RUNTIME_DIR=/run/user/$uid --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$uid/bus -- \
  systemd-run --user --scope --slice=agents.slice --property=MemoryMax=4G --property=MemorySwapMax=0 \
  env PYTHONPATH=$RT/src:$ROOT/.worktrees/bench POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  NUMBA_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=2 TORCHINDUCTOR_CACHE_DIR=$CC/inductor TRITON_CACHE_DIR=$CC/triton \
  NUMBA_CACHE_DIR=$CC/numba \
  $ROOT/.venv/bin/python $WT/scripts/inverse2/s1_read.py "${opts[@]}" read --data $ROOT/data --pack "$pack" \
  --checkpoint "$checkpoint" --out "$out" "${next[@]}"
