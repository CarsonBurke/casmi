#!/usr/bin/env bash
# Queue one domain-forced read of f844f216 over bench's packed parts ("own": bench's reader, each spectrum's own
# domain).
# usage: submit_domain.sh DOMAIN|own TIME_LIMIT PACK OUT [PACK OUT ...]
# CKPT=path overrides the checkpoint (default: f844f216, guarded-w1-whole-source-v2 best.pt).
set -euo pipefail
ROOT=/home/marvin/Documents/repositories/casmi
WT=$ROOT/.worktrees/inverse2
PREP=$ROOT/data/tmp/bench_20261120/refit/whole-source-v2/inverse-prepared-selection-ema
CC=$ROOT/data/tmp/inverse2_20261121/compiler
domain=$1 limit=$2; shift 2
pack=$1 out=$2; shift 2
next=()
while (($#)); do next+=(--next-part "$1" "$2"); shift 2; done
if [[ $domain == own ]]; then
  reader=($ROOT/.worktrees/bench/scripts/bench/refit_inverse_scores.py)  # by path: keeps this worktree off sys.path
else
  reader=($WT/scripts/inverse2/domain_read.py "$domain")
fi
uid=$(id -u)
mlq submit --json --name "casmi-inverse2-domain-$domain${CKPT:+-$(basename "$CKPT" .pt)}" --priority 2 --max-parallel-runs 2 --cwd "$WT" \
  --time-limit "$limit" --env XDG_RUNTIME_DIR=/run/user/$uid --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$uid/bus -- \
  systemd-run --user --scope --slice=mlq-jobs.slice --property=MemoryMax=4G --property=MemoryHigh=3276M --property=MemorySwapMax=0 \
  env PYTHONPATH=$PREP/runtime/src:$ROOT/.worktrees/bench POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  NUMBA_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=2 TORCHINDUCTOR_CACHE_DIR=$CC/inductor TRITON_CACHE_DIR=$CC/triton \
  NUMBA_CACHE_DIR=$CC/numba \
  $ROOT/.venv/bin/python "${reader[@]}" read --data $ROOT/data --pack "$pack" \
  --checkpoint "${CKPT:-$ROOT/runs/inverse/guarded-w1-whole-source-v2/best.pt}" --out "$out" --prepared-fit $PREP "${next[@]}"
