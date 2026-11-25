#!/usr/bin/env bash
# GPU: the yardstick on each arm's final EMA under probe seeds 0 and 1, one lease.   yard.sh SCRATCH ARM...
# The round candidates' featurisation is read from the yardstick's featcache (CASMI_CACHE_ROOT, yardstick.py's
# docstring); without it every run featurises 684k candidates on the lease's CPUs first.
set -euo pipefail
S=$1; shift
R=/home/marvin/Documents/repositories/casmi
export CASMI_CACHE_ROOT=$R/data/tmp/inverse_yardstick_20261123/cache/featcache
for arm in "$@"; do
  for seed in 0 1; do
    python scripts/inverse2/yardstick/yardstick.py run --ckpt "$R/runs/inverse/inverse2-editft-$arm/ema-final.pt" \
      --out "$S/yard/$arm-s$seed" --seed "$seed"
  done
done
