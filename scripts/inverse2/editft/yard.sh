#!/usr/bin/env bash
# GPU: the yardstick on an arm's final EMA under probe seeds 0 and 1, one lease.   yard.sh ARM SCRATCH
set -euo pipefail
arm=$1; S=$2
ckpt=/home/marvin/Documents/repositories/casmi/runs/inverse/inverse2-editft-$arm/ema-final.pt
for seed in 0 1; do
  python scripts/inverse2/yardstick/yardstick.py run --ckpt "$ckpt" --out "$S/yard/$arm-s$seed" --seed "$seed"
done
