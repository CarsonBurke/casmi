#!/usr/bin/env bash
# CPU, after an arm trains: its final EMA from last.pt as a read checkpoint, and the yardstick's training-structure
# list (the trainer's own population) in each probe seed's run directory.
#   prepare_read.sh ARM SCRATCH
set -euo pipefail
arm=$1; S=$2
R=/home/marvin/Documents/repositories/casmi
run=$R/runs/inverse/inverse2-editft-$arm
here=$(cd "$(dirname "$0")" && pwd)
python "$here/../ema_checkpoint.py" "$run/last.pt" "$run/ema-final.pt"
for seed in 0 1; do
  python "$here/../yardstick/yardstick.py" trainset --ckpt "$run/ema-final.pt" --out "$S/yard/$arm-s$seed"
done
