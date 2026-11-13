#!/usr/bin/env bash
# Queue the rest of one arm's chain behind its Stage 1: submit.sh ARM [--after-success JOB ...]
# (priority 1, 15-minute jobs; Stage-1 fits alone on the machine's queue slot, resumed across attempts).
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi; cd "$M"
ARM=$1; shift
R="bash scripts/chain_sf/run.sh"
sub() { local name=$1; shift
  mlq submit --json --name "casmi-chain-sf-$name-$ARM" --priority 1 --time-limit 15m --cwd "$M" "$@" \
    | .venv/bin/python -c 'import json,sys;print(json.load(sys.stdin)["id"])'; }
if [ "$ARM" = ctl ]; then s1=$(sub link1 --max-parallel-runs 2 "$@" -- $R link1 ctl)
else s1=$(sub stage1 --max-parallel-runs 1 --max-attempts 4 --retry-delay 30s "$@" -- $R stage1 "$ARM"); fi
post=$(sub post1 --max-parallel-runs 2 --after-success "$s1" -- $R post1 "$ARM")
fwd=$(sub fwd --max-parallel-runs 1 --after-success "$post" -- $R fwd "$ARM")
merge=$(sub merge --max-parallel-runs 2 --after-success "$fwd" -- $R merge "$ARM")
ro=$(sub readout --max-parallel-runs 1 --after-success "$merge" -- $R readout "$ARM")
s2=$(sub s2 --max-parallel-runs 2 --max-attempts 3 --retry-delay 30s --after-success "$ro" -- $R s2 "$ARM")
echo "$ARM: stage1 $s1 post1 $post fwd $fwd merge $merge readout $ro s2 $s2" | tee -a data/tmp/chain_sf_20261109/jobs.txt
