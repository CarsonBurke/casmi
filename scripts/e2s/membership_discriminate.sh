#!/usr/bin/env bash
# Queue the network-free signal test of candidate-dependent membership: membership_discriminate.sh
#   candidates    data/tmp/e2s_20261109/membership/candidates/q*.parquet: the statistics of every candidate of
#                 the 2,212 truth-present queries of the frozen A3 shortlist (839k candidates, 2.0M candidate
#                 spectra), one file a query (a retry computes only the missing queries), 12 processes. Expected
#                 15 min alone on the machine (10 ms a candidate), up to 60 min at the load of 2026-11-09; about
#                 0.55 GB a process and 1.3 GB for the parent, 8 GB in all.
#   discriminate  discrimination.json: standalone same-formula RR@25 per cell; one process, about 3 min, 3 GB.
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi; cd "$M"
PY="uv run --no-sync python -m casmi.e2s.membership"
cand=$(bash scripts/e2s/submit.sh membership-candidates 2h --max-parallel-runs 2 --max-attempts 3 --retry-delay 30s -- \
  $PY candidates --workers 12)
disc=$(bash scripts/e2s/submit.sh membership-discriminate 30m --max-parallel-runs 2 --after-success "$cand" -- \
  $PY discriminate)
echo "membership: candidates $cand discriminate $disc" | tee -a data/tmp/e2s_20261109/membership/jobs.txt
