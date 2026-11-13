#!/usr/bin/env bash
# Queue the corpus membership store and its coverage report: membership_build.sh [build options ...]
#   build     data/e2s/membership/corpus: 274k structures, 2.18M spectra in 536 chunks of 512 molecules, each
#             written once (a retry computes only the missing chunks), 12 processes. Measured 15 min alone on the
#             machine and up to 45 min at the load of 2026-11-09 when a structure cost 10 ms with its canonical
#             tautomer, no longer computed (structures are read as drawn); 0.3 ms a spectrum; about 0.55 GB a
#             process, 8 GB in all.
#   coverage  data/tmp/e2s_20261109/membership/coverage.json: one pass over the store, 12 threads, about 2 min;
#             the store (8 GB) and the peak intensities (1 GB) are memory-mapped.
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi; cd "$M"
PY="uv run --no-sync python -m casmi.e2s.membership"
build=$(bash scripts/e2s/submit.sh membership-build 90m --max-parallel-runs 2 --max-attempts 3 --retry-delay 30s -- \
  $PY build --workers 12 "$@")
coverage=$(bash scripts/e2s/submit.sh membership-coverage 20m --max-parallel-runs 2 --after-success "$build" -- \
  $PY coverage --threads 12)
echo "membership: build $build coverage $coverage" | tee -a data/tmp/e2s_20261109/membership/jobs.txt
