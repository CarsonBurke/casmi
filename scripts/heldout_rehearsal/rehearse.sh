#!/usr/bin/env bash
# Usage: rehearse.sh PHASE [extra args]: one `casmi.rehearsal` phase of the held-out rehearsal, executing the
# composed runtime's package (runtime.py) in its own tree, on the held-out population (build.py) with its exclusions.
set -euo pipefail
R=/home/marvin/Documents/repositories/casmi
D=$R/data/tmp/heldout_rehearsal_20261108
cd "$D/runtime"
export PYTHONPATH=$D/runtime/src POLARS_MAX_THREADS=16 TMPDIR=/var/tmp
exec "$R/.venv/bin/python" -m casmi.rehearsal "$@" --release-root "$D/runtime" --test "$D/test" \
  --sample "$D/sample_submission.csv" --exclusions "$D/exclusions.parquet" --out "$D/phases" \
  --workers 12 --max-rows 1000000 --max-pairs 2500000
