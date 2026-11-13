#!/usr/bin/env bash
# Usage: run.sh SCRIPT.py [args]: runs a serving-parity script with the A3 overlay tree on PYTHONPATH.
# Use W1TREE=1 to put the frozen W1 tree (data/tmp/fcp_transfer_v3/w1_source/src) on PYTHONPATH instead.
set -euo pipefail
R=/home/marvin/Documents/repositories/casmi
O=$R/data/tmp/serving_parity_20261109
if [ "${W1TREE:-0}" = 1 ]; then export PYTHONPATH=$R/data/tmp/fcp_transfer_v3/w1_source/src; else export PYTHONPATH=$O/tree/src; fi
export POLARS_MAX_THREADS=${POLARS_MAX_THREADS:-12} OMP_NUM_THREADS=${OMP_NUM_THREADS:-12} TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1
cd "$R"
exec "$R/.venv/bin/python" "$@"
