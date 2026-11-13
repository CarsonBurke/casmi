#!/usr/bin/env bash
# v13 B1-recipe generation (1024 retention) under the frozen B1 worker source. Args: QIDS_JSON OUT_DIR
set -euo pipefail
R=/home/marvin/Documents/repositories/casmi
cd $R
export PYTHONPATH=$R/data/tmp/v13/baseline_full_v1/workers/generator/src POLARS_MAX_THREADS=8
export TORCHINDUCTOR_CACHE_DIR=$R/data/tmp/v13/generation_cache_fast_v6/inductor
export TRITON_CACHE_DIR=$R/data/tmp/v13/generation_cache_fast_v6/triton
exec $R/.venv/bin/python $R/scripts/denovo_compare/v13_generate.py --qids "$1" --out "$2" ${3:+--budget-seconds $3}
