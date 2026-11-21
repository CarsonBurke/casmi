#!/usr/bin/env bash
# Re-pack bench's matched scopes (np113, e180-517 catalogue, np76 QTOF) into inverse2 scratch with bench's own plan
# and sealed runtime: bench retires packed blocks after its reads. CPU only, idle weight.
# usage: pack_matched.sh [--fixture]   (fixture: reduced native shape of the QTOF part, for a CPU read of the full path)
set -euo pipefail
ROOT=/home/marvin/Documents/repositories/casmi
PREP=$ROOT/data/tmp/bench_20261120/refit/whole-source-v2/inverse-prepared-selection-ema
M=$ROOT/data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse
G=$ROOT/data/tmp/np_gap_20261121
OUT=$ROOT/data/tmp/inverse2_20261121/packs
mkdir -p $OUT
pack() {  # roster donors plan part out [extra]
  systemd-run --user --scope --slice=agents.slice -q -p CPUWeight=idle -p MemoryMax=4G -p MemorySwapMax=0 \
    nice -n 10 env PYTHONPATH=$PREP/runtime/src:$ROOT/.worktrees/bench POLARS_MAX_THREADS=2 OMP_NUM_THREADS=1 \
    NUMBA_NUM_THREADS=2 NUMBA_CACHE_DIR=$ROOT/data/tmp/inverse2_20261121/compiler/numba \
    $ROOT/.venv/bin/python -m scripts.bench.refit_inverse_scores pack --data $ROOT/data --roster "$1" --donors "$2" \
    --plan "$3" --part "$4" --recipe $PREP/config.json --workers 2 --out "$5" --compact-cache-reads "${@:6}"
}
cd $ROOT/.worktrees/bench
if [[ ${1:-} == --fixture ]]; then
  pack $G/qtof-roster.parquet $G/qtof-queries.parquet $G/qtof-plan 0 $OUT/fixture-qtof --fixture
  exit
fi
pack $G/qtof-roster.parquet $G/qtof-queries.parquet $G/qtof-plan 0 $OUT/qtof-0000
pack $M/np-roster.parquet $M/np-queries.parquet $M/np/plan 0 $OUT/np-0000
for i in 0 1 2; do
  pack $M/e180-catalogue-roster.parquet $M/e180-queries.parquet $M/e180/plan $i $OUT/e180-000$i
done
