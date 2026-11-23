#!/usr/bin/env bash
# Re-pack bench's matched scopes (np113, e180-517 catalogue, np76 QTOF) into inverse2 scratch with bench's own plan,
# through s1_read.py, so each pack records its molecule batch layout: bench retires packed blocks after its reads.
# CPU only, under the host's cpujob admission.
# usage: pack_matched.sh [--runtime COMMIT] [--fixture | --intervene NAME]
#   --runtime COMMIT: collate under COMMIT's src/ (runtime.sh), into packs/<COMMIT:12>/; a source reads only packs
#     of its own layout. Default: bench's sealed runtime, into packs/.
#   --fixture: reduced native shape of the QTOF part, for a CPU read of the full path
#   --intervene NAME: np113 and e180 packed under a peak intervention of s1_read.py, into <scope>-NAME-000i
set -euo pipefail
ROOT=/home/marvin/Documents/repositories/casmi
WT=$ROOT/.worktrees/inverse2
PREP=$ROOT/data/tmp/bench_20261120/refit/whole-source-v2/inverse-prepared-selection-ema
M=$ROOT/data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse
G=$ROOT/data/tmp/np_gap_20261121
OUT=$ROOT/data/tmp/inverse2_20261121/packs
SRC=$PREP/runtime/src
if [[ ${1:-} == --runtime ]]; then
  source "$WT/scripts/inverse2/runtime.sh"
  rt=$(runtime "$2")
  SRC=$rt/src OUT=$OUT/$(basename "$rt" | cut -c1-12)
  shift 2
fi
mkdir -p "$OUT"
intervene=()
[[ ${1:-} == --intervene ]] && intervene=(--intervene "$2")
pack() {  # roster donors plan part out [extra]
  [[ -f $5/manifest.json ]] && { echo "have $5"; return; }  # a finished pack: rerunning resumes
  # Measured: parent plus 2 workers at <= 2.1 GB peak RSS each, 49-275 CPU-s per part (manifest worker_usage).
  $ROOT/scripts/host/cpujob --mem 5G --threads 3 --name inverse2-pack -- \
    env PYTHONPATH=$SRC:$ROOT/.worktrees/bench POLARS_MAX_THREADS=2 OMP_NUM_THREADS=1 \
    NUMBA_NUM_THREADS=2 NUMBA_CACHE_DIR=$ROOT/data/tmp/inverse2_20261121/compiler/numba \
    $ROOT/.venv/bin/python $WT/scripts/inverse2/s1_read.py "${intervene[@]}" pack --data $ROOT/data \
    --roster "$1" --donors "$2" --plan "$3" --part "$4" --recipe $PREP/config.json --workers 2 --out "$5" \
    --compact-cache-reads "${@:6}"
}
cd $ROOT/.worktrees/bench
if ((${#intervene[@]})); then
  pack $M/np-roster.parquet $M/np-queries.parquet $M/np/plan 0 $OUT/np-$2-0000
  for i in 0 1 2; do
    pack $M/e180-catalogue-roster.parquet $M/e180-queries.parquet $M/e180/plan $i $OUT/e180-$2-000$i
  done
  exit
fi
if [[ ${1:-} == --fixture ]]; then
  pack $G/qtof-roster.parquet $G/qtof-queries.parquet $G/qtof-plan 0 $OUT/fixture-qtof --fixture
  exit
fi
pack $G/qtof-roster.parquet $G/qtof-queries.parquet $G/qtof-plan 0 $OUT/qtof-0000
pack $M/np-roster.parquet $M/np-queries.parquet $M/np/plan 0 $OUT/np-0000
for i in 0 1 2; do
  pack $M/e180-catalogue-roster.parquet $M/e180-queries.parquet $M/e180/plan $i $OUT/e180-000$i
done
