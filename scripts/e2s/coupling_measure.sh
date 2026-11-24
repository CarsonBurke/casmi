#!/usr/bin/env bash
# One step of the seed-coupling measurement (casmi.e2s.coupling): coupling_measure.sh STEP
#   quality   the solver against branch and bound and longer budgets on 1,500 eval pairs    (~7 min)
#   eval      2a: eval truths against their served shortlist's same-formula rows, ~85k pairs (~4 min)
#   temporal  2b/2c: post-2017 natural products against pre-2017 seeds, ~150k pairs;
#             one-edit anchors                                                               (~8 min)
#   mined     truth-to-rival n_diff on data/decoys/mined.parquet, ~120k pairs,
#             held-out keys left out                                                         (~5 min)
#   deep      2b again for 400 unreached targets against their 200 nearest seeds, as drawn
#             and at 5 ms a pair (the nearest seed by n_diff, not by fingerprint), ~75k pairs  (~4 min)
#   across    2b with seeds one small group away in formula (CH2, O, H2, C2H2O, hexose), unmatched
#             atoms counted: ~1,000 targets (all without a same-formula or NP seed), ~40k pairs; the
#             prep fingerprints the shifted world (a few million structures, parent ~3 GiB)     (~8 min)
# Times are for WORKERS=12 processes (now 4, about 3x longer) (the pair coupling spends its 20 ms budget on ~90 % of pairs); each
# process holds ~0.3 GiB, the temporal prep's parent ~3 GiB. Every step skips what exists (pair tables;
# coupled parts of 20,000 pairs; quality chunks of 100), so a rerun resumes. Every step prints its peak RSS.
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi; cd "$M"
W=data/tmp/e2s_20261109/coupling
PY="uv run --no-sync python"
WORKERS=${WORKERS:-4}  # the host's worker limit; more needs the lead's OK
pairs() { $PY -m casmi.e2s.coupling pairs --pairs "$W/$1.parquet" --out "$W/$1_coupled" --workers "$WORKERS"; }
case $1 in
  quality)
    $PY "$W/quality.py" "$W/dev_pairs.parquet" 1500 "$W/quality.parquet" "$WORKERS" ;;
  eval)
    [ -f "$W/eval_pairs.parquet" ] || $PY "$W/prep_eval.py" --workers "$WORKERS" --out "$W/eval_pairs.parquet"
    pairs eval_pairs ;;
  temporal)
    [ -f "$W/oneedit_pairs.parquet" ] || $PY "$W/prep_temporal.py" --workers "$WORKERS" --out "$W"
    pairs temporal_pairs; pairs oneedit_pairs ;;
  mined)
    [ -f "$W/mined_pairs.parquet" ] || $PY "$W/prep_mined.py" --out "$W/mined_pairs.parquet" \
      --exclude data/splits/queries.parquet --exclude-mols data/splits/train_excluded_mols.npy
    pairs mined_pairs ;;
  deep)
    [ -f "$W/deep_pairs.parquet" ] || $PY "$W/prep_temporal.py" --workers "$WORKERS" --out "$W" --prefix deep \
      --unreached --targets 400 --k 200
    $PY -m casmi.e2s.coupling pairs --pairs "$W/deep_pairs.parquet" --out "$W/deep_pairs_coupled" \
      --workers "$WORKERS" --budget 0.005 ;;
  across)
    [ -f "$W/across_pairs.parquet" ] || $PY "$W/prep_temporal.py" --workers "$WORKERS" --out "$W" --prefix across --across
    $PY -m casmi.e2s.coupling pairs --pairs "$W/across_pairs.parquet" --out "$W/across_pairs_coupled" \
      --workers "$WORKERS" --across ;;
  *) echo "unknown step $1" >&2; exit 2 ;;
esac
