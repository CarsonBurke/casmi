#!/bin/bash
# The hidden-data stress suite of a staged Kaggle bundle: local_e2e.sh on each stress set (scripts/kaggle/stress_sets.py,
# pinned in bundle_receipt.py's STRESS), each pass recorded as a stress receipt that push_arm.sh's check requires.
# A stress run is a commit run, so a stage that falls back fails it (casmi_w1_writer.py). Each run's peak host memory
# and VRAM against the T4 host (29 GiB, 15 GiB) are in SCRATCH/<set>/rss.jsonl.
#
# Then FAULTS: the fallback chain itself, on the 16-molecule e2e cut as a scoring rerun (KAGGLE_IS_COMPETITION_RERUN),
# with each stage made to raise or be killed (CASMI_FAULT), and the marker on: every run must exit 0, answer every
# row, and drop the first raising stage's share (MARK); a raising stage other than the writer leaves the writer
# answering from the earlier level's ranking. These runs write no receipt (FAULT_RECEIPT=0).
#
# usage: stress_e2e.sh SCRATCH SETS -- OVERLAY [DATASET ...]
#   SETS: comma-separated stress sets and faults, e.g. `ood,big` or `fault:stage2,fault:kill-writer`.
#   fault:c3 requires an exact same-run pure +2q fallback instead of marking a share of its answers.
#   Run from a plain shell: local_e2e.sh queues each run as its own GPU job (inside an mlq job, every run is in that
#   job's lease instead). env: MEM (default 29G, the T4 host's),
#   VRAM (default 14).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
R=/home/marvin/Documents/repositories/casmi
STRESS=$R/data/tmp/kaggle_stress
D=$(realpath -m "$1"); IFS=, read -r -a SETS <<< "$2"; shift 2
[ "${1:-}" = -- ] && shift
[ $# -ge 1 ] || { echo "usage: stress_e2e.sh SCRATCH SETS -- OVERLAY [DATASET ...]" >&2; exit 2; }
mkdir -p "$D"
for set in "${SETS[@]}"; do
  start=$SECONDS
  case $set in
    fault:*)
      fault=${set#fault:}
      MARKER=$D/marker/casmi-fallback-marker
      mkdir -p "$MARKER"
      echo '{"marker": true}' > "$MARKER/casmi-fallback-marker.json"
      # One scratch for every fault, warm after the first: these runs check the fallbacks, not cold paths.
      CASMI_FAULT=$fault KAGGLE_IS_COMPETITION_RERUN=Batch NO_RECEIPT=1 WARM=1 MEM=${MEM:-29G} VRAM=${VRAM:-14} \
        "$HERE/scripts/kaggle/local_e2e.sh" "$D/faults" "$R/data/tmp/kaggle_20261121/e2e/test" "$@" "$MARKER" \
        > "$D/$set.log" 2>&1 || { tail -30 "$D/$set.log"; echo "stress $set: the run failed ($D/$set.log)"; exit 1; }
      if [ "$fault" = c3 ]; then
        FROZEN_SRC=$D/faults/tree/src
        "$HERE/scripts/host/cpujob" --mem 2G --threads 2 --name kaggle-e2e-c3-fallback-parity -- \
          env CASMI_SRC="$FROZEN_SRC" PYTHONPATH="$FROZEN_SRC" PYTHONDONTWRITEBYTECODE=1 \
          CASMI_CACHE_ROOT="$D/faults/tree/data/cache" \
          "$R/.venv/bin/python" "$HERE/scripts/kaggle/c3_fallback_parity.py" "$D/faults" "$D/fault-c3.json" \
          >> "$D/$set.log" 2>&1 ||
          { tail -30 "$D/$set.log"; echo "stress $set: pure +2q fallback differs"; exit 1; }
      else
        grep -q "submission written: .*\"marked\"" "$D/$set.log" ||
          { grep "submission written" "$D/$set.log"; echo "stress $set: no mark in the submission"; exit 1; }
      fi
      # A guided or stage-2 raise is caught inside w1 and the writer still answers from the last ranking.
      # A stage-1 raise ends w1, and the kernel answers from the prior's checkpoint with no writer pass;
      # the writer on a prior-level ranking (prior mode) is tests/kaggle/test_kaggle_writer.py's.
      case $fault in guided|stage2)
        grep "submission written" "$D/$set.log" | grep -q '"writer"' &&
          { grep "submission written" "$D/$set.log"; echo "stress $set: the writer fell back too"; exit 1; }
        grep -q "^writer stage: {" "$D/$set.log" || { echo "stress $set: no writer stage report"; exit 1; } ;;
      esac ;;
    *)
      [ -f "$STRESS/$set/test.parquet" ] || { echo "no stress set $set under $STRESS (stress_sets.py)" >&2; exit 2; }
      STRESS_SET=$set MEM=${MEM:-29G} VRAM=${VRAM:-14} \
        "$HERE/scripts/kaggle/local_e2e.sh" "$D/$set" "$STRESS/$set" "$@" > "$D/$set.log" 2>&1 ||
        { tail -30 "$D/$set.log"; echo "stress $set: the e2e failed ($D/$set.log)"; exit 1; } ;;
  esac
  run=$D/$set; [ "${set#fault:}" = "$set" ] || run=$D/faults
  echo "stress $set: passed in $((SECONDS - start)) s; $(tail -1 "$run/rss.jsonl" 2>/dev/null | cut -c1-400)"
done
