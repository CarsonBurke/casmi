#!/bin/bash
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
