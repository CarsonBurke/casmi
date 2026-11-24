#!/bin/bash
# The tiered local check of a staged Kaggle bundle, cheapest first. Each tier is a gate for the next.
#   a  the bundle smoke (kaggle/bundle_smoke.py), CPU, ~30 s: 2 real test molecules through the served inverse scoring
#      (caches, collate, forward) and both stages' boosters, on the tree the kernel assembles. Staging already runs
#      it (build_assets.py --frozen-w1); this reruns it on a staged bundle.
#   b  a warm 40-molecule e2e (local_e2e.sh, WARM=1 DUMP=1) through every stage, then its stage-2 rank parity
#      against the dev path (e2e_rank_parity.py: bit-equal scores, identical ranks). GPU, 10.5 min of running (23022). The
#      molecule and compile caches carry over from the previous tier-(b) run, so cold-cache cost and cold-cache paths
#      are not tested here.
#   c  the cold 16-molecule e2e as Kaggle runs it (fresh tree, cold caches), the final confirmation before a push.
#      It runs only when the bundle differs from the last bundle (c) passed on; that is recorded in
#      $ROOT/c.passed as the hash of every dataset's casmi-release.json and the kernel.
#
# usage: tiered_check.sh TIER... -- OVERLAY [DATASET...]   (e.g. `a b c -- data/kaggle/casmi-overlay-x ...`)
#   Run it from a plain shell: local_e2e.sh queues each e2e as its own GPU job, and tier b's parity runs as a CPU job.
#   Inside an mlq job, everything runs in that job's lease instead.
#   env: ROOT (state and run dirs, default data/tmp/kaggle_tiered), MEM_B/MEM_C, VRAM (gpuscope declarations: about
#   1.25x the measured peak. c: 22989 peaked at 8.4 GiB anon, so 10G. b: 23022 peaked at 8.0 GiB, so 10G. VRAM: both
#   peaked at 12.5-12.9 GiB, uncapped, so 13).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
R=/home/marvin/Documents/repositories/casmi
ROOT=${ROOT:-$R/data/tmp/kaggle_tiered}
TIERS=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do TIERS+=("$1"); shift; done
[ "${1:-}" = -- ] && shift
[ $# -ge 1 ] || { echo "usage: tiered_check.sh TIER... -- OVERLAY [DATASET...]" >&2; exit 2; }
OVERLAY=$(realpath "$1"); shift
DATASETS=("$@")
ASSETS=$R/data/kaggle/assets  # the staged assets among the datasets, if passed
for d in "${DATASETS[@]}"; do if [ -f "$d/casmi-assets.json" ]; then ASSETS=$(realpath "$d"); break; fi; done
mkdir -p "$ROOT"
stamp() {  # the bundle's identity: every dataset's release manifest and the kernel
  for d in "$OVERLAY" "${DATASETS[@]}"; do sha256sum "$d/casmi-release.json"; done | awk '{print $1}' |
    cat - <(sha256sum "$HERE/kaggle/writer/casmi_w1_writer.py" | awk '{print $1}') | sha256sum | awk '{print $1}'
}
t0=$SECONDS
for tier in "${TIERS[@]}"; do
  start=$SECONDS
  case $tier in
    a)
      "$R/scripts/host/cpujob" --mem 3G --threads 2 --minutes 5 --name kaggle-tier-a -- \
        env PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR="$ROOT/numba" \
        uv run --project "$HERE" python "$HERE/kaggle/bundle_smoke.py" "$OVERLAY" "$ASSETS" ;;
    b)
      [ -f "$ROOT/test40/test.parquet" ] ||
        PYTHONDONTWRITEBYTECODE=1 "$R/.venv/bin/python" "$HERE/scripts/kaggle/e2e_cut.py" 40 "$ROOT/test40"
      WARM=1 DUMP=1 MEM=${MEM_B:-10G} VRAM=${VRAM:-13} \
        "$HERE/scripts/kaggle/local_e2e.sh" "$ROOT/b" "$ROOT/test40" "$OVERLAY" "${DATASETS[@]}" > "$ROOT/b.log" 2>&1 ||
        { tail -30 "$ROOT/b.log"; echo "tier b: the e2e failed ($ROOT/b.log)"; exit 1; }
      "$R/scripts/host/cpujob" --mem 4G --threads 4 --name kaggle-tier-b-parity -- env PYTHONDONTWRITEBYTECODE=1 \
        "$R/.venv/bin/python" "$HERE/scripts/kaggle/e2e_rank_parity.py" "$ROOT/b" > "$ROOT/b.parity.log" ||
        { tail -40 "$ROOT/b.parity.log"; echo "tier b: rank parity failed ($ROOT/b/rank_parity.json)"; exit 1; } ;;
    c)
      id=$(stamp)
      if [ -f "$ROOT/c.passed" ] && [ "$(cat "$ROOT/c.passed")" = "$id" ]; then
        echo "tier c: skipped, passed on this bundle already ($id)"; continue
      fi
      MEM=${MEM_C:-10G} VRAM=${VRAM:-13} \
        "$HERE/scripts/kaggle/local_e2e.sh" "$ROOT/c" "$R/data/tmp/kaggle_20261121/e2e/test" "$OVERLAY" "${DATASETS[@]}" \
        > "$ROOT/c.log" 2>&1 || { tail -30 "$ROOT/c.log"; echo "tier c: the e2e failed ($ROOT/c.log)"; exit 1; }
      echo "$id" > "$ROOT/c.passed" ;;
    *) echo "unknown tier $tier" >&2; exit 2 ;;
  esac
  echo "tier $tier: passed in $((SECONDS - start)) s"
done
echo "tiers ${TIERS[*]}: passed in $((SECONDS - t0)) s"
