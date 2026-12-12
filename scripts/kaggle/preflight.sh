#!/bin/bash
set -uo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
R=/home/marvin/Documents/repositories/casmi
VENV=$R/data/kaggle_env/venv  # preflight.py's VENV
mkdir -p "$(dirname "$VENV")"
while true; do
  flock -n "$VENV.lock" true || { echo "preflight.sh: waiting for $VENV outside the CPU pool" >&2; flock "$VENV.lock" true; }
  "$R/scripts/host/cpujob" --mem "${MEM:-3G}" --threads 2 --minutes 5 --name kaggle-preflight -- \
    env PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR="$R/data/tmp/kaggle_preflight_numba" \
    uv run --project "$HERE" python "$HERE/scripts/kaggle/preflight.py" "$@"
  rc=$?
  [ "$rc" -eq 75 ] || exit "$rc"
done
