#!/bin/bash
# Local end-to-end run of the writer kernel (kaggle/writer/casmi_w1_writer.py) on staged bundles, as Kaggle runs it:
# - the datasets are mounted under input/ as Kaggle mounts them, and are read-only for the run, as /kaggle/input is;
# - a fresh tree and output, and cold compile caches (inductor's and Triton's), as a fresh Kaggle session's are;
# - the Kaggle image's packages: a venv built from kaggle/image-requirements.txt (scripts/kaggle/kaggle_env.sh), into
#   which the kernel pip-installs the assets' wheels itself, and an attached runtime dataset's torch. Serving under the project's newer torch and numpy is how
#   the S2o-nbL bundle's omni import failure (torch 2.10 has no torch.compile(recompile_limit=...)) passed locally;
# - 4 native threads per pool, under the project's CPU admission (scripts/host/cpujob).
#
# Usage: local_e2e.sh SCRATCH TEST_DIR OVERLAY_DIR [DATASET_DIR ...]
#   TEST_DIR holds test.parquet and sample_submission.csv (the competition mount); OVERLAY_DIR is the S2o/W1 overlay;
#   further datasets default to data/kaggle's assets, casmi-writer-c2-slotfill and casmi-t4-qualification.
#   Each dataset mounts under its directory's name. Env: KERNEL (default this tree's), MEM (cpujob's cap, default 14G), VENV.
set -euo pipefail
D=$(realpath -m "$1"); TEST=$(realpath "$2"); OVERLAY=$(realpath "$3"); shift 3
HERE=$(cd "$(dirname "$0")/../.." && pwd)
R=/home/marvin/Documents/repositories/casmi
K=$R/data/kaggle
DATASETS=("$OVERLAY" "${@:-}")
[ $# -gt 0 ] || DATASETS=("$OVERLAY" "$K/assets" "$K/casmi-writer-c2-slotfill" "$K/casmi-t4-qualification")
KERNEL=${KERNEL:-$HERE/kaggle/writer/casmi_w1_writer.py}
# cpujob's systemd-run --user needs the user bus, which a queued job's environment may lack.
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}
VENV=${VENV:-$R/data/kaggle_env/venv}
mkdir -p "$(dirname "$VENV")"
exec 9>"$VENV.lock"  # held for the whole run: the kernel installs the assets' wheels into the venv (kaggle_env.sh)
flock -n 9 || { echo "local_e2e: waiting for $VENV (in use by another run)" >&2; flock 9; }
PY=$("$HERE/scripts/kaggle/kaggle_env.sh" "$VENV")

rm -rf "$D/input" "$D/work" "$D/tree" "$D/inductor" "$D/triton"; mkdir -p "$D/input" "$D/work"
ln -s "$TEST" "$D/input/competition"
for ds in "${DATASETS[@]}"; do ln -s "$(realpath "$ds")" "$D/input/$(basename "$ds")"; done
# Every mount, the competition's included, is read-only for the run: a write into one fails on Kaggle, and locally
# it would corrupt the staged copy.
# The venv goes back to the bare image too: the kernel installed the assets' wheels, and an attached runtime's torch,
# into it. The next kaggle_env.sh call would sync it back anyway; whoever reads the venv before then should not see them.
restore() {
  for ds in "$TEST" "${DATASETS[@]}"; do chmod -R u+w "$(realpath "$ds")"; done
  "$HERE/scripts/kaggle/kaggle_env.sh" "$VENV" >/dev/null
}
trap restore EXIT
for ds in "$TEST" "${DATASETS[@]}"; do chmod -R a-w "$(realpath "$ds")"; done
cp "$KERNEL" "$D/kernel.py"
cd "$D"
# Admitted and capped by the project's CPU budget (scripts/host/cpujob: its own scope in agents-casmi.slice, no swap,
# nice 19, idle IO), which prints the run's peak anon memory against MEM at exit. cpujob caps the native thread pools
# at 4, as Kaggle's 4 CPUs do, but the kernel's own worker count still follows this host's affinity (8, not 4).
"$R/scripts/host/cpujob" --mem "${MEM:-14G}" --threads 4 --name kaggle-e2e -- \
  env CASMI_INPUT="$D/input" CASMI_WORK="$D/work" CASMI_TREE="$D/tree" PYTHONDONTWRITEBYTECODE=1 \
  TORCHINDUCTOR_CACHE_DIR="$D/inductor" TRITON_CACHE_DIR="$D/triton" PATH="$(dirname "$PY"):/usr/bin:/bin" \
  HOME="$HOME" "$PY" "$D/kernel.py"
