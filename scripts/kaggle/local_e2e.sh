#!/bin/bash
# Local end-to-end run of the writer kernel (kaggle/writer/casmi_w1_writer.py) on staged bundles, as Kaggle runs it:
# - the datasets are mounted under input/ as Kaggle mounts them, and are read-only for the run, as /kaggle/input is;
# - a fresh tree and output, and cold compile caches (inductor's and Triton's), as a fresh Kaggle session's are;
# - the Kaggle image's packages: a venv built from kaggle/image-requirements.txt (scripts/kaggle/kaggle_env.sh), into
#   which the kernel pip-installs the assets' wheels itself, and an attached runtime dataset's torch. Serving under the project's newer torch and numpy is how
#   the S2o-nbL bundle's omni import failure (torch 2.10 has no torch.compile(recompile_limit=...)) passed locally;
# - 4 workers, as on Kaggle's 4 CPUs, under the GPU jobs' admission and cap (scripts/host/gpuscope).
#
# Usage: local_e2e.sh SCRATCH TEST_DIR OVERLAY_DIR [DATASET_DIR ...]
#   TEST_DIR holds test.parquet and sample_submission.csv (the competition mount); OVERLAY_DIR is the S2o/W1 overlay;
#   further datasets default to the release kernel's: data/kaggle's assets, casmi-writer-c2-slotfill-safe and casmi-torch.
#   Each dataset mounts under its directory's name. Env: KERNEL (default this tree's), MEM (gpuscope's host cap, default 14G), VRAM (GiB, default 14: under the T4's 15), VENV,
#   CPUS (the kernel's CPU set for taskset, default the last 4 this shell may use: Kaggle's 4 vCPUs),
#   DUMP (1: the stage-2 dump for e2e_rank_parity.py, installed for the run and removed after),
#   WARM (1: keep the previous run's molecule caches, tree/data/cache, and its inductor and Triton caches. The tiered
#   check's tier (b) runs warm. Kaggle's run is cold, so its timing and any cold-cache path are tier (c)'s, a cold run),
#   STRESS_SET (the stress set TEST_DIR is, for its receipt), NO_RECEIPT (1: write none). KAGGLE_IS_COMPETITION_RERUN
#   and CASMI_FAULT pass through to the kernel (stress_e2e.sh's fault runs).
set -euo pipefail
D=$(realpath -m "$1"); TEST=$(realpath "$2"); OVERLAY=$(realpath "$3"); shift 3
HERE=$(cd "$(dirname "$0")/../.." && pwd)
R=/home/marvin/Documents/repositories/casmi
K=$R/data/kaggle
DATASETS=("$OVERLAY" "${@:-}")
[ $# -gt 0 ] || DATASETS=("$OVERLAY" "$K/assets" "$K/casmi-writer-c2-slotfill-safe" "$K/casmi-torch")
KERNEL=${KERNEL:-$HERE/kaggle/writer/casmi_w1_writer.py}
# gpuscope's systemd-run --user needs the user bus, which a queued job's environment may lack.
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}
VENV=${VENV:-$R/data/kaggle_env/venv}
mkdir -p "$(dirname "$VENV")"
exec 9>"$VENV.lock"  # held for the whole run: the kernel installs the assets' wheels into the venv (kaggle_env.sh)
flock -n 9 || { echo "local_e2e: waiting for $VENV (in use by another run)" >&2; flock 9; }
PY=$("$HERE/scripts/kaggle/kaggle_env.sh" "$VENV")

# The kernel copies source out of the read-only mounts with their modes, so a previous run's tree is read-only too.
# chmod -R skips the symlinks it meets on the way, so the mounts they point into stay read-only.
for d in "$D/tree" "$D/work"; do if [ -d "$d" ]; then chmod -R u+w "$d"; fi; done
if [ "${WARM:-0}" = 1 ] && [ -d "$D/tree/data/cache" ]; then
  # Everything but the caches: the kernel copies its source trees afresh and relinks the datasets' files.
  find "$D/tree" -mindepth 1 -maxdepth 1 ! -name data -exec rm -rf {} +
  find "$D/tree/data" -mindepth 1 -maxdepth 1 ! -name cache -exec rm -rf {} +
  rm -rf "$D/input" "$D/work"
else
  rm -rf "$D/input" "$D/work" "$D/tree" "$D/inductor" "$D/triton"
fi
mkdir -p "$D/input" "$D/work"
ln -s "$TEST" "$D/input/competition"
for ds in "${DATASETS[@]}"; do ln -s "$(realpath "$ds")" "$D/input/$(basename "$ds")"; done
# Every mount, the competition's included, is read-only for the run: a write into one fails on Kaggle, and locally
# it would corrupt the staged copy.
# The venv goes back to the bare image too: the kernel installed the assets' wheels, and an attached runtime's torch
# (or the .pth that puts an unpacked runtime first on the path),
# into it. The next kaggle_env.sh call would sync it back anyway; whoever reads the venv before then should not see them.
SITE_PACKAGES=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
restore() {
  for ds in "$TEST" "${DATASETS[@]}"; do chmod -R u+w "$(realpath "$ds")"; done
  rm -f "$SITE_PACKAGES/casmi_e2e_dump.py" "$SITE_PACKAGES/zz_casmi_e2e_dump.pth" "$SITE_PACKAGES/casmi-runtime.pth"
  "$HERE/scripts/kaggle/kaggle_env.sh" "$VENV" >/dev/null
}
trap restore EXIT
# DUMP=1: the stage-2 dump (e2e_dump/casmi_e2e_dump.py) for this run only, which e2e_rank_parity.py rescores.
rm -rf "$D/stage2"
if [ "${DUMP:-0}" = 1 ]; then
  cp "$HERE/scripts/kaggle/e2e_dump/casmi_e2e_dump.py" "$SITE_PACKAGES/"
  echo "import casmi_e2e_dump" > "$SITE_PACKAGES/zz_casmi_e2e_dump.pth"
fi
for ds in "$TEST" "${DATASETS[@]}"; do chmod -R a-w "$(realpath "$ds")"; done
cp "$KERNEL" "$D/kernel.py"
cd "$D"
# A GPU job's host memory belongs to mlq-jobs.slice: scripts/host/gpuscope admits the run against the GPU jobs' host
# and VRAM budgets and caps it (MemoryMax=MEM, MemoryHigh 80% of it, no swap); scripts/chain_sf/rss.py prints its peak
# anon and VRAM against those declarations at exit, and appends them to $D/rss.jsonl.
# Workers as on Kaggle's 4 CPUs (CASMI_WORKERS; the kernel otherwise takes min(affinity, 8)), and the kernel pinned to
# 4 CPUs as Kaggle's are: every pool that sizes itself from the affinity (polars, BLAS, the featurisers' threads) then
# sees 4, as there. Unpinned, the 16-molecule e2e ran 8.6 cores' worth of threads and outgrew a 12 GiB cap (22943).
CPUS=${CPUS:-$("$R/.venv/bin/python" -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[-4:])))')}
"$R/.venv/bin/python" "$R/scripts/chain_sf/rss.py" kaggle-e2e "$D/rss.jsonl" -- "$R/scripts/host/gpuscope" --mem "${MEM:-14G}" --vram "${VRAM:-14}" -- \
  taskset -c "$CPUS" env CASMI_INPUT="$D/input" CASMI_WORK="$D/work" CASMI_TREE="$D/tree" CASMI_WORKERS=4 PYTHONDONTWRITEBYTECODE=1 \
  TORCHINDUCTOR_CACHE_DIR="$D/inductor" TRITON_CACHE_DIR="$D/triton" PATH="$(dirname "$PY"):/usr/bin:/bin" \
  HOME="$HOME" "$PY" "$D/kernel.py"
# The kernel exited 0: record that this exact bundle passed (`bundle_receipt.py`), which `push_arm.sh` requires;
# a stress set's pass as its stress receipt (STRESS_SET). NO_RECEIPT=1: none (stress_e2e.sh's fault runs, whose
# marker dataset is no bundle's).
[ "${NO_RECEIPT:-0}" = 1 ] || "$R/.venv/bin/python" "$HERE/scripts/kaggle/bundle_receipt.py" write "$D"
