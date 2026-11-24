#!/bin/bash
# Local end-to-end run of the writer kernel (kaggle/writer/casmi_w1_writer.py) on staged bundles, as Kaggle runs it:
# - the datasets are mounted under input/ as Kaggle mounts them, and are read-only for the run, as /kaggle/input is;
# - a fresh tree and output, and cold compile caches (inductor's and Triton's), as a fresh Kaggle session's are;
# - the Kaggle image's packages: a venv built from kaggle/image-requirements.txt (scripts/kaggle/kaggle_env.sh), into
#   which the kernel pip-installs the assets' wheels itself, and an attached runtime dataset's torch. Serving under the project's newer torch and numpy is how
#   the S2o-nbL bundle's omni import failure (torch 2.10 has no torch.compile(recompile_limit=...)) passed locally;
# - 4 workers, as on Kaggle's 4 CPUs, under the GPU jobs' admission and cap (scripts/host/gpuscope).
# The kernel runs whole, in one process under one GPU lease, so its wall time is a Kaggle run's. The receipt and the
# parity gate (PARITY=1) run after the lease. Run this from a plain shell: it queues the GPU job itself (cpujob --vram)
# and follows it. Inside an mlq job (MLQ_JOB_ID), everything runs in that job's lease.
# E2E_SPLIT=1 runs the kernel's setup (the bundles localized, the wheels and the runtime installed, the compile caches
# restored: 16 s of 24311's 437 s, 64 s of 24439's) first as a CPU job, and only its stages under the lease
# (scripts/kaggle/e2e_phase.py). The setup's state and the kernel's clock carry over, so the outputs are a single
# run's (bcx-base: bit-equal ranks) and so are the stamps. The wall time is not, once the GPU job queues: 24439 waited
# 2.5 h, and the setup's page cache may have gone cold (Kaggle's never is). That is why the split is opt-in.
#
# Usage: local_e2e.sh SCRATCH TEST_DIR OVERLAY_DIR [DATASET_DIR ...]
#   TEST_DIR holds test.parquet and sample_submission.csv (the competition mount); OVERLAY_DIR is the S2o/W1 overlay;
#   further datasets default to the release kernel's: data/kaggle's assets, casmi-writer-c2-slotfill-safe and casmi-torch.
#   Each dataset mounts under its directory's name. Env: KERNEL (default this tree's), MEM (gpuscope's host cap, default 14G), VRAM (GiB, default 14: under the T4's 15),
#   VENV (default SCRATCH/venv, under SCRATCH unless run inside an mlq job), E2E_SPLIT (1: the setup before the lease),
#   CPUS (the kernel's CPU set, taskset's syntax, default the last 4 its job may use: Kaggle's 4 vCPUs),
#   DUMP (1: the stage-2 dump for e2e_rank_parity.py, installed for the run and removed after),
#   WARM (1: keep the previous run's molecule caches, tree/data/cache, and its inductor and Triton caches. The tiered
#   check's tier (b) runs warm. Kaggle's run is cold, so its timing and any cold-cache path are tier (c)'s, a cold run),
#   SETUP_MEM (the setup job's host cap, default MEM's: its anon is under 0.5 GiB, but its 9 GB of copies and unpacking
#   write through page cache, which a smaller cap throttles), TIME_LIMIT (the GPU job's mlq limit, e.g. 30m),
#   PARITY (1, with DUMP=1: e2e_rank_parity.py after the run, as a CPU job; PARITY_MEM its cap, default 4G),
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
[ "${PARITY:-0}" = 0 ] || [ "${DUMP:-0}" = 1 ] ||
  { echo "local_e2e: PARITY=1 rescores the stage-2 dump DUMP=1 makes; set both" >&2; exit 2; }
# gpuscope's systemd-run --user needs the user bus, which a queued job's environment may lack.
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}
SPLIT=${E2E_SPLIT:-0}
# The venv's lock is held for the whole run: the kernel installs the assets' wheels into the venv (kaggle_env.sh), and
# they must stay until it ends. Run from a plain shell, the run takes it before its GPU job queues and keeps it through
# the wait. On a shared venv, an e2e queued as a GPU job that then waits on the lock holding its lease could keep this
# run's GPU job out, and neither would move. So outside an mlq job the venv is the scratch's own: only runs on this
# scratch share it, and those clobber each other's tree anyway. Its build links uv's cache (2 s, no disk of its own,
# 2026-11-23), and a later run on the scratch reuses it.
VENV=$(realpath -m "${VENV:-$D/venv}")
if [ -z "${MLQ_JOB_ID:-}" ]; then
  case $VENV in "$D"/*) ;; *) echo "local_e2e: run from a shell, an e2e holds its venv across its GPU job's queue wait, so VENV must be under $D" >&2; exit 2 ;; esac
fi
mkdir -p "$(dirname "$VENV")"
exec 9>"$VENV.lock"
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
# The GPU job's host memory belongs to mlq-jobs.slice: scripts/host/gpuscope checks the run against its declarations
# (MemoryMax=MEM, no swap); scripts/chain_sf/rss.py prints its peak anon, VRAM and SM busy share against those
# declarations at exit, and appends them to $D/rss.jsonl. Both cover the lease: under E2E_SPLIT=1 the stages alone, and
# the setup's peaks are its cpujob's exit line.
# Workers as on Kaggle's 4 CPUs (CASMI_WORKERS; the kernel otherwise takes min(affinity, 8)), and the kernel pinned to
# 4 CPUs as Kaggle's are (e2e_phase.py: CPUS, else the last 4 the job may use): every pool that sizes itself from the
# affinity (polars, BLAS, the featurisers' threads) then sees 4, as there. Unpinned, the 16-molecule e2e ran 8.6 cores'
# worth of threads and outgrew a 12 GiB cap (22943). CASMI_THREADS is cpujob's, which Kaggle does not set.
CPUJOB=$HERE/scripts/host/cpujob  # this tree's: its --vram
KENV=(env -u CASMI_THREADS CASMI_INPUT="$D/input" CASMI_WORK="$D/work" CASMI_TREE="$D/tree" CASMI_WORKERS=4
      PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_CACHE_DIR="$D/inductor" TRITON_CACHE_DIR="$D/triton"
      PATH="$(dirname "$PY"):/usr/bin:/bin" HOME="$HOME" ${CPUS:+CPUS="$CPUS"})
# One stream, as a direct run's 2>&1 has it: cpujob relays a job's stdout and stderr as two, unordered between them.
MERGED=(bash -c 'exec "$@" 2>&1' merged)
PHASE=("$PY" "$HERE/scripts/kaggle/e2e_phase.py")
NAME=kaggle-e2e-$(basename "$D")
GPU=("$CPUJOB" --mem "${MEM:-14G}" --vram "${VRAM:-14}" --threads 4 --name "$NAME" ${TIME_LIMIT:+--time-limit "$TIME_LIMIT"} --
     "$R/.venv/bin/python" "$R/scripts/chain_sf/rss.py" kaggle-e2e "$D/rss.jsonl" --
     "$R/scripts/host/gpuscope" --mem "${MEM:-14G}" --vram "${VRAM:-14}" -- "${MERGED[@]}" "${KENV[@]}" "${PHASE[@]}")
STATE=$D/e2e-setup.pkl
rm -f "$STATE"
if [ "$SPLIT" = 1 ]; then
  SPLIT=$("${KENV[@]}" "${PHASE[@]}" check "$D/kernel.py")  # a kernel that does not import fails here, before any job
  [ "$SPLIT" = phased ] || echo "local_e2e: $KERNEL's main is not setup-then-serve, so it runs whole under the GPU lease" >&2
fi
# A GPU job cpujob lost track of (exit 200: mlqd unreachable) may still be running on the venv: leave it as it is.
gpu() { rc=0; "${GPU[@]}" "$@" || rc=$?; if [ "$rc" = 200 ]; then trap - EXIT; echo "local_e2e: the GPU job may still be running; the venv and the mounts are left as they are" >&2; fi; return "$rc"; }
if [ "$SPLIT" = phased ]; then
  "$CPUJOB" --mem "${SETUP_MEM:-${MEM:-14G}}" --threads 4 --name "$NAME-setup" -- "${MERGED[@]}" "${KENV[@]}" "${PHASE[@]}" setup "$D/kernel.py" "$STATE"
  gpu serve "$D/kernel.py" "$STATE"
else
  gpu whole "$D/kernel.py"
fi
# The kernel exited 0: record that this exact bundle passed (`bundle_receipt.py`), which `push_arm.sh` requires;
# a stress set's pass as its stress receipt (STRESS_SET). NO_RECEIPT=1: none (stress_e2e.sh's fault runs, whose
# marker dataset is no bundle's).
[ "${NO_RECEIPT:-0}" = 1 ] || "$R/.venv/bin/python" "$HERE/scripts/kaggle/bundle_receipt.py" write "$D"
if [ "${PARITY:-0}" = 1 ]; then
  "$CPUJOB" --mem "${PARITY_MEM:-4G}" --threads 4 --name "$NAME-parity" -- \
    env PYTHONDONTWRITEBYTECODE=1 "$R/.venv/bin/python" "$HERE/scripts/kaggle/e2e_rank_parity.py" "$D"
fi
