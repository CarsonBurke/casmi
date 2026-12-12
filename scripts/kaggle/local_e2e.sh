#!/bin/bash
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
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}
SPLIT=${E2E_SPLIT:-0}
VENV=$(realpath -m "${VENV:-$D/venv}")
if [ -z "${MLQ_JOB_ID:-}" ]; then
  case $VENV in "$D"/*) ;; *) echo "local_e2e: run from a shell, an e2e holds its venv across its GPU job's queue wait, so VENV must be under $D" >&2; exit 2 ;; esac
fi
command -v bwrap >/dev/null ||
  { echo "local_e2e: bubblewrap is required for private read-only dataset mounts" >&2; exit 2; }
mkdir -p "$(dirname "$VENV")"
exec 9>"$VENV.lock"
flock -n 9 || { echo "local_e2e: waiting for $VENV (in use by another run)" >&2; flock 9; }
PY=$("$HERE/scripts/kaggle/kaggle_env.sh" "$VENV")

for d in "$D/tree" "$D/work"; do if [ -d "$d" ]; then chmod -R u+w "$d"; fi; done
if [ "${WARM:-0}" = 1 ] && [ -d "$D/tree/data/cache" ]; then
  find "$D/tree" -mindepth 1 -maxdepth 1 ! -name data -exec rm -rf {} +
  find "$D/tree/data" -mindepth 1 -maxdepth 1 ! -name cache -exec rm -rf {} +
  rm -rf "$D/input" "$D/work"
else
  rm -rf "$D/input" "$D/work" "$D/tree" "$D/inductor" "$D/triton"
fi
mkdir -p "$D/input" "$D/work"
ln -s "$TEST" "$D/input/competition"
for ds in "${DATASETS[@]}"; do ln -s "$(realpath "$ds")" "$D/input/$(basename "$ds")"; done
SITE_PACKAGES=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
restore() {
  rm -f "$SITE_PACKAGES/casmi_e2e_dump.py" "$SITE_PACKAGES/zz_casmi_e2e_dump.pth" "$SITE_PACKAGES/casmi-runtime.pth"
  "$HERE/scripts/kaggle/kaggle_env.sh" "$VENV" >/dev/null
}
trap restore EXIT
rm -rf "$D/stage2"
if [ "${DUMP:-0}" = 1 ]; then
  cp "$HERE/scripts/kaggle/e2e_dump/casmi_e2e_dump.py" "$SITE_PACKAGES/"
  echo "import casmi_e2e_dump" > "$SITE_PACKAGES/zz_casmi_e2e_dump.pth"
fi
cp "$KERNEL" "$D/kernel.py"
cd "$D"
CPUJOB=$HERE/scripts/host/cpujob  # this tree's: its --vram
KENV=(env -u CASMI_THREADS CASMI_INPUT="$D/input" CASMI_WORK="$D/work" CASMI_TREE="$D/tree" CASMI_WORKERS=4
      PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_CACHE_DIR="$D/inductor" TRITON_CACHE_DIR="$D/triton"
      PATH="$(dirname "$PY"):/usr/bin:/bin" HOME="$HOME" ${CPUS:+CPUS="$CPUS"})
MERGED=(bash -c 'exec "$@" 2>&1' merged)
PHASE=("$PY" "$HERE/scripts/kaggle/e2e_mount.py" "$PY" "$HERE/scripts/kaggle/e2e_phase.py")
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
gpu() { rc=0; "${GPU[@]}" "$@" || rc=$?; if [ "$rc" = 200 ]; then trap - EXIT; echo "local_e2e: the GPU job may still be running; the venv is left for it" >&2; fi; return "$rc"; }
if [ "$SPLIT" = phased ]; then
  "$CPUJOB" --mem "${SETUP_MEM:-${MEM:-14G}}" --threads 4 --name "$NAME-setup" -- "${MERGED[@]}" "${KENV[@]}" "${PHASE[@]}" setup "$D/kernel.py" "$STATE"
  gpu serve "$D/kernel.py" "$STATE"
else
  gpu whole "$D/kernel.py"
fi
[ "${NO_RECEIPT:-0}" = 1 ] || "$R/.venv/bin/python" "$HERE/scripts/kaggle/bundle_receipt.py" write "$D"
if [ "${PARITY:-0}" = 1 ]; then
  "$CPUJOB" --mem "${PARITY_MEM:-4G}" --threads 4 --name "$NAME-parity" -- \
    env PYTHONDONTWRITEBYTECODE=1 "$R/.venv/bin/python" "$HERE/scripts/kaggle/e2e_rank_parity.py" "$D"
fi
