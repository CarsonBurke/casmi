#!/bin/bash
# Build (or reuse) a local venv that mirrors the Kaggle kernel image's packages (kaggle/image-requirements.txt), so
# local runs of the kernel import and serve under the image's torch and numpy rather than the project's. Every call
# syncs the venv back to the package set it was built with: the kernel pip-installs the assets' wheels into it, and a
# fresh image has none of them, so neither should the next run (a stale wheel would also make its install a no-op).
# Usage: kaggle_env.sh VENV_DIR    (prints the venv's python; VENV_DIR.lock serialises its users)
set -euo pipefail
V=$1
REQ=$(cd "$(dirname "$0")/../.." && pwd)/kaggle/image-requirements.txt
STAMP=$V/.image-requirements.sha256
FROZEN=$V/.image-packages.txt
INDEX=(--index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
       --index-strategy unsafe-best-match)
want=$(sha256sum "$REQ" | cut -d' ' -f1)
# One user at a time: a sync mid-run would uninstall the wheels a running kernel installed. A caller that holds the
# venv for longer takes the lock first and passes it down: local_e2e.sh on fd 9, preflight.py on the descriptor it names
# in KAGGLE_ENV_LOCK_FD. We inherit it, so flock is granted at once; opening the lock afresh would wait on the caller.
mkdir -p "$(dirname "$V")"
fd=${KAGGLE_ENV_LOCK_FD:-9}
{ true >&"$fd"; } 2>/dev/null || { fd=9; exec 9>"$V.lock"; }
flock -n "$fd" || { echo "kaggle_env: waiting for $V (in use by another run)" >&2; flock "$fd"; }
if [ ! -x "$V/bin/python" ] || [ "$(cat "$STAMP" 2>/dev/null)" != "$want" ] || [ ! -s "$FROZEN" ]; then
  rm -rf "$V"
  uv venv -q --seed --python 3.12.13 "$V"
  uv pip install -q --python "$V/bin/python" --index-strategy unsafe-best-match -r "$REQ"
  uv pip freeze -q --python "$V/bin/python" > "$FROZEN"
  echo "$want" > "$STAMP"
fi
uv pip sync -q --python "$V/bin/python" "${INDEX[@]}" "$FROZEN" >&2
# A package the kernel installed can share files with an image package it replaced (the runtime's cu13 cudnn, nccl,
# cusparselt and nvshmem write the cu12 ones' paths): the sync's uninstall deletes them while the cu12 record stays, so
# the sync sees nothing to do. Reinstall every package whose recorded files are missing.
broken=$("$V/bin/python" -I - <<'PY'
import csv, importlib.metadata as m
# RECORD itself, not `Distribution.files`, which leaves out recorded files that are missing (Python 3.12).
for d in m.distributions():
    paths = [row[0] for row in csv.reader((d.read_text("RECORD") or "").splitlines()) if row]
    if any(not d.locate_file(p).exists() for p in paths if not p.endswith(".pyc")):
        print(f"{d.metadata['Name']}=={d.version}")
PY
)
if [ -n "$broken" ]; then
  echo "kaggle_env: reinstalling packages with missing files: $(echo $broken)" >&2
  uv pip install -q --python "$V/bin/python" "${INDEX[@]}" --reinstall --no-deps $broken >&2
fi
echo "$V/bin/python"
