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
# venv for longer (local_e2e.sh) takes the lock on fd 9 first; we inherit that descriptor, so flock is granted at once.
mkdir -p "$(dirname "$V")"
{ true >&9; } 2>/dev/null || exec 9>"$V.lock"
flock -n 9 || { echo "kaggle_env: waiting for $V (in use by another run)" >&2; flock 9; }
if [ ! -x "$V/bin/python" ] || [ "$(cat "$STAMP" 2>/dev/null)" != "$want" ] || [ ! -s "$FROZEN" ]; then
  rm -rf "$V"
  uv venv -q --seed --python 3.12.13 "$V"
  uv pip install -q --python "$V/bin/python" --index-strategy unsafe-best-match -r "$REQ"
  uv pip freeze -q --python "$V/bin/python" > "$FROZEN"
  echo "$want" > "$STAMP"
fi
uv pip sync -q --python "$V/bin/python" "${INDEX[@]}" "$FROZEN" >&2
echo "$V/bin/python"
