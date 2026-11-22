#!/bin/bash
# Build (or reuse) a local venv that mirrors the Kaggle kernel image's packages (kaggle/image-requirements.txt), so
# local runs of the kernel import and serve under the image's torch and numpy rather than the project's.
# Usage: kaggle_env.sh VENV_DIR    (prints the venv's python)
set -euo pipefail
V=$1
REQ=$(cd "$(dirname "$0")/../.." && pwd)/kaggle/image-requirements.txt
STAMP=$V/.image-requirements.sha256
want=$(sha256sum "$REQ" | cut -d' ' -f1)
if [ ! -x "$V/bin/python" ] || [ "$(cat "$STAMP" 2>/dev/null)" != "$want" ]; then
  rm -rf "$V"
  uv venv -q --seed --python 3.12.13 "$V"
  uv pip install -q --python "$V/bin/python" --index-strategy unsafe-best-match -r "$REQ"
  echo "$want" > "$STAMP"
fi
echo "$V/bin/python"
