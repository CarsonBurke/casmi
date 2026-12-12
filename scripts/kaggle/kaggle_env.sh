#!/bin/bash
set -euo pipefail
V=$1
REQ=$(cd "$(dirname "$0")/../.." && pwd)/kaggle/image-requirements.txt
STAMP=$V/.image-requirements.sha256
FROZEN=$V/.image-packages.txt
INDEX=(--index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
       --index-strategy unsafe-best-match)
want=$(sha256sum "$REQ" | cut -d' ' -f1)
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
broken=$("$V/bin/python" -I - <<'PY'
import csv, importlib.metadata as m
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
