#!/bin/bash
set -euo pipefail
name=${1:?usage: push_arm.sh NAME [--overlay SLUG] [--writer SLUG] [--runtime SLUG] [--waive-stress REASON] [EXTRA_DATASET_SLUG...]}; shift
overlay= writer= runtime= waive=
while [ $# -gt 0 ]; do
  case $1 in
    --overlay) overlay=${2:?--overlay needs a dataset slug}; shift 2 ;;
    --writer) writer=${2:?--writer needs a dataset slug}; shift 2 ;;
    --runtime) runtime=${2:?--runtime needs a dataset slug}; shift 2 ;;
    --waive-stress) waive=${2:?--waive-stress needs a reason}; shift 2 ;;
    *) break ;;
  esac
done
HERE=$(cd "$(dirname "$0")/../.." && pwd)
R=/home/marvin/Documents/repositories/casmi
out=$R/data/tmp/kaggle_arms/$name
rm -rf "$out" && mkdir -p "$out"
cp "$HERE/kaggle/writer/casmi_w1_writer.py" "$out/"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$HERE/scripts/kaggle" python3 - "$HERE/kaggle/writer/kernel-metadata.json" "$out/kernel-metadata.json" "$R/data/kaggle" "$name" "$overlay" "$writer" "$runtime" "$@" <<'PY'
import json, sys
from pathlib import Path

from bundle_receipt import prefer_compact_morgan, replace_dataset

src, dst, data, name, overlay, writer, runtime, *extra = sys.argv[1:]
meta = json.load(open(src))
if name != "release":  # `release`: the release kernel itself (marvintmb/casmi-w1-writer), as staged
    meta["id"], meta["title"] = f"marvintmb/casmi-arm-{name}", f"casmi-arm-{name}"
sources = meta["dataset_sources"]
for prefix, slug in (("casmi-overlay", overlay), ("casmi-writer", writer), ("casmi-torch", runtime)):
    sources = replace_dataset(sources, prefix, slug)
meta["dataset_sources"] = prefer_compact_morgan([*sources, *(f"marvintmb/{x}" for x in extra)], Path(data))
json.dump(meta, open(dst, "w"), indent=2)
print(json.dumps(meta["dataset_sources"]))
PY
export KAGGLE_API_TOKEN=$(kaggle auth print-access-token 2>/dev/null | tail -1)
STRESS_WAIVED=$waive PYTHONDONTWRITEBYTECODE=1 "$R/.venv/bin/python" "$HERE/scripts/kaggle/bundle_receipt.py" check \
  "$out/kernel-metadata.json" "$out/casmi_w1_writer.py"
kaggle kernels push -p "$out" 2>&1 | grep -v "outdated"
