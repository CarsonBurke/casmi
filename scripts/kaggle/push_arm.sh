#!/bin/bash
# Pushes a board-probe arm as its own kernel, so it runs beside the release kernel (marvintmb/casmi-w1-writer)
# instead of as a new version of it. The arm is the release kernel's code and datasets with its overlay replaced by
# OVERLAY (when given) and any EXTRA datasets attached, e.g. a token probe's `marvintmb/casmi-token-<x>`, whose
# `casmi-token-probe.json` sets the domains the inverse and omni read every test spectrum under
# (casmi_w1_writer.token_env).
# It refuses unless `local_e2e.sh` passed on this exact bundle: the kernel and every dataset as uploaded
# (`bundle_receipt.py check`).
#
# usage: push_arm.sh NAME [--overlay SLUG] [EXTRA_DATASET_SLUG...]
#   e.g. push_arm.sh tok-qtof-full --overlay casmi-overlay-s2o-nbl-mk-em1-dom casmi-token-qtof-full
#   The kernel is marvintmb/casmi-arm-NAME; NAME `release` pushes the release kernel itself (a new version of
#   marvintmb/casmi-w1-writer), with --overlay replacing its overlay as for an arm. Submit its output with `kaggle competitions submit -c
#   enveda-CASMI26-molecule-id-mass-spectra -k marvintmb/casmi-arm-NAME -v <N> -f submission.csv -m "..."`.
set -euo pipefail
name=${1:?usage: push_arm.sh NAME [--overlay SLUG] [EXTRA_DATASET_SLUG...]}; shift
overlay=
if [ "${1:-}" = --overlay ]; then overlay=${2:?--overlay needs a dataset slug}; shift 2; fi
HERE=$(cd "$(dirname "$0")/../.." && pwd)
R=/home/marvin/Documents/repositories/casmi
out=$R/data/tmp/kaggle_arms/$name
rm -rf "$out" && mkdir -p "$out"
cp "$HERE/kaggle/writer/casmi_w1_writer.py" "$out/"
python3 - "$HERE/kaggle/writer/kernel-metadata.json" "$out/kernel-metadata.json" "$name" "$overlay" "$@" <<'PY'
import json, sys
src, dst, name, overlay, *extra = sys.argv[1:]
meta = json.load(open(src))
if name != "release":  # `release`: the release kernel itself (marvintmb/casmi-w1-writer), as staged
    meta["id"], meta["title"] = f"marvintmb/casmi-arm-{name}", f"casmi-arm-{name}"
sources = meta["dataset_sources"]
if overlay:
    current = [s for s in sources if s.startswith("marvintmb/casmi-overlay")]
    assert len(current) == 1, current
    sources[sources.index(current[0])] = f"marvintmb/{overlay}"
meta["dataset_sources"] = [*sources, *(f"marvintmb/{x}" for x in extra)]
json.dump(meta, open(dst, "w"), indent=2)
print(json.dumps(meta["dataset_sources"]))
PY
export KAGGLE_API_TOKEN=$(kaggle auth print-access-token 2>/dev/null | tail -1)
# No push without a passing local e2e of this exact bundle, as uploaded (bundle_receipt.py; local_e2e.sh writes it).
PYTHONDONTWRITEBYTECODE=1 "$R/.venv/bin/python" "$HERE/scripts/kaggle/bundle_receipt.py" check \
  "$out/kernel-metadata.json" "$out/casmi_w1_writer.py"
kaggle kernels push -p "$out" 2>&1 | grep -v "outdated"
