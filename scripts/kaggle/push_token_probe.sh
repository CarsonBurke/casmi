#!/bin/bash
# Pushes one arm of the inverse-only token-probe pair as its own kernel, so it runs beside the release kernel
# (marvintmb/casmi-w1-writer) instead of as a new version of it. The arm is the release kernel's code and datasets
# plus `marvintmb/casmi-token-<DOMAIN>`, whose `casmi-token-probe.json` switches the kernel to `casmi.submit --mode
# inverse` with every test spectrum read under DOMAIN's token (casmi_w1_writer.main).
#
# usage: push_token_probe.sh DOMAIN   (timstof or qtof)
#   Submit its output with `kaggle competitions submit -c enveda-CASMI26-molecule-id-mass-spectra
#   -k marvintmb/casmi-token-probe-<DOMAIN> -v <N> -f submission.csv -m "..."`.
set -euo pipefail
domain=${1:?usage: push_token_probe.sh timstof|qtof}
case $domain in timstof | qtof) ;; *) echo "unknown domain $domain" >&2; exit 2 ;; esac
HERE=$(cd "$(dirname "$0")/../.." && pwd)
R=/home/marvin/Documents/repositories/casmi
out=$R/data/tmp/kaggle_token_probe/$domain
rm -rf "$out" && mkdir -p "$out"
cp "$HERE/kaggle/writer/casmi_w1_writer.py" "$out/"
python3 - "$HERE/kaggle/writer/kernel-metadata.json" "$out/kernel-metadata.json" "$domain" <<'EOF'
import json, sys
meta = json.load(open(sys.argv[1]))
domain = sys.argv[3]
meta["id"] = f"marvintmb/casmi-token-probe-{domain}"
meta["title"] = f"casmi-token-probe-{domain}"
meta["dataset_sources"] = [*meta["dataset_sources"], f"marvintmb/casmi-token-{domain}"]
json.dump(meta, open(sys.argv[2], "w"), indent=2)
EOF
export KAGGLE_API_TOKEN=$(kaggle auth print-access-token 2>/dev/null | tail -1)
kaggle kernels push -p "$out" 2>&1 | grep -v "outdated"
