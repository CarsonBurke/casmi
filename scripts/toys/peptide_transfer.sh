#!/usr/bin/env bash
# Run the drawing-extension and length-transfer measurements under separate accounting scopes.
set -euo pipefail

data=${1:?main data directory}
runs=${2:?main runs directory}
astra=${3:?experiment directory}
python=${4:?project Python}
out=$astra/peptide_transfer
mkdir -p "$out"

run() {
    systemd-run --user --scope --quiet "$python" -u "scripts/toys/$1.py" "${@:2}"
}

run peptide_labels --data "$data" --out "$out" --extend-from "$astra/peptide"
run peptide_run --data "$data" --out "$out" --transfer-from "$astra/peptide"
run peptide_analysis --data "$data" --out "$out"
run peptide_read --data "$data" --runs "$runs" --astra "$astra" --panel-dir peptide_transfer
run peptide_absence --data "$data" --out "$out"
