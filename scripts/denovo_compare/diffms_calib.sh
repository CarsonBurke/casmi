#!/usr/bin/env bash
# GPU calibration: rebuilt-venv fidelity (canopus first-100 vs AMENDMENT_4 samples) and 1000-draw cost (msg).
set -euo pipefail
R=/home/marvin/Documents/repositories/casmi
PY=$R/data/tmp/diffms_compare_20261024/runtime/venv/bin/python
C=$R/data/tmp/denovo_compare_20261108/diffms_calib
$PY -I $R/scripts/denovo_compare/diffms_sample.py --bundle canopus --inputs $C/runtime_inputs.json --out $C/canopus --draws 100 --first 100
$PY -I $R/scripts/denovo_compare/diffms_sample.py --bundle msg --inputs $C/runtime_inputs.json --out $C/msg --draws 1000 --first 100 --chunk 450
