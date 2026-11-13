"""Refit the P6 PoE recipe with LB-calibrated class weights instead of the headline weights `wh`.

Tests whether the objective's class mix (C3 0.39 of mass vs 0.19 in the LB calibration) sets the provenance
intercepts (in_pubchem, guided, route slopes). Reuses casmi.studies.poe unchanged; only its query table is swapped.

    uv run python scripts/weight_space/poe_refit_lbmix.py --tag lbmix [--drop ...]
"""
import sys
from pathlib import Path

import polars as pl

from casmi.studies import poe

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/weight_space_20261108/poe/refit"
OUT.mkdir(parents=True, exist_ok=True)
path = OUT / "queries_lbmix.parquet"
q = pl.read_parquet(poe.QUERIES).with_columns(pl.col("wh").fill_null(0.0))
poe.lb_mix(q).write_parquet(path)
poe.QUERIES = path
sys.argv = [sys.argv[0], "--out", str(OUT), "--smooth", "0.03", *sys.argv[1:]]
poe.main()
