"""Before fixing the copy rule: the candidate pairs at TOL_BUILD with dmz/icos by peak count and library pair.

    PYTHONPATH=src python scripts/mirror/pairs_survey.py OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.data.mirrors import LIBRARY_STORE, candidate_pairs
from casmi.spectra import SpectrumStore

out = Path(sys.argv[1])
with usage.Scope() as scope:
    s = SpectrumStore(LIBRARY_STORE)
    p = candidate_pairs(s.mz, s.intensity, s.peak_off)
    m = s.meta.select("mol_id", "lib", "mode", "high_res", "precursor_mz", "adduct")
    n = np.diff(s.peak_off)
    t = pl.DataFrame({"a": p["a"], "b": p["b"], "dmz": p["dmz"], "icos": p["icos"], "n": n[p["a"]]})
    t = t.with_columns(
        lib_a=m["lib"].gather(t["a"]), lib_b=m["lib"].gather(t["b"]),
        same_mol=(m["mol_id"].gather(t["a"]) == m["mol_id"].gather(t["b"])),
        same_mode=(m["mode"].gather(t["a"]) == m["mode"].gather(t["b"])),
        hr=(m["high_res"].gather(t["a"]) & m["high_res"].gather(t["b"])),
        dprec=(m["precursor_mz"].gather(t["a"]) - m["precursor_mz"].gather(t["b"])).abs(),
        same_adduct=(m["adduct"].gather(t["a"]) == m["adduct"].gather(t["b"])))
    t.write_parquet(out / "survey_pairs.parquet")
rep = scope.report()
print(json.dumps({"pairs": t.height, "usage": rep}, default=str))
nb = pl.col("n").cut([1, 2, 3, 5, 10, 20, 50], left_closed=False).alias("nbin")
pl.Config.set_tbl_rows(60); pl.Config.set_tbl_width_chars(200)
print(t.with_columns(nb, d1=pl.col("dmz") <= 1e-3).group_by("nbin", "d1").agg(
    pl.len(), same_mol=pl.col("same_mol").mean(), hr=pl.col("hr").mean(),
    icos_p10=pl.col("icos").quantile(.1), icos_p50=pl.col("icos").median(), icos99=(pl.col("icos") >= .99).mean(),
    dprec_med=pl.col("dprec").median()).sort("nbin", "d1"))
