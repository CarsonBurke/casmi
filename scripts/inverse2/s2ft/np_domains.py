"""Instrument domain of the 250 np-examples' spectra (the S2-ft release), by held status and class."""
import numpy as np, polars as pl
from casmi.spectra import SpectrumStore, LIB_INDEX
s = SpectrumStore()
meta = s.meta.select("mol_id", "lib", "domain").with_row_index("idx")
folds = pl.read_parquet("data/e2s/npft/v1/folds.parquet", columns=["mol_id"])
S = "data/tmp/bench_20261120/refit/whole-source-v2/inverse-prepared/splits"
x = np.load(f"{S}/train_excluded_spectra.npy"); held = np.load(f"{S}/train_excluded_mols.npy")
m = meta.filter(pl.col("mol_id").is_in(folds["mol_id"].cast(pl.Int64).implode()))
m = m.with_columns(held_spectrum=pl.col("idx").is_in(x.tolist()) | pl.col("mol_id").is_in(held.tolist()))
print(m.group_by("held_spectrum", "lib", "domain").len().sort("held_spectrum", "len", descending=True))
h = m.filter("held_spectrum").with_columns(enveda=pl.col("lib").str.starts_with("enveda"))
print(h.group_by("enveda", "domain").len().sort("len", descending=True))
per = h.group_by("mol_id").agg(n=pl.len(), n_env=pl.col("enveda").sum())
print("per structure held spectra: median", per["n"].median(), "enveda share mean", (per["n_env"] / per["n"]).mean(),
      "median enveda", per["n_env"].median(), "structures with no enveda spectrum", (per["n_env"] == 0).sum(), "of", per.height)
